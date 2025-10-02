import os, sys
from typing import List, Optional
from time import time

from ikflow.config import DATASET_DIR, ALL_DATASET_TAGS, DATASET_TAG_NON_SELF_COLLIDING
from ikflow.utils import (
    safe_mkdir,
    print_tensor_stats,
    get_sum_joint_limit_range,
    get_dataset_filepaths,
    assert_joint_angle_tensor_in_joint_limits,
)
from jrl.robots import Robot
import torch

# === USER CONFIGURATION ===
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
print(f"Base directory: {base_dir}")
sys.path.append(base_dir)
URDF_PATH = os.path.join(base_dir, "GoFa_utils_mujoco/GoFa12/GoFa12.urdf")
os.chdir(os.path.dirname(URDF_PATH))
TRAINING_SET_SIZE = 2_000_000
TEST_SET_SIZE = 15_000
ONLY_NON_SELF_COLLIDING = True
# ===========================

# --- robust URDF mesh path patcher ---
import xml.etree.ElementTree as ET

def _resolve_package_uri(uri: str, search_roots):
    """Resolve package://pkg/path using ament_index if available, else search in provided roots."""
    if not uri.startswith("package://"):
        return None
    remainder = uri[len("package://"):]
    if "/" not in remainder:
        return None
    pkg, rel = remainder.split("/", 1)
    # Try ament_index first
    try:
        from ament_index_python.packages import get_package_share_directory
        pkg_dir = get_package_share_directory(pkg)
        candidate = os.path.abspath(os.path.join(pkg_dir, rel))
        if os.path.exists(candidate):
            return candidate
    except Exception:
        pass
    # Fallback: search for a folder named `pkg`
    for root in search_roots:
        for base, dirs, files in os.walk(root):
            if os.path.basename(base) == pkg:
                candidate = os.path.abspath(os.path.join(base, rel))
                if os.path.exists(candidate):
                    return candidate
    return None

def patch_urdf_mesh_paths(urdf_path: str) -> str:
    """Make mesh filenames absolute without breaking package:// or existing absolute paths."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    urdf_dir = os.path.dirname(urdf_path)

    updated, missing = 0, 0
    for mesh in root.findall(".//mesh"):
        fn = mesh.get("filename")
        if not fn:
            continue
        newpath = None
        if fn.startswith("package://"):
            newpath = _resolve_package_uri(fn, search_roots=[base_dir, os.path.expanduser("~")])
        elif os.path.isabs(fn) and os.path.exists(fn):
            newpath = fn
        else:
            rel = os.path.abspath(os.path.join(urdf_dir, fn))
            if os.path.exists(rel):
                newpath = rel

        if newpath:
            if newpath != fn:
                mesh.set("filename", newpath)
                updated += 1
        else:
            missing += 1
            print(f"[warn] Mesh not found: {fn}")

    patched_path = os.path.join(urdf_dir, "patched_GoFa12.urdf")
    tree.write(patched_path, encoding="utf-8", xml_declaration=True)
    print(f"[INFO] Patched URDF written to: {patched_path}  (updated={updated}, missing={missing})")
    return patched_path

# --- diagnostics ---
def debug_world(robot: Robot):
    kc = robot._klampt_collision_checker
    world = kc.world
    print(f"[debug] world.numIDs()={world.numIDs()}  world.numRobots()={world.numRobots()}")
    print("[debug] world bodies:")
    for i in range(world.numIDs()):
        print("   ", world.getName(i))
    for ri in range(world.numRobots()):
        kr = world.robot(ri)
        has = 0
        for li in range(kr.numLinks()):
            try:
                g = kr.link(li).geometry()
                if g is not None and not g.empty():
                    has += 1
            except Exception:
                pass
        print(f"[debug] robot '{kr.getName()}' links with collision geometry: {has}/{kr.numLinks()}")

# --- auto ignore using RobotModelLink objects ---
def add_auto_ignores_links(robot: Robot):
    kc = robot._klampt_collision_checker
    world = kc.world
    if world.numRobots() == 0:
        print("[warn] No robot present in world; cannot set ignores.")
        return

    kr = world.robot(0)  # there is 1 robot in your logs

    def has_geom(li: int) -> bool:
        try:
            g = kr.link(li).geometry()
            return (g is not None) and (not g.empty())
        except Exception:
            return False

    # Parent–child
    added_pc = skipped_pc = 0
    for i in range(kr.numLinks()):
        p = kr.link(i).getParent()
        if p < 0:
            continue
        if has_geom(i) and has_geom(p):
            kc.ignoreCollision((kr.link(i), kr.link(p)))
            added_pc += 1
        else:
            skipped_pc += 1
    print(f"[info] Ignored {added_pc} parent–child pairs; skipped {skipped_pc} (no collision body).")

    # Near-adjacent (grandparent)
    added_gp = 0
    for i in range(kr.numLinks()):
        p = kr.link(i).getParent()
        if p < 0:
            continue
        gp = kr.link(p).getParent()
        if gp < 0:
            continue
        if has_geom(i) and has_geom(gp):
            kc.ignoreCollision((kr.link(i), kr.link(gp)))
            added_gp += 1
    print(f"[info] Ignored {added_gp} near-adjacent (grandparent) pairs.")

# === your original helpers (unchanged) ===
def print_saved_datasets_stats(tags: List[str], robots: Optional[List[Robot]] = []):
    print("\tSummary info on all saved datasets:")

    def print_joint_limits(limits, robot_name=""):
        print(f"print_joint_limits('{robot_name}')")
        sum_range = 0
        for idx, (l, u) in enumerate(limits):
            sum_range += u - l
            print(f"  joint_{idx}: ({l},\t{u})")
        print(f"  sum_range: {sum_range}")

    for r in robots:
        print_joint_limits(r.actuated_joints_limits, robot_name=r.name)

    sp = "\t"
    print(f"\nrobot {sp} dataset_name {sp} sum_joint_range")
    print(f"----- {sp} ------------ {sp} ---------------")

    for dataset_directory, dirs, files in os.walk(DATASET_DIR):
        if len(dirs) > 0:
            continue
        dataset_name = os.path.basename(dataset_directory)
        robot_name = dataset_name.split("_")[0]
        try:
            samples_tr_fp, _, _, _, _ = get_dataset_filepaths(dataset_directory, tags)
            samples_tr = torch.load(samples_tr_fp)
            sum_joint_range = get_sum_joint_limit_range(samples_tr)
            print(f"{robot_name} {sp} {dataset_name} {sp} {sum_joint_range}")
        except FileNotFoundError:
            samples_tr_fp, _, _, _, _ = get_dataset_filepaths(dataset_directory, ALL_DATASET_TAGS)
            samples_tr = torch.load(samples_tr_fp)
            sum_joint_range = get_sum_joint_limit_range(samples_tr)
            print(f"{robot_name} {sp} {dataset_name} {sp} {sum_joint_range}")

def save_dataset_to_disk(
    robot: Robot,
    dataset_directory: str,
    training_set_size: int,
    test_set_size: int,
    only_non_self_colliding: bool,
    tags: List[str],
    joint_limit_eps: float = 1e-6,
):
    safe_mkdir(dataset_directory)
    if only_non_self_colliding:
        assert DATASET_TAG_NON_SELF_COLLIDING in tags, (
            f"Error: If `only_non_self_colliding` is True, "
            f"'{DATASET_TAG_NON_SELF_COLLIDING}' must be in `tags`."
        )

    samples_te, poses_te = robot.sample_joint_angles_and_poses(
        test_set_size,
        joint_limit_eps=joint_limit_eps,
        only_non_self_colliding=only_non_self_colliding,
        tqdm_enabled=True,
    )
    samples_tr, poses_tr = robot.sample_joint_angles_and_poses(
        training_set_size,
        joint_limit_eps=joint_limit_eps,
        only_non_self_colliding=only_non_self_colliding,
        tqdm_enabled=True,
    )

    (samples_tr_file_path, poses_tr_file_path,
     samples_te_file_path, poses_te_file_path, info_filepath) = get_dataset_filepaths(dataset_directory, tags)

    samples_tr = torch.tensor(samples_tr, dtype=torch.float32)
    poses_tr   = torch.tensor(poses_tr, dtype=torch.float32)
    samples_te = torch.tensor(samples_te, dtype=torch.float32)
    poses_te   = torch.tensor(poses_te, dtype=torch.float32)

    for arr in [samples_tr, samples_te, poses_tr, poses_te]:
        for i in range(arr.shape[1]):
            assert torch.std(arr[:, i]) > 0.001, f"Error: Column {i} has zero stdev"
    assert_joint_angle_tensor_in_joint_limits(robot.actuated_joints_limits, samples_tr, "samples_tr", 0.0)
    assert_joint_angle_tensor_in_joint_limits(robot.actuated_joints_limits, samples_te, "samples_te", 0.0)

    with open(info_filepath, "w") as f:
        f.write("Dataset info\n")
        f.write(f"  robot:             {robot.name}\n")
        f.write(f"  dataset_directory: {dataset_directory}\n")
        f.write(f"  training_set_size: {training_set_size}\n")
        f.write(f"  test_set_size:     {test_set_size}\n\n")
        print_tensor_stats(samples_tr, writable=f, name="samples_tr")
        print_tensor_stats(poses_tr, writable=f, name="poses_tr")
        print_tensor_stats(samples_te, writable=f, name="samples_te")
        print_tensor_stats(poses_te, writable=f, name="poses_te")

    torch.save(samples_tr, samples_tr_file_path)
    torch.save(poses_tr, poses_tr_file_path)
    torch.save(samples_te, samples_te_file_path)
    torch.save(poses_te, poses_te_file_path)

def _get_tags(only_non_self_colliding: bool) -> List[str]:
    tags = []
    if only_non_self_colliding:
        tags.append(DATASET_TAG_NON_SELF_COLLIDING)
    else:
        print("====" * 10)
        print("WARNING: Saving dataset with self-colliding configurations. This is not recommended.")
    tags.sort()
    for tag in tags:
        assert tag in ALL_DATASET_TAGS
    return tags

# ------------------- MAIN -------------------
if __name__ == "__main__":
    # 1) Patch URDF to absolute mesh paths
    patched_urdf_path = patch_urdf_mesh_paths(URDF_PATH)

    # 2) Build Robot with EMPTY ignore list (we'll add ignores after Klampt loads)
    robot = Robot(
        name="GoFa12_custom",                    # your logical name (Klampt may use a different internal name)
        urdf_filepath=patched_urdf_path,
        active_joints=["joint_1","joint_2","joint_3","joint_4","joint_5","joint_6"],
        base_link="base_link",
        end_effector_link_name="tool0",
        ignored_collision_pairs=[],             # important: empty here
        collision_capsules_by_link=None,
    )

    # 3) Inspect world & add ignores using RobotModelLink objects
    debug_world(robot)
    add_auto_ignores_links(robot)

    # 4) Quick probe (helps fail fast if still too strict)
    try:
        _ = robot.sample_joint_angles_and_poses(
            200,
            joint_limit_eps=0.004363323129985824,  # ~0.25°
            only_non_self_colliding=True,
            tqdm_enabled=False
        )
        print("[info] Sampling probe succeeded (>=1 non-self-colliding among 200).")
    except Exception as e:
        print(f"[warn] Sampling probe failed: {e}")
        print("       If debug_world() showed few/no links with geometry, fix mesh paths or provide capsules.")
        print("       If geometry exists but all samples collide, increase ignores (add great-grandparent) or simplify collision shapes.")
        raise

    # 5) Build and save dataset
    tags = _get_tags(ONLY_NON_SELF_COLLIDING)
    print(f"Building dataset for robot: {robot.name}")
    suffix = f"_{'_'.join(tags)}" if tags else ""
    dset_directory = os.path.join(DATASET_DIR, f"{robot.name}{suffix}")
    t0 = time()
    save_dataset_to_disk(
        robot,
        dset_directory,
        TRAINING_SET_SIZE,
        TEST_SET_SIZE,
        ONLY_NON_SELF_COLLIDING,
        tags,
        joint_limit_eps=0.004363323129985824,  # ~0.25°
    )
    print(f"Saved dataset with {TRAINING_SET_SIZE} samples in {time() - t0:.2f} seconds")
    print_saved_datasets_stats(tags)
