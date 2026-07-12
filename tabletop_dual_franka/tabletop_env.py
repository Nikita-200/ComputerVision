"""
Dual-Franka Tabletop Environment
---------------------------------
Two Franka Panda arms facing a table, with a rigid-body sphere (ball) and
cylinder (basket), one RGB-D camera per robot wrist, and a combined
observation space:

    per robot:
        - 7 joint angles
        - 3D end-effector (panda_hand) world position
        - RGB-D image from wrist camera

Run with:
    ~/miniconda3/envs/env_isaacsim/bin/python tabletop_env.py

(This launches its own SimulationApp -- do not run this *inside* an
already-running Isaac Sim GUI script editor; run it as a standalone process.)
"""

import numpy as np
import sys
sys.argv.append("--/rtx/verifyDriverVersion/enabled=false")

# --- 1. Launch Isaac Sim ------------------------------------------------
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})  # set True once verified

# NOTE: all isaacsim.* imports must come AFTER SimulationApp is constructed.
from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid, DynamicSphere, DynamicCylinder
from isaacsim.core.api.objects import GroundPlane
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.prims import Articulation, XFormPrim
from isaacsim.sensors.camera import Camera
from isaacsim.storage.native import get_assets_root_path
import omni.usd

# --- 2. World + ground plane --------------------------------------------
print(">>> Creating world...", flush=True)
world = World(stage_units_in_meters=1.0)
print(">>> World created. Adding default ground plane...", flush=True)
world.scene.add(GroundPlane(prim_path="/World/GroundPlane", z_position=0))
print(">>> Ground plane added.", flush=True)

print(">>> Fetching assets root path (Nucleus lookup)...", flush=True)
assets_root_path = get_assets_root_path()
print(">>> assets_root_path =", assets_root_path, flush=True)
if assets_root_path is None:
    raise RuntimeError("Could not find Isaac Sim assets root path (nucleus connection issue).")

FRANKA_USD_PATH = assets_root_path + "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"

# --- 3. Table (simple physical cuboid, no nucleus dependency) -----------
TABLE_HEIGHT = 0.4
TABLE_PATH = "/World/Table"
world.scene.add(
    FixedCuboid(
        prim_path=TABLE_PATH,
        name="table",
        position=np.array([0.0, 0.0, TABLE_HEIGHT / 2.0]),
        scale=np.array([1.2, 0.8, TABLE_HEIGHT]),
        color=np.array([0.4, 0.3, 0.2]),
    )
)

# --- 4. Two Franka arms facing the table --------------------------------
# Robot 1: on the -X side, facing +X (toward table)
ROBOT_1_PATH = "/World/Franka_1"
print(">>> Adding robot 1...", flush=True)
add_reference_to_stage(usd_path=FRANKA_USD_PATH, prim_path=ROBOT_1_PATH)
robot_1_prim = XFormPrim(ROBOT_1_PATH)
robot_1_prim.set_world_poses(
    positions=np.array([[-0.9, 0.0, TABLE_HEIGHT]]),
    orientations=np.array([[1.0, 0.0, 0.0, 0.0]]),  # facing +X, no rotation needed
)

# Robot 2: on the +X side, facing -X (rotate 180 deg about Z)
ROBOT_2_PATH = "/World/Franka_2"
print(">>> Adding robot 2...", flush=True)
add_reference_to_stage(usd_path=FRANKA_USD_PATH, prim_path=ROBOT_2_PATH)
robot_2_prim = XFormPrim(ROBOT_2_PATH)
# quaternion for 180 deg rotation about Z: (w, x, y, z) = (0, 0, 0, 1)
robot_2_prim.set_world_poses(
    positions=np.array([[0.9, 0.0, TABLE_HEIGHT]]),
    orientations=np.array([[0.0, 0.0, 0.0, 1.0]]),
)

# --- 5. Rigid body assets: ball + basket ---------------------------------
world.scene.add(
    DynamicSphere(
        prim_path="/World/Ball",
        name="ball",
        position=np.array([-0.2, 0.0, TABLE_HEIGHT + 0.3]),
        radius=0.04,
        color=np.array([0.9, 0.1, 0.1]),
        mass=0.05,
    )
)

world.scene.add(
    DynamicCylinder(
        prim_path="/World/Basket",
        name="basket",
        position=np.array([0.2, 0.0, TABLE_HEIGHT + 0.1]),
        radius=0.08,
        height=0.15,
        color=np.array([0.1, 0.3, 0.9]),
        mass=0.2,
    )
)

# --- 6. Reset world so articulations/physics handles are valid ----------
print(">>> Calling world.reset()...", flush=True)
world.reset()
print(">>> world.reset() complete", flush=True)

# --- 7. Wrap robots as Articulations (needed for joint state access) ----
robot_1 = Articulation(prim_paths_expr=ROBOT_1_PATH, name="franka_1")
robot_2 = Articulation(prim_paths_expr=ROBOT_2_PATH, name="franka_2")
robot_1.initialize()
robot_2.initialize()

print("Robot 1 DOF names:", robot_1.dof_names)
print("Robot 2 DOF names:", robot_2.dof_names)

# --- 8. Wrist cameras -----------------------------------------------------
# panda_hand is the standard wrist link name in the Franka USD.
WRIST_LINK_NAME = "panda_hand"

camera_1 = Camera(
    prim_path=f"{ROBOT_1_PATH}/{WRIST_LINK_NAME}/wrist_camera",
    resolution=(224, 224),
    translation=np.array([0.0, 0.0, 0.05]),   # small offset forward from the hand frame
    orientation=np.array([1.0, 0.0, 0.0, 0.0]),
)
camera_2 = Camera(
    prim_path=f"{ROBOT_2_PATH}/{WRIST_LINK_NAME}/wrist_camera",
    resolution=(224, 224),
    translation=np.array([0.0, 0.0, 0.05]),
    orientation=np.array([1.0, 0.0, 0.0, 0.0]),
)

camera_1.initialize()
camera_2.initialize()
camera_1.add_distance_to_image_plane_to_frame()  # enables depth output (get_depth() reads this specific annotator)
camera_2.add_distance_to_image_plane_to_frame()
# camera_1.add_distance_to_camera_to_frame()  # enables depth output
# camera_2.add_distance_to_camera_to_frame()

# --- 9. Observation space --------------------------------------------------
def get_observations():
    """
    Returns a dict:
        {
            "franka_1": {
                "joint_positions": (7,) np.ndarray,
                "ee_position": (3,) np.ndarray,
                "rgb": (H, W, 4) np.ndarray uint8,
                "depth": (H, W) np.ndarray float32,
            },
            "franka_2": { ... same structure ... }
        }
    """
    obs = {}

    for name, robot, cam in [
        ("franka_1", robot_1, camera_1),
        ("franka_2", robot_2, camera_2),
    ]:
        joint_positions = robot.get_joint_positions()[0][:7]  # first 7 arm joints
        ee_pos, _ = XFormPrim(f"{robot.prim_paths[0]}/{WRIST_LINK_NAME}").get_world_poses()
        rgb = cam.get_rgba()
        depth = cam.get_depth()

        obs[name] = {
            "joint_positions": joint_positions,
            "ee_position": ee_pos[0],
            "rgb": rgb,
            "depth": depth,
        }

    return obs


# --- 10. Verification: step the sim and print observation shapes -------
if __name__ == "__main__":
    print("\n--- Stepping simulation to verify observations ---")
    for i in range(30):
        world.step(render=True)

    obs = get_observations()

    ball_pos, _ = world.scene.get_object("ball").get_world_pose()
    basket_pos, _ = world.scene.get_object("basket").get_world_pose()
    print("Ball position:", ball_pos)
    print("Basket position:", basket_pos)

    for robot_name, robot_obs in obs.items():
        print(f"\n[{robot_name}]")
        print("  joint_positions:", robot_obs["joint_positions"])
        print("  ee_position:", robot_obs["ee_position"])
        print("  rgb shape:", None if robot_obs["rgb"] is None else robot_obs["rgb"].shape)
        print("  depth shape:", None if robot_obs["depth"] is None else robot_obs["depth"].shape)

    print("\nVerification complete. Keeping sim open -- close the window or Ctrl+C to exit.")
    try:
        while simulation_app.is_running():
            world.step(render=True)
    except KeyboardInterrupt:
        pass

    simulation_app.close()

##### Output from a successful run (with headless=False) #####
# Ball position: [-0.2   0.    0.44]
# Basket position: [2.0000000e-01 2.7226694e-08 4.7499999e-01]

# [franka_1]
#   joint_positions: [ 1.1066194e-02 -5.2931982e-01  2.4411576e-05 -8.8244301e-01
#  -3.9540831e-04  1.3300993e+00  6.8544102e-01]
#   ee_position: [-7.9504848e-01  1.1233154e-03  1.4493158e+00]
#   rgb shape: (224, 224, 4)
#   depth shape: (224, 224)

# [franka_2]
#   joint_positions: [ 1.1066190e-02 -5.2931988e-01  2.4411160e-05 -8.8244236e-01
#  -3.9539562e-04  1.3300995e+00  6.8544102e-01]
#   ee_position: [ 7.9504883e-01 -1.1231864e-03  1.4493163e+00]
#   rgb shape: (224, 224, 4)
#   depth shape: (224, 224)