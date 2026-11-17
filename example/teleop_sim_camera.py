"""Teleoperate a simulated Realman RM65 + Inspire Hand via webcam hand tracking (MuJoCo)."""
from __future__ import annotations
import sys
from pathlib import Path as _Path

# 添加项目根目录和 AnyDexRetarget 库路径
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "third_party" / "AnyDexRetarget"))
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "camera_input"))

import argparse
import time
from pathlib import Path
import mujoco
import numpy as np
from mujoco import viewer
from util.ik import solve_pose_ik
from util.quaternion import matrix_to_quaternion
from util.wrist_tracker import WristTracker
from util.hand_retarget import HandRetargeter, default_inspire_config_path

from camera_input_adapter import CameraInputAdapter

_SCENE_DIR = Path(__file__).resolve().parent / "scene"

ROBOT_CONFIGS = {
    "rm65_inspire": {
        "scene_xml": str(_SCENE_DIR / "scene_rm65_inspire.xml"),
        "site_name": "rm65_ee_site",
        "base_body_name": "base_link",
        "home_qpos": np.array([0.0, -0.522, -1.81, 0.0099, 0.782, 0.0], dtype=np.float64),
        "position_scale": 1.5,
        "num_arm_actuators": 6,
        "num_hand_actuators": 12,
        "hand_qpos_mapping": [8, 9, 10, 11, 0, 1, 2, 3, 6, 7, 4, 5],
    }
}

def _run_single_arm(config: dict, args: argparse.Namespace) -> None:
    model = mujoco.MjModel.from_xml_path(str(Path(config["scene_xml"]).resolve()))
    data = mujoco.MjData(model)
    ik_data = mujoco.MjData(model)

    home_qpos = config["home_qpos"]
    data.qpos[:len(home_qpos)] = home_qpos
    mujoco.mj_forward(model, data)

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, config["site_name"])
    if site_id == -1: raise ValueError(f"Site '{config['site_name']}' not found.")
    
    initial_site_pos = data.site_xpos[site_id].copy()
    initial_site_quat = matrix_to_quaternion(data.site_xmat[site_id].reshape(3, 3).copy())
    base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, config["base_body_name"])
    base_xmat = data.xmat[base_body_id].reshape(3, 3).copy() if base_body_id != -1 else None

    inspire_cfg = str(default_inspire_config_path())
    hand_retargeter = HandRetargeter(inspire_cfg, "right")

    camera_input = CameraInputAdapter()
    print("  Input: Camera -> RM65 + Inspire")
    
    tracker = WristTracker(
        initial_site_pos, initial_site_quat,
        position_scale=config["position_scale"], 
        ema_alpha=0.5,
        negate_rot_xy=False, 
        base_xmat=base_xmat,
    )

    latest_hand_qpos = None
    q_sol = data.qpos[:model.nq].copy()
    num_arm_actuators = config["num_arm_actuators"]
    num_hand_actuators = config["num_hand_actuators"]

    start_time = time.time()
    last_q_target = q_sol.copy()

    try:
        with viewer.launch_passive(model, data) as vis:
            vis.cam.azimuth = 140.0
            vis.cam.elevation = -25.0
            vis.cam.distance = 1.5
            vis.cam.lookat[:] = [0.0, 0.0, 0.5]

            while vis.is_running():
                loop_start = time.time()

                if camera_input.poll():
                    wrist = camera_input.get_wrist_pose("right")
                    if wrist is not None:
                        robot_position, robot_quaternion = wrist
                        tracker.update(robot_position, robot_quaternion)

                    if hand_retargeter.available:
                        pts = camera_input.get_landmarks_mediapipe("right")
                        if pts is not None:
                            # result = hand_retargeter.retarget_mediapipe(pts)
                            try:
                                result, verbose = hand_retargeter._retargeter.retarget_verbose(pts, apply_filter=True)
                                print(f"[RetargetDiag] cost={verbose['cost']:.4f}")
                            except AttributeError:
                                result = hand_retargeter.retarget_mediapipe(pts)
                                print("[RetargetDiag] verbose unavailable, fallback")
                            
                            if result is not None:
                                latest_hand_qpos = result

                # =========================================================
                # 依然保留你的要求：机械臂不动，只动灵巧手
                # =========================================================
                # if tracker.initialized:
                #     ... (IK 求解和机械臂控制代码保持注释) ...

                if latest_hand_qpos is not None:
                    mapping = config.get("hand_qpos_mapping")
                    mapped = latest_hand_qpos[mapping] if mapping else latest_hand_qpos
                    data.ctrl[num_arm_actuators : num_arm_actuators + num_hand_actuators] = (
                        mapped[:num_hand_actuators]
                    )

                mujoco.mj_step(model, data)
                vis.sync()
                time.sleep(model.opt.timestep)
    finally:
        camera_input.stop()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", default="rm65_inspire")
    parser.add_argument("--position-scale", type=float, default=1.5)
    args = parser.parse_args()
    config = ROBOT_CONFIGS[args.robot]
    _run_single_arm(config, args)

if __name__ == "__main__":
    main()