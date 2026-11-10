"""Teleoperate a simulated single robot arm via webcam hand tracking (MuJoCo)."""

from __future__ import annotations

import sys
from pathlib import Path as _Path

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
from camera_input_adapter import CameraInputAdapter

_SCENE_DIR = Path(__file__).resolve().parent / "scene"

ROBOT_CONFIGS = {
    "kinova_gripper": {
        "scene_xml": str(_SCENE_DIR / "scene_kinova_gen3.xml"),
        "site_name": "kinova_ee_site",
        "base_body_name": "base_link",
        "home_qpos": np.array(
            [0.0, 0.26179939, 3.14159265, -2.26892803, 0.0, 0.95993109, 1.57079633],
            dtype=np.float64,
        ),
        "position_scale": 1.0,
        "hand_type": "gripper",
        "gripper_actuator_name": "fingers_actuator",
        "pinch_max_distance": 0.1,
        "gripper_max": 0.8,
    }
}

def _clamp_pinch_ratio(pinch_distance: float, max_distance: float) -> float:
    if max_distance <= 0: return 0.0
    return float(np.clip(pinch_distance / max_distance, 0.0, 1.0))

def _pinch_to_gripper(pinch_distance: float, pinch_max: float, gripper_max: float) -> float:
    return gripper_max * (1.0 - _clamp_pinch_ratio(pinch_distance, pinch_max))

def _run_single_arm(config: dict, args: argparse.Namespace) -> None:
    xml_path = Path(config["scene_xml"]).expanduser().resolve()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    ik_data = mujoco.MjData(model)

    home_qpos = config["home_qpos"]
    data.qpos[:len(home_qpos)] = home_qpos
    mujoco.mj_forward(model, data)

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, config["site_name"])
    gripper_actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, config["gripper_actuator_name"])
    
    initial_site_pos = data.site_xpos[site_id].copy()
    initial_site_quat = matrix_to_quaternion(data.site_xmat[site_id].reshape(3, 3).copy())
    base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, config["base_body_name"])
    base_xmat = data.xmat[base_body_id].reshape(3, 3).copy() if base_body_id != -1 else None

    camera_input = CameraInputAdapter()

    # ema_alpha=0.3，让 WristTracker 内部极度平滑
    tracker = WristTracker(
        initial_site_pos,
        initial_site_quat,
        position_scale=args.position_scale,
        ema_alpha=0.3,
        negate_rot_xy=False,
        base_xmat=base_xmat,
    )

    latest_gripper_cmd = None
    q_sol = data.qpos[: model.nq].copy()

    try:
        with viewer.launch_passive(model, data) as vis:
            vis.cam.azimuth = 140.0
            vis.cam.elevation = -25.0
            vis.cam.distance = 1.2
            vis.cam.lookat[:] = [0.0, 0.0, 0.6]

            while vis.is_running():
                loop_start = time.time()

                if camera_input.poll():
                    pinch = camera_input.get_pinch_distance("right")
                    if pinch is not None:
                        latest_gripper_cmd = _pinch_to_gripper(pinch, config["pinch_max_distance"], config["gripper_max"])

                    wrist = camera_input.get_wrist_pose("right")
                    if wrist is not None:
                        robot_position, robot_quaternion = wrist
                        tracker.update(robot_position, robot_quaternion)

                if tracker.initialized:
                    # 求解 IK，忽略姿态，只看位置
                    q_target = solve_pose_ik(
                        model, ik_data, site_id,
                        tracker.target_position,
                        tracker.target_quaternion,
                        data.qpos[: model.nq],
                        rot_weight=0.0,
                        damping=0.01,
                        current_q_weight=0.1,
                        home_qpos=home_qpos,
                        skip_tail_joints=0,
                    )
                    
                    # --- 核心修改：渐进平滑伺服 ---
                    # 每次只让关节走 10% 的差值，这能完美解决 IK 跳变死锁
                    q_sol = q_sol + (q_target - q_sol) * 0.1

                    # 应用控制
                    if model.nu:
                        ctrl = data.ctrl.copy()
                        for act_id in range(model.nu):
                            if model.actuator_trntype[act_id] != 0: continue
                            joint_id = model.actuator_trnid[act_id, 0]
                            if joint_id < 0: continue
                            qadr = model.jnt_qposadr[joint_id]
                            if qadr < q_sol.shape[0]:
                                ctrl[act_id] = q_sol[qadr]
                        data.ctrl[:] = ctrl
                    
                    if latest_gripper_cmd is not None and gripper_actuator_id != -1:
                        data.ctrl[gripper_actuator_id] = latest_gripper_cmd

                mujoco.mj_step(model, data)
                vis.sync()
                time.sleep(model.opt.timestep)
    finally:
        camera_input.stop()

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", default="kinova_gripper")
    parser.add_argument("--position-scale", type=float, default=1.0)
    args = parser.parse_args()

    config = ROBOT_CONFIGS[args.robot]
    _run_single_arm(config, args)

if __name__ == "__main__":
    main()