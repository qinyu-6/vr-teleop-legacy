"""Teleoperate a simulated single robot arm via webcam hand tracking (MuJoCo).

Standalone camera-input variant of teleop_sim.py. Supports single-arm configs:
  piper, kinova_gripper, kinova_wuji, rm65, rm65_inspire

Usage:
    python example/teleop_sim_camera.py --robot kinova_gripper
    python example/teleop_sim_camera.py --robot piper
"""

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
from util.hand_retarget import HandRetargeter, default_inspire_config_path

from camera_input_adapter import CameraInputAdapter

# ---------------------------------------------------------------------------
# Scene / config paths
# ---------------------------------------------------------------------------

_SCENE_DIR = Path(__file__).resolve().parent / "scene"


ROBOT_CONFIGS = {
    "piper": {
        "scene_xml": str(_SCENE_DIR / "scene_piper.xml"),
        "site_name": "piper_ee_site",
        "site_fallback": "ee_site",
        "base_body_name": "piper_base_link",
        "base_body_fallback": "base_link",
        "home_qpos": np.array([0.0, 0.9, -0.9, 0.0, 0.4, 0.0, 0.0], dtype=np.float64),
        "position_scale": 1.5,
        "hand_type": "gripper",
        "negate_rot_xy": False,
        "skip_tail_joints": 0,
        "gripper_actuator_name": "piper_gripper",
        "gripper_actuator_fallback": "gripper",
        "gripper_joint_names": ["piper_joint7", "piper_joint8", "joint7", "joint8"],
        "pinch_max_distance": 0.1,
        "gripper_max": 0.035,
    },
    "kinova_gripper": {
        "scene_xml": str(_SCENE_DIR / "scene_kinova_gen3.xml"),
        "site_name": "kinova_ee_site",
        "site_fallback": None,
        "base_body_name": "base_link",
        "base_body_fallback": None,
        "home_qpos": np.array(
            [0.0, 0.26179939, 3.14159265, -2.26892803, 0.0, 0.95993109, 1.57079633],
            dtype=np.float64,
        ),
        "position_scale": 1.5,
        "hand_type": "gripper",
        "negate_rot_xy": False,
        "skip_tail_joints": 0,
        "gripper_actuator_name": "fingers_actuator",
        "gripper_actuator_fallback": None,
        "gripper_joint_names": [],
        "pinch_max_distance": 0.1,
        "gripper_max": 0.8,
    },
    "kinova_wuji": {
        "scene_xml": str(_SCENE_DIR / "scene_kinova_gen3_wuji.xml"),
        "site_name": "kinova_ee_site",
        "site_fallback": None,
        "base_body_name": "base_link",
        "base_body_fallback": None,
        "home_qpos": np.array(
            [0.0, 0.26179939, 3.14159265, -2.26892803, 0.0, 0.95993109, 1.57079633],
            dtype=np.float64,
        ),
        "position_scale": 1.5,
        "hand_type": "wuji",
        "negate_rot_xy": False,
        "skip_tail_joints": 0,
        "num_arm_actuators": 7,
        "num_hand_actuators": 20,
    },
    "rm65": {
        "scene_xml": str(_SCENE_DIR / "scene_rm65.xml"),
        "site_name": "rm65_ee_site",
        "site_fallback": None,
        "base_body_name": "base_link",
        "base_body_fallback": None,
        "home_qpos": np.array(
            [0.0, -0.522, -1.81, 0.0099, 0.782, 0.0],
            dtype=np.float64,
        ),
        "position_scale": 1.5,
        "hand_type": "gripper",
        "negate_rot_xy": False,
        "skip_tail_joints": 0,
        "gripper_actuator_name": "fingers_actuator",
        "gripper_actuator_fallback": None,
        "gripper_joint_names": [],
        "pinch_max_distance": 0.1,
        "gripper_max": 0.82,
        "pinch_inverted": True,
    },
    "rm65_inspire": {
        "scene_xml": str(_SCENE_DIR / "scene_rm65_inspire.xml"),
        "site_name": "rm65_ee_site",
        "site_fallback": None,
        "base_body_name": "base_link",
        "base_body_fallback": None,
        "home_qpos": np.array(
            [0.0, -0.522, -1.81, 0.0099, 0.782, 0.0],
            dtype=np.float64,
        ),
        "position_scale": 1.5,
        "hand_type": "inspire",
        "negate_rot_xy": False,
        "skip_tail_joints": 0,
        "num_arm_actuators": 6,
        "num_hand_actuators": 12,
        "hand_qpos_mapping": [8, 9, 10, 11, 0, 1, 2, 3, 6, 7, 4, 5],
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clamp_pinch_ratio(pinch_distance: float, max_distance: float) -> float:
    if max_distance <= 0:
        return 0.0
    return float(np.clip(pinch_distance / max_distance, 0.0, 1.0))


def _pinch_to_gripper(
    pinch_distance: float, pinch_max: float, gripper_max: float, inverted: bool = False
) -> float:
    ratio = _clamp_pinch_ratio(pinch_distance, pinch_max)
    return gripper_max * ratio if inverted else gripper_max * (1.0 - ratio)


def _apply_initial_pose_single(model, data, home_qpos):
    n = min(model.nq, home_qpos.shape[0])
    data.qpos[:n] = home_qpos[:n]
    n_ctrl = min(model.nu, n)
    if n_ctrl:
        data.ctrl[:n_ctrl] = home_qpos[:n_ctrl]
    mujoco.mj_forward(model, data)


def _apply_initial_pose_kinova_wuji(model, data, home_qpos, num_arm_actuators):
    n = min(model.nq, home_qpos.shape[0])
    data.qpos[:n] = home_qpos[:n]
    n_ctrl = min(num_arm_actuators, model.nu)
    if n_ctrl:
        data.ctrl[:n_ctrl] = home_qpos[:n_ctrl]
    mujoco.mj_forward(model, data)


def _resolve_hand_config(args, hand_type: str) -> str | None:
    if args.hand_config:
        return args.hand_config
    if hand_type == "inspire":
        return str(default_inspire_config_path())
    return None


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def _run_single_arm(config: dict, args: argparse.Namespace) -> None:
    xml_path = Path(args.scene).expanduser().resolve()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    ik_data = mujoco.MjData(model)

    home_qpos = config["home_qpos"]
    hand_type = config.get("hand_type")

    if hand_type == "wuji":
        _apply_initial_pose_kinova_wuji(
            model, data, home_qpos, config.get("num_arm_actuators", 7)
        )
    else:
        _apply_initial_pose_single(model, data, home_qpos)

    site_name = args.site or config["site_name"]
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if site_id == -1 and config.get("site_fallback"):
        site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, config["site_fallback"]
        )
    if site_id == -1:
        raise ValueError(f"Site '{site_name}' not found in model.")

    gripper_actuator_id = -1
    gripper_joint_ids = []
    if hand_type == "gripper":
        gripper_actuator_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, config["gripper_actuator_name"]
        )
        if gripper_actuator_id == -1 and config.get("gripper_actuator_fallback"):
            gripper_actuator_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                config["gripper_actuator_fallback"],
            )
        for jname in config.get("gripper_joint_names", []):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid != -1:
                gripper_joint_ids.append(jid)

    hand_retargeter = None
    if hand_type in ("wuji", "inspire"):
        hand_retargeter = HandRetargeter(
            _resolve_hand_config(args, hand_type), args.hand_side
        )

    mujoco.mj_forward(model, data)
    initial_site_pos = data.site_xpos[site_id].copy()
    initial_site_quat = matrix_to_quaternion(
        data.site_xmat[site_id].reshape(3, 3).copy()
    )

    base_body_name = config.get("base_body_name", "base_link")
    base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_body_name)
    if base_body_id == -1 and config.get("base_body_fallback"):
        base_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, config["base_body_fallback"]
        )
    base_xmat = None
    if base_body_id != -1:
        base_xmat = data.xmat[base_body_id].reshape(3, 3).copy()

    # 摄像头输入
    camera_input = CameraInputAdapter()
    print("  Input: Camera (MediaPipe + Astra Pro depth)")

    tracker = WristTracker(
        initial_site_pos,
        initial_site_quat,
        position_scale=args.position_scale,
        ema_alpha=args.ema_alpha,
        negate_rot_xy=False,
        base_xmat=base_xmat,
    )

    last_log_time = time.time()
    latest_gripper_cmd = None
    latest_hand_qpos = None
    q_sol = data.qpos[: model.nq].copy()

    num_arm_actuators = config.get("num_arm_actuators", model.nu)
    num_hand_actuators = config.get("num_hand_actuators", 0)

    try:
        with viewer.launch_passive(model, data) as vis:
            vis.cam.azimuth = model.vis.global_.azimuth
            vis.cam.elevation = model.vis.global_.elevation
            vis.cam.distance = model.stat.extent * 1.5
            vis.cam.lookat[:] = model.stat.center

            while vis.is_running():
                loop_start = time.time()

                if camera_input.poll():
                    # 夹爪
                    if hand_type == "gripper" and gripper_actuator_id != -1:
                        pinch = camera_input.get_pinch_distance("right")
                        if pinch is not None:
                            latest_gripper_cmd = _pinch_to_gripper(
                                pinch,
                                config["pinch_max_distance"],
                                config["gripper_max"],
                                inverted=config.get("pinch_inverted", False),
                            )

                    # 灵巧手
                    if hand_type in ("wuji", "inspire") and hand_retargeter is not None:
                        pts = camera_input.get_landmarks_mediapipe("right")
                        if pts is not None:
                            result = hand_retargeter.retarget_mediapipe(pts)
                            if result is not None:
                                latest_hand_qpos = result

                    # 手腕位姿
                    wrist = camera_input.get_wrist_pose("right")
                    if wrist is not None:
                        robot_position, robot_quaternion = wrist
                        print(f"[tracker] pos={robot_position}")
                        tracker.update(robot_position, robot_quaternion)

                now = time.time()
                if (
                    tracker.residual is not None
                    and tracker.euler_residual is not None
                    and now - last_log_time > 1.0
                ):
                    print(
                        f"Wrist residual (xyz): {tracker.residual.tolist()} "
                        f"euler: {list(tracker.euler_residual)}"
                    )
                    last_log_time = now

                if tracker.initialized:
                    q_sol_new = solve_pose_ik(
                        model,
                        ik_data,
                        site_id,
                        tracker.target_position,
                        tracker.target_quaternion,
                        data.qpos[: model.nq],
                        rot_weight=args.rot_weight,
                        damping=args.ik_damping,
                        current_q_weight=args.ik_current_weight,
                        home_qpos=home_qpos,
                        skip_tail_joints=config.get("skip_tail_joints", 0),
                    )
                    if np.max(np.abs(np.rad2deg(q_sol_new[:6] - q_sol[:6]))) < 30.0:
                        q_sol = q_sol_new

                if tracker.initialized:
                    if hand_type in ("wuji", "inspire"):
                        for i in range(num_arm_actuators):
                            joint_id = model.actuator_trnid[i, 0]
                            qadr = model.jnt_qposadr[joint_id]
                            data.ctrl[i] = q_sol[qadr]
                        if latest_hand_qpos is not None:
                            mapping = config.get("hand_qpos_mapping")
                            mapped = (
                                latest_hand_qpos[mapping]
                                if mapping
                                else latest_hand_qpos
                            )
                            data.ctrl[
                                num_arm_actuators : num_arm_actuators
                                + num_hand_actuators
                            ] = mapped[:num_hand_actuators]
                    else:
                        if model.nu:
                            ctrl = data.ctrl.copy()
                            for act_id in range(model.nu):
                                if model.actuator_trntype[act_id] != 0:
                                    continue
                                joint_id = model.actuator_trnid[act_id, 0]
                                if joint_id < 0 or joint_id in gripper_joint_ids:
                                    continue
                                qadr = model.jnt_qposadr[joint_id]
                                if qadr < q_sol.shape[0]:
                                    ctrl[act_id] = q_sol[qadr]
                            data.ctrl[:] = ctrl
                        if latest_gripper_cmd is not None and gripper_actuator_id != -1:
                            data.ctrl[gripper_actuator_id] = latest_gripper_cmd

                mujoco.mj_step(model, data)
                vis.sync()

                sleep_time = model.opt.timestep - (time.time() - loop_start)
                if sleep_time > 0:
                    time.sleep(sleep_time)
    finally:
        camera_input.stop()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate single-arm teleoperation with webcam hand tracking.",
    )
    parser.add_argument(
        "--robot",
        required=True,
        choices=list(ROBOT_CONFIGS.keys()),
        help="Robot configuration to use.",
    )
    parser.add_argument(
        "--scene", default=None, help="Override scene XML path."
    )
    parser.add_argument("--site", default=None, help="Override end-effector site name.")
    parser.add_argument(
        "--hand-config", default=None, help="Path to retargeter YAML config."
    )
    parser.add_argument(
        "--hand-side",
        default="right",
        choices=["left", "right"],
        help="Hand side for retargeting.",
    )
    parser.add_argument(
        "--position-scale",
        type=float,
        default=None,
        help="Scale for wrist position residuals.",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.8,
        help="EMA smoothing factor for wrist residuals (0-1).",
    )
    parser.add_argument(
        "--rot-weight", type=float, default=1.0, help="Weight for orientation error in IK."
    )
    parser.add_argument(
        "--ik-damping", type=float, default=1e-3, help="Damping factor for IK solver."
    )
    parser.add_argument(
        "--ik-current-weight",
        type=float,
        default=0.1,
        help="Weight for penalizing deviation from current pose in IK.",
    )
    args = parser.parse_args()

    config = ROBOT_CONFIGS[args.robot]
    if args.scene is None:
        args.scene = config["scene_xml"]
    if args.position_scale is None:
        args.position_scale = config["position_scale"]

    _run_single_arm(config, args)


if __name__ == "__main__":
    main()