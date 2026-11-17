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

# 配置字典：直接替换为你实验室的 RM65 + Inspire 单臂配置
ROBOT_CONFIGS = {
    "rm65_inspire": {
        "scene_xml": str(_SCENE_DIR / "scene_rm65_inspire.xml"),
        "site_name": "rm65_ee_site",
        "base_body_name": "base_link",
        "home_qpos": np.array(
            [0.0, -0.522, -1.81, 0.0099, 0.782, 0.0],
            dtype=np.float64,
        ),
        "position_scale": 1.5,  # 手腕位置缩放比例
        "num_arm_actuators": 6,
        "num_hand_actuators": 12,
        # 灵魂洗牌映射：把重定向算出的标准 12 轴角度，映射给 MuJoCo 模型真实的电机索引
        "hand_qpos_mapping": [8, 9, 10, 11, 0, 1, 2, 3, 6, 7, 4, 5],
    }
}

def _run_single_arm(config: dict, args: argparse.Namespace) -> None:
    # 1. 加载模型与初始姿态
    model = mujoco.MjModel.from_xml_path(str(Path(config["scene_xml"]).resolve()))
    data = mujoco.MjData(model)
    ik_data = mujoco.MjData(model)

    home_qpos = config["home_qpos"]
    data.qpos[:len(home_qpos)] = home_qpos
    mujoco.mj_forward(model, data)

    # 2. 寻找末端控制点
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, config["site_name"])
    if site_id == -1:
        raise ValueError(f"Site '{config['site_name']}' not found in model.")
    
    # 初始化末端位姿与底座矩阵
    initial_site_pos = data.site_xpos[site_id].copy()
    initial_site_quat = matrix_to_quaternion(data.site_xmat[site_id].reshape(3, 3).copy())
    base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, config["base_body_name"])
    base_xmat = data.xmat[base_body_id].reshape(3, 3).copy() if base_body_id != -1 else None

    # 3. 加载灵巧手重定向器 (Inspire)
    inspire_cfg = str(default_inspire_config_path())
    hand_retargeter = HandRetargeter(inspire_cfg, "right")

    # 4. 启动摄像头输入
    camera_input = CameraInputAdapter()
    print("  Input: Camera (MediaPipe + Astra Pro depth) -> RM65 + Inspire")
    
    # 初始化滤波器 (死区 + 平滑度)
    tracker = WristTracker(
        initial_site_pos, initial_site_quat,
        position_scale=config["position_scale"], 
        ema_alpha=0.5,
        negate_rot_xy=False, 
        base_xmat=base_xmat,
    )

    latest_hand_qpos = None
    q_sol = data.qpos[:model.nq].copy()
    
    # 获取电机数量
    num_arm_actuators = config["num_arm_actuators"]
    num_hand_actuators = config["num_hand_actuators"]

    # 安全锁变量：防止启动时乱跳
    start_time = time.time()
    last_q_target = q_sol.copy()

    try:
        with viewer.launch_passive(model, data) as vis:
            # 设置一个好观察的视角
            vis.cam.azimuth = 140.0
            vis.cam.elevation = -25.0
            vis.cam.distance = 1.5
            vis.cam.lookat[:] = [0.0, 0.0, 0.5]

            while vis.is_running():
                loop_start = time.time()

                # --- 接收摄像头数据 ---
                if camera_input.poll():
                    # 1. 手腕位姿更新 (虽然不控制手臂，但 tracker 还是更新一下，方便以后恢复)
                    wrist = camera_input.get_wrist_pose("right")
                    if wrist is not None:
                        robot_position, robot_quaternion = wrist
                        tracker.update(robot_position, robot_quaternion)

                    # 2. 灵巧手重定向 (21 个关节 -> 12 个关节)
                    if hand_retargeter.available:
                        pts = camera_input.get_landmarks_mediapipe("right")
                        if pts is not None:
                            result = hand_retargeter.retarget_mediapipe(pts)
                            if result is not None:
                                latest_hand_qpos = result

                # =========================================================
                # 核心修改区：把机械臂的控制注释掉，只保留灵巧手的控制
                # =========================================================
                # if tracker.initialized:
                #     # 启动 1 秒安全锁
                #     if time.time() - start_time < 1.0:
                #         q_target = q_sol.copy()
                #     else:
                #         q_target = solve_pose_ik(
                #             model, ik_data, site_id,
                #             tracker.target_position,
                #             tracker.target_quaternion,
                #             data.qpos[: model.nq],
                #             rot_weight=0.0, # 忽略姿态防止奇异点乱扭
                #             damping=0.01,
                #             current_q_weight=0.1,
                #             home_qpos=home_qpos,
                #             skip_tail_joints=0,
                #         )
                        
                #         # 防跳变保护
                #         delta_q = q_target - last_q_target
                #         if np.max(np.abs(np.rad2deg(delta_q[:6]))) > 15.0:
                #             q_target = last_q_target + delta_q * 0.2
                        
                #         last_q_target = q_target.copy()
                #         q_sol = q_target

                #     # 3. 写入机械臂电机
                #     if model.nu:
                #         ctrl = data.ctrl.copy()
                #         for i in range(num_arm_actuators):
                #             joint_id = model.actuator_trnid[i, 0]
                #             qadr = model.jnt_qposadr[joint_id]
                #             ctrl[i] = q_sol[qadr]
                #         data.ctrl[:] = ctrl
                    
                # =========================================================
                # 只保留灵巧手电机控制
                if latest_hand_qpos is not None:
                    mapping = config.get("hand_qpos_mapping")
                    mapped = latest_hand_qpos[mapping] if mapping else latest_hand_qpos
                    # 将 12 个手指电机指令写入 data.ctrl 的 6~17 号位置
                    data.ctrl[num_arm_actuators : num_arm_actuators + num_hand_actuators] = (
                        mapped[:num_hand_actuators]
                    )

                # --- 推进仿真 ---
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