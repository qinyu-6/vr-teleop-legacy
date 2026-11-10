"""
OpenNI2 深度 + MediaPipe 手腕采样测试。
彩色走 OpenCV /dev/video2，深度走 OpenNI2，开启 D2C 对齐。
多点采样投票 + 时域平滑 + 跳变检测（带连续一致帧解锁）+ 丢帧缓存。
"""

import os
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from openni import openni2

REDIST_PATH = "/home/ljl/project/lingqiaoshou/vr_teleop-master/camera_input/OpenNI-Linux-x64-2.3/Redist"
COLOR_DEVICE = 2

Y_OFFSET = 0
SAMPLE_RADIUS = 3
Z_HISTORY_LEN = 10

MIN_VALID_Z_MM = 500
MAX_VALID_Z_MM = 2500
MAX_JUMP_MM = 500          # 单帧跳变阈值放宽
UNLOCK_FRAMES = 8          # 连续多少帧一致则强制解锁


def sample_depth_median(depth_mm, cx, cy, radius=SAMPLE_RADIUS):
    h, w = depth_mm.shape
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    patch = depth_mm[y0:y1, x0:x1]
    valid = patch[patch > 0]
    if valid.size == 0:
        return 0.0
    return float(np.median(valid))


def sample_multi_point(depth_mm, points, radius=SAMPLE_RADIUS):
    h, w = depth_mm.shape
    vals = []
    for (px, py) in points:
        if not (0 <= px < w and 0 <= py < h):
            continue
        v = sample_depth_median(depth_mm, px, py, radius)
        if MIN_VALID_Z_MM <= v <= MAX_VALID_Z_MM:
            vals.append(v)
    if not vals:
        return 0.0
    return float(np.median(vals))


def main():
    openni2.initialize(REDIST_PATH)
    dev = openni2.Device.open_any()
    print("Device info:", dev.get_device_info())

    depth_stream = dev.create_depth_stream()
    depth_stream.start()

    if dev.is_image_registration_mode_supported(openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR):
        dev.set_image_registration_mode(openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR)
        print("D2C 对齐已设置")
    else:
        print("WARNING: 设备不支持 D2C 对齐")

    cap = cv2.VideoCapture(COLOR_DEVICE, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.4,
    )
    mp_draw = mp.solutions.drawing_utils

    z_history = deque(maxlen=Z_HISTORY_LEN)
    last_wrist = None
    last_smoothed_z = 0.0

    # 连续一致帧解锁机制
    pending_vals = deque(maxlen=UNLOCK_FRAMES)

    print("按 q 退出")
    try:
        while True:
            ret, color = cap.read()
            if not ret:
                break

            dframe = depth_stream.read_frame()
            depth = np.frombuffer(dframe.get_buffer_as_uint16(), dtype=np.uint16)
            depth = depth.reshape((dframe.height, dframe.width))
            depth_mm = depth.astype(np.float32)

            rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            h, w = color.shape[:2]
            dh, dw = depth_mm.shape

            detected = False
            cx = cy = 0
            z_mm = 0.0
            sample_points = []

            if results.multi_hand_landmarks:
                lm = results.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(color, lm, mp_hands.HAND_CONNECTIONS)

                for idx in [0, 9, 5]:
                    p = lm.landmark[idx]
                    px = int(p.x * w)
                    py = int(p.y * h) + Y_OFFSET
                    sample_points.append((px, py))

                wrist = lm.landmark[0]
                cx, cy = int(wrist.x * w), int(wrist.y * h)

                z_mm = sample_multi_point(depth_mm, sample_points)

                if MIN_VALID_Z_MM <= z_mm <= MAX_VALID_Z_MM:
                    prev_z_mm = last_smoothed_z * 1000.0 if last_smoothed_z > 0 else z_mm
                    if abs(z_mm - prev_z_mm) < MAX_JUMP_MM:
                        detected = True
                        z_history.append(z_mm)
                        last_wrist = (cx, cy)
                        pending_vals.clear()
                    else:
                        # 与当前平滑值差距大，先挂起观察
                        pending_vals.append(z_mm)
                        if len(pending_vals) == UNLOCK_FRAMES:
                            spread = max(pending_vals) - min(pending_vals)
                            # 连续 N 帧彼此一致，说明是真移动，不是噪声
                            if spread < MAX_JUMP_MM:
                                z_history.clear()
                                z_history.extend(pending_vals)
                                last_wrist = (cx, cy)
                                detected = True
                                pending_vals.clear()
                                print(f"跳变解锁: 新基准={np.median(z_history)/1000.0:.3f} m")
                            else:
                                print(f"跳变丢弃(不一致): "
                                      f"z_raw={z_mm/1000.0:.3f} prev={last_smoothed_z:.3f}")
                        else:
                            print(f"跳变挂起({len(pending_vals)}/{UNLOCK_FRAMES}): "
                                  f"z_raw={z_mm/1000.0:.3f} prev={last_smoothed_z:.3f}")

            if len(z_history) > 0:
                last_smoothed_z = float(np.median(z_history)) / 1000.0

            for (px, py) in sample_points:
                if 0 <= px < w and 0 <= py < h:
                    cv2.circle(color, (px, py), 4, (255, 0, 0), -1)

            if detected:
                cv2.circle(color, (cx, cy), 12, (0, 0, 255), 2)
                cv2.putText(color, f"WRIST {last_smoothed_z:.3f} m",
                            (cx + 15, cy), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2)
                print(f"wrist=({cx},{cy}) z_raw={z_mm/1000.0:.3f} "
                      f"z_smooth={last_smoothed_z:.3f}")
            elif last_wrist is not None:
                cx, cy = last_wrist
                cv2.circle(color, (cx, cy), 12, (0, 165, 255), 2)
                cv2.putText(color, f"WRIST {last_smoothed_z:.3f} m (cached)",
                            (cx + 15, cy), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 165, 255), 2)
            else:
                cv2.putText(color, "NO HAND", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.imshow("Depth + Wrist (unlock)", color)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        depth_stream.stop()
        openni2.unload()
        hands.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()