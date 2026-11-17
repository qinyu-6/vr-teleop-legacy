"""
摄像头输入适配器：带预热缓冲与首帧延迟标定功能（含拇指尖识别 + 可信性过滤）
"""
from collections import deque
import cv2
import numpy as np
import mediapipe as mp
from openni import openni2
import time

REDIST_PATH = "/home/ljl/project/lingqiaoshou/vr_teleop-master/camera_input/OpenNI-Linux-x64-2.3/Redist"
COLOR_DEVICE = 2 

Y_OFFSET = 0
SAMPLE_RADIUS = 3
Z_HISTORY_LEN = 10
MIN_VALID_Z_MM = 500
MAX_VALID_Z_MM = 1400
MAX_JUMP_MM = 500
UNLOCK_FRAMES = 8
FAR_Z_MAX_MM = 2500.0

SCALE_XY = 3.0    
DEPTH_SCALE = 1.5 
SHOW_DEBUG_VIEW = True

# 拇指可信性判据阈值
THUMB_MIN_DIST_TO_IP_PX = 8.0     # 4 与 3 的最小像素距离，过小视为塌陷
THUMB_MIN_DIST_TO_PINKY_PX = 25.0 # 4 与 20 的最小像素距离，过小视为混淆
THUMB_IN_FRAME_MARGIN = 0.02      # 4 号点归一化坐标需在 [margin, 1-margin] 内


class CameraInputAdapter:
    def __init__(self, camera_id=COLOR_DEVICE):
        openni2.initialize(REDIST_PATH)
        
        self._dev = openni2.Device.open_any()
        self._depth_stream = self._dev.create_depth_stream()
        self._depth_stream.start()
        
        if self._dev.is_image_registration_mode_supported(openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR):
            self._dev.set_image_registration_mode(openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR)

        self._cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False, 
            max_num_hands=1,
            model_complexity=0, 
            min_detection_confidence=0.5, 
            min_tracking_confidence=0.5,
        )
        self._mp_draw = mp.solutions.drawing_utils

        self._z_history = deque(maxlen=Z_HISTORY_LEN)
        self._pending_vals = deque(maxlen=UNLOCK_FRAMES)
        self._last_smoothed_z = 0.0
        self._anchor_z_mm = 0.0
        self._anchor_hand_size = 0.0

        self._latest_landmarks_21x3 = None
        self._latest_wrist_pos_m = None
        self._latest_pinch = None
        
        self._initial_depth = None
        self._initial_wrist_x = None
        self._initial_wrist_y = None

        # --- 预热与标定机制变量 ---
        self._warmup_frames = 30
        self._warmup_count = 0
        self._calib_start_time = None
        self._calib_lengths = []
        
        self._base_lengths = None      # 5维：拇指/食指/中指/无名指/小指
        self._frame_count = 0
        self._last_fps_time = time.time()

        # --- 拇指可信性过滤状态 ---
        self._last_valid_thumb_tip = None   # 上一帧可信的 4 号点 (x, y)

    def _sample_depth_median(self, depth_mm, cx, cy, radius=SAMPLE_RADIUS):
        h, w = depth_mm.shape
        x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
        patch = depth_mm[y0:y1, x0:x1]
        valid = patch[patch > 0]
        if valid.size == 0: return 0.0
        return float(np.median(valid))

    def _sample_multi_point(self, depth_mm, points):
        vals = []
        h, w = depth_mm.shape
        for (px, py) in points:
            if not (0 <= px < w and 0 <= py < h): continue
            v = self._sample_depth_median(depth_mm, px, py)
            if MIN_VALID_Z_MM <= v <= MAX_VALID_Z_MM:
                vals.append(v)
        if not vals: return 0.0
        return float(np.median(vals))

    def _is_thumb_tip_valid(self, raw_landmarks, w, h):
        """判断 MediaPipe 的 4 号点是否可信；返回 (bool, 原因字符串)。"""
        tip = raw_landmarks[4, :2]
        ip  = raw_landmarks[3, :2]
        pinky = raw_landmarks[20, :2]

        # 1) 是否在画面内
        if not (THUMB_IN_FRAME_MARGIN <= tip[0] <= 1.0 - THUMB_IN_FRAME_MARGIN and
                THUMB_IN_FRAME_MARGIN <= tip[1] <= 1.0 - THUMB_IN_FRAME_MARGIN):
            return False, "out_of_frame"

        # 2) 4 到 3 的像素距离（塌陷时两者几乎重合）
        d_tip_ip = float(np.linalg.norm((tip - ip) * np.array([w, h])))
        if d_tip_ip < THUMB_MIN_DIST_TO_IP_PX:
            return False, "collapse_to_ip"

        # 3) 4 到 20 的像素距离（与小指混淆时过近）
        d_tip_pinky = float(np.linalg.norm((tip - pinky) * np.array([w, h])))
        if d_tip_pinky < THUMB_MIN_DIST_TO_PINKY_PX:
            return False, "confuse_with_pinky"

        return True, "ok"

    def poll(self) -> bool:
        ret, color = self._cap.read()
        if not ret: return False
        dframe = self._depth_stream.read_frame()
        depth = np.frombuffer(dframe.get_buffer_as_uint16(), dtype=np.uint16)
        depth = depth.reshape((dframe.height, dframe.width)).astype(np.float32)

        if SHOW_DEBUG_VIEW: vis = color.copy()

        # ==========================================
        # 阶段 1：预热缓冲
        # ==========================================
        if self._warmup_count < self._warmup_frames:
            self._warmup_count += 1
            if SHOW_DEBUG_VIEW:
                cv2.putText(vis, f"System Warming Up... ({self._warmup_count}/{self._warmup_frames})", 
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow("Camera Input", vis)
                cv2.waitKey(1)
            return False

        rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)

        if not results.multi_hand_landmarks:
            self._latest_wrist_pos_m = None
            if SHOW_DEBUG_VIEW:
                cv2.putText(vis, "NO HAND", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow("Camera Input", vis)
                if cv2.waitKey(1) & 0xFF == ord('q'): raise KeyboardInterrupt
            return False

        lm = results.multi_hand_landmarks[0]
        h, w = color.shape[:2]
        
        raw_landmarks = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)

        # ==========================================
        # 阶段 2：延迟标定（五指）
        # ==========================================
        tip_indices = [4, 8, 12, 16, 20]
        
        if self._base_lengths is None:
            if self._calib_start_time is None:
                self._calib_start_time = time.time()
                
            elapsed = time.time() - self._calib_start_time
            
            if SHOW_DEBUG_VIEW:
                for idx in tip_indices:
                    p = lm.landmark[idx]
                    cv2.circle(vis, (int(p.x * w), int(p.y * h)), 5, (255, 0, 0), -1)
                cv2.putText(vis, f"PLEASE OPEN PALM! Calibrating: {max(0, 2.0 - elapsed):.1f}s", 
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            if elapsed < 2.0:
                current_lengths = [np.linalg.norm(raw_landmarks[idx, :2] - raw_landmarks[0, :2]) for idx in tip_indices]
                self._calib_lengths.append(current_lengths)
            else:
                if len(self._calib_lengths) > 0:
                    self._base_lengths = np.percentile(np.array(self._calib_lengths), 90, axis=0)
                    print(f"[Calibration Success] Base lengths (thumb/index/middle/ring/pinky): {self._base_lengths}")
                else:
                    self._calib_start_time = None
            
            if SHOW_DEBUG_VIEW:
                cv2.imshow("Camera Input", vis)
                if cv2.waitKey(1) & 0xFF == ord('q'): raise KeyboardInterrupt
            return False

        # ==========================================
        # 阶段 3：拇指可信性过滤（在运动学约束之前）
        # ==========================================
        thumb_ok, thumb_reason = self._is_thumb_tip_valid(raw_landmarks, w, h)

        if thumb_ok:
            # 记录可信的拇指尖，供下一帧不可信时保持
            self._last_valid_thumb_tip = raw_landmarks[4, :2].copy()
        else:
            # 不可信：用上一帧可信值替换，避免仿真抽搐
            if self._last_valid_thumb_tip is not None:
                raw_landmarks[4, 0] = self._last_valid_thumb_tip[0]
                raw_landmarks[4, 1] = self._last_valid_thumb_tip[1]

        if SHOW_DEBUG_VIEW:
            # 绿色 T 圈画在“修正后”的 4 号点位置，便于确认保持效果
            tx, ty = int(raw_landmarks[4, 0] * w), int(raw_landmarks[4, 1] * h)
            color_t = (0, 255, 0) if thumb_ok else (0, 0, 255)
            cv2.circle(vis, (tx, ty), 8, color_t, 2)
            cv2.putText(vis, "T" + ("" if thumb_ok else "*"), (tx + 8, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_t, 1)
            cv2.putText(vis, f"thumb:{thumb_reason}", (10, 84),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_t, 1)

        # ==========================================
        # 阶段 4：四指运动学约束（拇指已被过滤，这里只对 8/12/16/20 做缩回修正）
        # ==========================================
        for i, idx in enumerate([8, 12, 16, 20]):
            current_len = np.linalg.norm(raw_landmarks[idx, :2] - raw_landmarks[0, :2])
            base_len = self._base_lengths[i + 1]   # 跳过索引 0（拇指）

            if current_len < base_len * 0.6:
                direction = raw_landmarks[idx, :2] - raw_landmarks[0, :2]
                if np.linalg.norm(direction) > 1e-5:
                    new_pos = raw_landmarks[0, :2] + direction * 0.3
                    raw_landmarks[idx, 0] = new_pos[0]
                    raw_landmarks[idx, 1] = new_pos[1]
                    if SHOW_DEBUG_VIEW:
                        cv2.circle(vis, (int(new_pos[0]*w), int(new_pos[1]*h)), 5, (0, 0, 255), -1)

        self._latest_landmarks_21x3 = raw_landmarks

        # 后续深度计算逻辑（保持不变）
        thumb_tip = self._latest_landmarks_21x3[4, :2]
        index_tip = self._latest_landmarks_21x3[8, :2]
        self._latest_pinch = float(np.linalg.norm(thumb_tip - index_tip))

        idx_list = [0, 1, 5, 9, 13, 17]
        points = []
        for idx in idx_list:
            p = self._latest_landmarks_21x3[idx]
            points.append((int(p[0] * w), int(p[1] * h) + Y_OFFSET))

        wrist = self._latest_landmarks_21x3[0]
        cx, cy = int(wrist[0] * w), int(wrist[1] * h)
        
        mid_mcp = self._latest_landmarks_21x3[9]
        hx, hy = int(mid_mcp[0] * w), int(mid_mcp[1] * h)
        hand_size_px = float(np.hypot(hx - cx, hy - cy))

        z_mm = self._sample_multi_point(depth, points)

        if MIN_VALID_Z_MM <= z_mm <= MAX_VALID_Z_MM:
            self._anchor_z_mm = z_mm
            self._anchor_hand_size = hand_size_px
            prev = self._last_smoothed_z * 1000.0 if self._last_smoothed_z > 0 else z_mm
            if abs(z_mm - prev) < MAX_JUMP_MM:
                self._z_history.append(z_mm)
                self._pending_vals.clear()
            else:
                self._pending_vals.append(z_mm)
                if len(self._pending_vals) == UNLOCK_FRAMES:
                    spread = max(self._pending_vals) - min(self._pending_vals)
                    if spread < MAX_JUMP_MM:
                        self._z_history.clear()
                        self._z_history.extend(self._pending_vals)
                        self._pending_vals.clear()
        else:
            if self._anchor_z_mm > 0 and self._anchor_hand_size > 0 and hand_size_px > 0:
                ratio = self._anchor_hand_size / hand_size_px
                z_far = min(self._anchor_z_mm * ratio, FAR_Z_MAX_MM)
                if z_far >= MAX_VALID_Z_MM:
                    self._z_history.append(z_far)

        if len(self._z_history) > 0:
            self._last_smoothed_z = float(np.median(self._z_history)) / 1000.0

        if self._last_smoothed_z <= 0:
            self._latest_wrist_pos_m = None
            return False

        if self._initial_depth is None:
            self._initial_depth = self._last_smoothed_z
            self._initial_wrist_x = wrist[0]
            self._initial_wrist_y = wrist[1]

        delta_z = self._last_smoothed_z - self._initial_depth
        x_m = -delta_z * DEPTH_SCALE      
        y_m = (wrist[0] - self._initial_wrist_x) * SCALE_XY  
        z_m = -(wrist[1] - self._initial_wrist_y) * SCALE_XY  

        self._latest_wrist_pos_m = np.array([x_m, y_m, z_m], dtype=np.float64)

        self._frame_count += 1
        if time.time() - self._last_fps_time > 1.0:
            print(f"[Camera FPS] {self._frame_count}")
            self._frame_count = 0
            self._last_fps_time = time.time()

        if SHOW_DEBUG_VIEW:
            self._mp_draw.draw_landmarks(vis, lm, self._mp_hands.HAND_CONNECTIONS)
            cv2.putText(vis, f"delta_pos=({x_m:.2f},{y_m:.2f},{z_m:.2f})", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            cv2.imshow("Camera Input", vis)
            if cv2.waitKey(1) & 0xFF == ord('q'): raise KeyboardInterrupt
        return True

    def get_wrist_pose(self, side="right"):
        if self._latest_wrist_pos_m is None: return None
        quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        return self._latest_wrist_pos_m.copy(), quat

    def get_landmarks_mediapipe(self, side="right"):
        return self._latest_landmarks_21x3

    def get_pinch_distance(self, side="right"):
        return self._latest_pinch

    def stop(self):
        self._cap.release()
        self._depth_stream.stop()
        openni2.unload()
        self._hands.close()
        cv2.destroyAllWindows()