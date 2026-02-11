import cv2
import mediapipe as mp
import threading
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class HandTracker:
    def __init__(self):
        BaseOptions = python.BaseOptions
        HandLandmarker = vision.HandLandmarker
        HandLandmarkerOptions = vision.HandLandmarkerOptions
        VisionRunningMode = vision.RunningMode

        # =========================
        # Shared State
        # =========================
        self.latest_result = None
        self.latest_gesture = None
        self.latest_index_pos = None  # (x, y) normalized 0-1

        self.running = True
        self.timestamp = 0

        # =========================
        # MediaPipe Setup
        # =========================
        def result_callback(result, output_image, timestamp_ms):
            self.latest_result = result

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
            running_mode=VisionRunningMode.LIVE_STREAM,
            num_hands=1,
            result_callback=result_callback
        )

        self.landmarker = vision.HandLandmarker.create_from_options(options)

        # =========================
        # Webcam
        # =========================
        self.cap = cv2.VideoCapture(0)

        # =========================
        # Start Thread
        # =========================
        self.thread = threading.Thread(target=self._update_loop, daemon=True)
        self.thread.start()

    # =====================================
    # THREAD LOOP (Runs Independently)
    # =====================================
    def _update_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            self.timestamp += 1
            self.landmarker.detect_async(mp_image, self.timestamp)

            self._process_result()

            # Small sleep to prevent 100% CPU burn
            time.sleep(0.001)

    # =====================================
    # Process MediaPipe Result
    # =====================================
    def _process_result(self):
        if not self.latest_result or not self.latest_result.hand_landmarks:
            self.latest_gesture = None
            self.latest_index_pos = None
            return

        landmarks = self.latest_result.hand_landmarks[0]

        # ===== Index finger position =====
        index_tip = landmarks[8]
        self.latest_index_pos = (index_tip.x, index_tip.y)

        # ===== Finger extended detection =====
        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18]

        extended = []

        for tip, pip in zip(finger_tips, finger_pips):
            extended.append(landmarks[tip].y < landmarks[pip].y)

        thumb_extended = abs(landmarks[4].x - landmarks[3].x) > 0.04
        extended.insert(0, thumb_extended)

        # OPEN PALM
        if all(extended):
            self.latest_gesture = "open_palm"
            return

        # TWO FINGER
        if extended[1] and extended[2] and not extended[3] and not extended[4]:
            self.latest_gesture = "two_finger"
            return

        self.latest_gesture = None

    # =====================================
    # Public API (Non-blocking)
    # =====================================
    def get_gesture(self):
        return self.latest_gesture

    def get_index_position(self):
        return self.latest_index_pos

    def stop(self):
        self.running = False
        self.cap.release()
