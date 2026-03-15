import cv2
import mediapipe as mp
import pyautogui
from pynput.mouse import Button, Controller
import math
import time
from enum import Enum
from collections import deque

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0


class Gesture(Enum):
    NONE = 0
    MOVE = 1
    LEFT_CLICK = 2
    RIGHT_CLICK = 3
    DRAG = 4
    SCROLL = 5


class GestureMouse:

    def __init__(self):

        # Mouse controller
        self.mouse = Controller()
        self.screen_w, self.screen_h = pyautogui.size()

        # Mediapipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )

        self.drawer = mp.solutions.drawing_utils

        # Cursor smoothing
        self.prev_x = 0
        self.prev_y = 0
        self.smoothening = 6

        # Gesture buffer
        self.gesture_buffer = deque(maxlen=5)

        # Drag state
        self.dragging = False

        # Click cooldown
        self.last_click = 0
        self.cooldown = 0.4

        # Thresholds
        self.PINCH = 0.04
        self.FINGER_TOUCH = 0.05

    def distance(self, p1, p2):
        return math.hypot(p2.x - p1.x, p2.y - p1.y)

    def smooth_cursor(self, x, y):

        curr_x = self.prev_x + (x - self.prev_x) / self.smoothening
        curr_y = self.prev_y + (y - self.prev_y) / self.smoothening

        self.prev_x = curr_x
        self.prev_y = curr_y

        return int(curr_x), int(curr_y)

    def detect_gesture(self, landmarks):

        thumb = landmarks[4]
        index = landmarks[8]
        middle = landmarks[12]

        thumb_index = self.distance(thumb, index)
        thumb_middle = self.distance(thumb, middle)
        index_middle = self.distance(index, middle)

        # Thumb + Index
        if thumb_index < self.PINCH:
            return Gesture.LEFT_CLICK

        # Thumb + Middle
        if thumb_middle < self.PINCH:
            return Gesture.SCROLL

        # Index + Middle
        if index_middle < self.FINGER_TOUCH:
            return Gesture.RIGHT_CLICK

        return Gesture.MOVE

    def stable_gesture(self, gesture):

        self.gesture_buffer.append(gesture)

        if self.gesture_buffer.count(gesture) >= 3:
            return gesture

        return Gesture.NONE

    def execute(self, gesture, landmarks):

        index = landmarks[8]

        screen_x = int(index.x * self.screen_w)
        screen_y = int(index.y * self.screen_h)

        x, y = self.smooth_cursor(screen_x, screen_y)

        current_time = time.time()

        # Cursor move
        if gesture == Gesture.MOVE:
            pyautogui.moveTo(x, y)

        # Left click
        elif gesture == Gesture.LEFT_CLICK:

            if current_time - self.last_click > self.cooldown:
                self.mouse.click(Button.left)
                self.last_click = current_time

        # Right click
        elif gesture == Gesture.RIGHT_CLICK:

            if current_time - self.last_click > self.cooldown:
                self.mouse.click(Button.right)
                self.last_click = current_time

        # Scroll
        elif gesture == Gesture.SCROLL:
            pyautogui.scroll(10)

    def draw_ui(self, frame, gesture):

        cv2.putText(
            frame,
            f"Gesture: {gesture.name}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        instructions = [
            "Index finger → Move",
            "Thumb + Index → Left Click",
            "Index + Middle → Right Click",
            "Thumb + Middle → Scroll",
            "Press Q to Quit"
        ]

        for i, text in enumerate(instructions):
            cv2.putText(
                frame,
                text,
                (20, 80 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1
            )

    def run(self):

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        print("Gesture Mouse Started")
        print("Press Q to Quit")

        prev_time = 0

        while cap.isOpened():

            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (640, 480))

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            result = self.hands.process(rgb)

            gesture = Gesture.NONE

            if result.multi_hand_landmarks:

                hand = result.multi_hand_landmarks[0]

                self.drawer.draw_landmarks(
                    frame,
                    hand,
                    self.mp_hands.HAND_CONNECTIONS
                )

                landmarks = hand.landmark

                gesture = self.detect_gesture(landmarks)
                gesture = self.stable_gesture(gesture)

                if gesture != Gesture.NONE:
                    self.execute(gesture, landmarks)

            self.draw_ui(frame, gesture)

            curr_time = time.time()
            fps = 1 / (curr_time - prev_time + 0.0001)
            prev_time = curr_time

            cv2.putText(
                frame,
                f"FPS: {int(fps)}",
                (500, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.imshow("Gesture Mouse", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    gesture_mouse = GestureMouse()
    gesture_mouse.run()