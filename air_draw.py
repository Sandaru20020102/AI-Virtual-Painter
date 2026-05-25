import cv2
import mediapipe as mp
import numpy as np

# Webcam
cap = cv2.VideoCapture(0)

# MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

# Drawing utility
mp_draw = mp.solutions.drawing_utils

# Canvas
canvas = np.zeros((480, 640, 3), dtype=np.uint8)

# Default color (RED)
color = (0, 0, 255)

# Previous finger position
prev_x = 0
prev_y = 0

while True:

    success, frame = cap.read()

    if not success:
        break

    # Flip camera
    frame = cv2.flip(frame, 1)

    # Convert to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process hands
    results = hands.process(rgb)

    # =========================
    # COLOR BUTTONS
    # =========================

    cv2.rectangle(frame, (10, 10), (110, 60), (0, 0, 255), -1)
    cv2.rectangle(frame, (130, 10), (230, 60), (0, 255, 0), -1)
    cv2.rectangle(frame, (250, 10), (350, 60), (255, 0, 0), -1)

    cv2.putText(frame, "RED", (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 255, 255), 2)

    cv2.putText(frame, "GREEN", (140, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 255, 255), 2)

    cv2.putText(frame, "BLUE", (270, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 255, 255), 2)

    # =========================
    # HAND DETECTION
    # =========================

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw hand landmarks
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Index fingertip position
            x = int(hand_landmarks.landmark[8].x * 640)
            y = int(hand_landmarks.landmark[8].y * 480)

            # Draw fingertip circle
            cv2.circle(frame, (x, y), 10, color, -1)

            # =========================
            # COLOR SELECTION
            # =========================

            if y < 60:

                if 10 < x < 110:
                    color = (0, 0, 255)

                elif 130 < x < 230:
                    color = (0, 255, 0)

                elif 250 < x < 350:
                    color = (255, 0, 0)

            # =========================
            # FINGER UP DETECTION
            # =========================

            index_tip_y = hand_landmarks.landmark[8].y
            index_joint_y = hand_landmarks.landmark[6].y

            # Draw only if finger is UP
            if index_tip_y < index_joint_y:

                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = x, y

                cv2.line(
                    canvas,
                    (prev_x, prev_y),
                    (x, y),
                    color,
                    5
                )

                prev_x, prev_y = x, y

            else:
                prev_x = 0
                prev_y = 0

    else:
        prev_x = 0
        prev_y = 0

    # =========================
    # MERGE CANVAS
    # =========================

    frame = cv2.add(frame, canvas)

    # Show output
    cv2.imshow("AI VIRTUAL PAINTER", frame)

    # Keyboard controls
    key = cv2.waitKey(1)

    # Clear canvas
    if key == ord('c'):
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)

    # Quit
    if key == ord('q'):
        break

# Release everything
cap.release()
cv2.destroyAllWindows()