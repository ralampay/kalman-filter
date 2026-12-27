import cv2
import numpy as np

from kalman_tracker.kalman import KalmanFilter

def generate_detection(frame_index, rng):
    # Simulate temporary occlusion
    if 45 <= frame_index <= 65:
        return None

    # Actual object movement
    x = 50 + frame_index * 6
    y = 60

    width = 80
    height = 100

    # Simulate detector localization noise
    noise_x = rng.normal(0, 8)
    noise_y = rng.normal(0, 3)

    x1 = x + noise_x
    y1 = y + noise_y

    x2 = x1 + width
    y2 = y1 + height

    return x1, y1, x2, y2

def draw_box(image, box, color, offset_y=0):
    if box is None:
        return

    x1, y1, x2, y2 = map(round, box)

    y1 += offset_y
    y2 += offset_y

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color, 
        2,
    )

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    cv2.circle(
        image,
        (cx, cy),
        4,
        color,
        -1,
    )

WINDOW_WIDTH = 1000
SECTION_HEIGHT = 200
FRAME_COUNT = 120

BACKGROUND = (25, 25, 25)
WHITE = (230, 230, 230)
ORANGE = (0, 165, 255)
BLUE = (255, 160, 50)
GREEN = (60, 220, 60)
RED = (50, 50, 255)

def create_canvas(frame_index):
    image = np.full(
        (SECTION_HEIGHT * 3, WINDOW_WIDTH, 3),
        BACKGROUND,
        dtype=np.uint8,
    )

    sections = [
        ("OBSERVATION", ORANGE),
        ("PREDICTION", BLUE),
        ("ESTIMATE", GREEN),
    ]

    for index, (label, color) in enumerate(sections):
        y = index * SECTION_HEIGHT

        cv2.putText(
            image, 
            label,
            (20, y + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )

        if index > 0:
            cv2.line(
                image,
                (0, y),
                (WINDOW_WIDTH - 1, y),
                (70, 70, 70),
                1,
            )

    cv2.putText(
        image,
        f"Frame {frame_index}",
        (WINDOW_WIDTH - 150, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        WHITE,
        1,
    )

    return image

def main():
    rng = np.random.default_rng(42)

    initial_detection = generate_detection(0, rng)

    kf = KalmanFilter(initial_detection)

    try:
        for frame_index in range(1, FRAME_COUNT):
            image = create_canvas(frame_index)

            # Simulate a new detector measurement
            detection = generate_detection(frame_index, rng)

            # Predict the object's next position
            kf.predict()

            predicted_box = kf.bounding_box()

            # Correct only when a detection is available
            if detection is not None:
                kf.update(detection)

            estimated_box = kf.bounding_box()

            # Draw raw measurement
            draw_box(
                image,
                detection,
                ORANGE,
                offset_y=0,
            )

            # Draw prediction before correction
            draw_box(
                image, 
                predicted_box,
                BLUE,
                offset_y=SECTION_HEIGHT,
            )

            # Draw raw measurement
            draw_box(
                image,
                detection,
                ORANGE,
                offset_y=0,
            )

            # Draw prediction before correction
            draw_box(
                image,
                predicted_box,
                BLUE,
                offset_y=SECTION_HEIGHT,
            )

            # Draw the resulting estimate
            draw_box(
                image,
                estimated_box,
                GREEN,
                offset_y=SECTION_HEIGHT * 2,
            )

            if detection is None:
                cv2.putText(
                    image,
                    "DETECTION MISSING",
                    (350, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    RED,
                    2,
                )

            cv2.imshow("Kalman Filter", image)

            key = cv2.waitKey(80) & 0xFF

            if key in (ord("q"), 27):
                break

    finally:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
