
from pathlib import Path
from collections import deque
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    Path.home() / "models" / "trained" /
    "hands_cnn_top50_best.pt"
)

HAND_MODEL_PATH = (
    PROJECT_ROOT / "models" / "mediapipe" /
    "hand_landmarker.task"
)

MEAN_PATH = PROJECT_ROOT / "models" / "hands_mean.npy"
STD_PATH = PROJECT_ROOT / "models" / "hands_std.npy"

NUM_FRAMES = 16
FEATURE_SIZE = 128
NUM_CLASSES = 50

MAX_IMAGE_DIMENSION = 512
WINDOW_SECONDS = 2.5
PREDICTION_INTERVAL = 0.5

DEVICE = torch.device("cpu")

CLASS_NAMES = [
    "eat", "finish", "halloween", "meet", "what",
    "late", "bring", "visit", "catch", "cool",
    "learn", "tell", "thursday", "table", "man",
    "give", "walk", "take", "hurry", "daughter",
    "police", "play", "always", "family", "africa",
    "cook", "dress", "some", "copy", "how",
    "need", "laugh", "red", "sick", "why",
    "cold", "tired", "because", "center", "please",
    "ugly", "crash", "tall", "all", "hard",
    "go", "can", "internet", "cough", "black"
]

EXPECTED_CLASS_IDS = [
    61, 21, 285, 66, 30, 160, 264, 100, 265, 20,
    121, 98, 99, 28, 45, 64, 15, 131, 290, 151,
    167, 69, 256, 37, 76, 83, 201, 245, 149, 86,
    90, 120, 125, 129, 135, 147, 175, 186, 190,
    234, 252, 198, 48, 18, 286, 5, 35, 292, 269, 19
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# =========================================================
# 2. RESIZE FRAMES - MATCH TRAINING
# =========================================================

def resize_preserving_aspect(frame, max_dimension=512):

    height, width = frame.shape[:2]

    scale = min(
        max_dimension / max(height, width),
        1.0
    )

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    return cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )


# =========================================================
# 3. CNN ARCHITECTURE
# =========================================================

class HandsCNN(nn.Module):

    def __init__(self, input_channels=128, num_classes=50):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(input_channels, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1)
        )

        # Must retain checkpoint-compatible layer positions.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.features(x)
        return self.classifier(x)


# =========================================================
# 4. NORMALIZE HAND LANDMARKS
# =========================================================

def normalize_hand_landmarks(hand):

    hand = np.asarray(hand, dtype=np.float32).copy()

    hand = hand - hand[0]

    scale = np.linalg.norm(hand[9])

    if scale < 0.01:
        scale = 0.01

    return (hand / scale).astype(np.float32)


# =========================================================
# 5. EXTRACT 128 FEATURES
# =========================================================

def extract_frame_features(hands, hands_mean, hands_std):

    features = np.zeros((2, 21, 3), dtype=np.float32)
    presence = np.zeros(2, dtype=np.float32)

    # Same left-to-right ordering as training.
    hands = sorted(hands, key=lambda hand: hand[0].x)

    for hand_slot, hand in enumerate(hands[:2]):

        coordinates = np.array(
            [[point.x, point.y, point.z] for point in hand],
            dtype=np.float32
        )

        features[hand_slot] = normalize_hand_landmarks(
            coordinates
        )

        presence[hand_slot] = 1.0

    features = (features - hands_mean) / hands_std

    # Missing hands must remain zero.
    for hand_slot in range(2):

        if presence[hand_slot] == 0:
            features[hand_slot] = 0.0

    features = features.reshape(-1)

    return np.concatenate(
        [features, presence]
    ).astype(np.float32)


# =========================================================
# 6. DRAW LANDMARKS ON MIRRORED DISPLAY
# =========================================================

def draw_hand_landmarks(frame, hands):

    height, width = frame.shape[:2]

    for hand in hands:

        # Detection uses unmirrored image.
        # Display is mirrored, so invert x.
        points = [
            (
                int((1.0 - landmark.x) * width),
                int(landmark.y * height)
            )
            for landmark in hand
        ]

        for start, end in HAND_CONNECTIONS:

            cv2.line(
                frame,
                points[start],
                points[end],
                (0, 255, 0),
                2
            )

        for x, y in points:

            cv2.circle(
                frame,
                (x, y),
                4,
                (0, 0, 255),
                -1
            )


# =========================================================
# 7. SAMPLE 16 EVENLY SPACED FRAMES
# =========================================================

def sample_sequence(sequence_buffer):

    features = [
        item[1] for item in sequence_buffer
    ]

    indices = np.linspace(
        0,
        len(features) - 1,
        NUM_FRAMES
    ).round().astype(int)

    return np.asarray(
        [features[index] for index in indices],
        dtype=np.float32
    )


# =========================================================
# 8. MAIN WEBCAM APPLICATION
# =========================================================

def main():

    print("\nChecking project files...")

    for path in [
        MODEL_PATH,
        HAND_MODEL_PATH,
        MEAN_PATH,
        STD_PATH
    ]:

        print(path.name, ":", path.exists())

        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    if len(CLASS_NAMES) != NUM_CLASSES:
        raise ValueError("Incorrect number of class names.")

    if len(EXPECTED_CLASS_IDS) != NUM_CLASSES:
        raise ValueError("Incorrect number of class IDs.")

    hands_mean = np.load(MEAN_PATH).astype(np.float32)
    hands_std = np.load(STD_PATH).astype(np.float32)

    if hands_mean.shape != (3,) or hands_std.shape != (3,):
        raise ValueError("Invalid normalization statistics.")

    print("\nLoading trained CNN...")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    top_classes = [
        int(x) for x in checkpoint["top_classes"]
    ]

    if top_classes != EXPECTED_CLASS_IDS:
        raise ValueError(
            "Checkpoint class order does not match "
            "the verified class names."
        )

    model = HandsCNN(
        input_channels=FEATURE_SIZE,
        num_classes=NUM_CLASSES
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    print("CNN loaded successfully!")
    print("Training epoch:", checkpoint["epoch"])
    print("Validation Macro F1:", checkpoint["val_macro_f1"])
    print("Classes:", len(CLASS_NAMES))

    landmarker = None
    camera = None

    sequence_buffer = deque()
    prediction_history = deque(maxlen=3)

    try:

        print("\nInitializing MediaPipe...")

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(HAND_MODEL_PATH)
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35
        )

        landmarker = (
            mp.tasks.vision.HandLandmarker
            .create_from_options(options)
        )

        print("MediaPipe initialized!")
        print("\nOpening webcam...")

        camera = cv2.VideoCapture(
            0,
            cv2.CAP_AVFOUNDATION
        )

        if not camera.isOpened():

            camera.release()
            camera = cv2.VideoCapture(0)

        if not camera.isOpened():

            raise RuntimeError(
                "Could not open webcam. Check macOS camera permissions."
            )

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print("\nWEBCAM STARTED!")
        print("Show your sign to the camera.")
        print("Hold your signing sequence for about 2.5 seconds.")
        print("Press Q to quit.")

        current_label = "Show your hands"
        current_confidence = 0.0

        last_prediction_time = 0.0

        fps_start_time = time.time()
        fps_frame_count = 0
        fps = 0.0

        # -------------------------------------------------
        # WEBCAM LOOP
        # -------------------------------------------------

        while True:

            success, raw_frame = camera.read()

            if not success:
                print("Unable to read webcam frame.")
                break

            now = time.time()

            # Keep original frame unmirrored for detection.
            resized_frame = resize_preserving_aspect(
                raw_frame,
                MAX_IMAGE_DIMENSION
            )

            rgb = cv2.cvtColor(
                resized_frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            result = landmarker.detect(mp_image)
            hands = result.hand_landmarks

            if hands:

                frame_features = extract_frame_features(
                    hands,
                    hands_mean,
                    hands_std
                )

                sequence_buffer.append(
                    (now, frame_features)
                )

                # Retain only the latest temporal window.
                while (
                    sequence_buffer and
                    now - sequence_buffer[0][0] > WINDOW_SECONDS
                ):
                    sequence_buffer.popleft()

            else:

                sequence_buffer.clear()
                prediction_history.clear()

                current_label = "Show your hands"
                current_confidence = 0.0

            # -------------------------------------------------
            # CHECK TEMPORAL WINDOW
            # -------------------------------------------------

            window_ready = (
                len(sequence_buffer) >= NUM_FRAMES
                and
                now - sequence_buffer[0][0]
                >= WINDOW_SECONDS - 0.05
            )

            # -------------------------------------------------
            # CNN PREDICTION
            # -------------------------------------------------

            if hands and window_ready:

                if now - last_prediction_time >= PREDICTION_INTERVAL:

                    sequence = sample_sequence(
                        sequence_buffer
                    )

                    input_tensor = torch.from_numpy(
                        sequence
                    ).unsqueeze(0).to(DEVICE)

                    with torch.inference_mode():

                        logits = model(input_tensor)

                        probabilities = torch.softmax(
                            logits,
                            dim=1
                        )[0].cpu().numpy()

                    prediction_history.append(
                        probabilities
                    )

                    average_probabilities = np.mean(
                        np.stack(prediction_history),
                        axis=0
                    )

                    top_indices = np.argsort(
                        average_probabilities
                    )[-5:][::-1]

                    print("\nTop 5 predictions:")

                    for idx in top_indices:

                        print(
                            CLASS_NAMES[idx],
                            f"{average_probabilities[idx] * 100:.2f}%"
                        )

                    predicted_index = int(
                        np.argmax(average_probabilities)
                    )

                    current_label = CLASS_NAMES[predicted_index]

                    current_confidence = float(
                        average_probabilities[predicted_index]
                    )

                    last_prediction_time = now

            # -------------------------------------------------
            # MIRRORED DISPLAY
            # -------------------------------------------------

            display_frame = cv2.flip(raw_frame, 1)

            draw_hand_landmarks(
                display_frame,
                hands
            )

            if not hands:

                display_label = "Show your hands"

            elif not window_ready:

                display_label = "Collecting 2.5s..."

            else:

                display_label = current_label

            cv2.rectangle(
                display_frame,
                (0, 0),
                (display_frame.shape[1], 125),
                (25, 25, 25),
                -1
            )

            cv2.putText(
                display_frame,
                "WLASL REAL-TIME SIGN RECOGNITION",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display_frame,
                f"Prediction: {display_label}",
                (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2
            )

            cv2.putText(
                display_frame,
                f"Confidence: {current_confidence * 100:.1f}%",
                (15, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            window_duration = 0.0

            if len(sequence_buffer) > 1:

                window_duration = (
                    sequence_buffer[-1][0]
                    - sequence_buffer[0][0]
                )

            cv2.putText(
                display_frame,
                f"Window: {window_duration:.1f}/{WINDOW_SECONDS:.1f}s",
                (display_frame.shape[1] - 245, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )

            # -------------------------------------------------
            # FPS
            # -------------------------------------------------

            fps_frame_count += 1

            elapsed_time = time.time() - fps_start_time

            if elapsed_time >= 5.0:

                fps = fps_frame_count / elapsed_time
                fps_frame_count = 0
                fps_start_time = time.time()

            cv2.putText(
                display_frame,
                f"Average FPS: {fps:.1f}",
                (display_frame.shape[1] - 220, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "WLASL Sign Language Recognition",
                display_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except Exception as error:

        print("\nERROR:", error)
        raise

    finally:

        if camera is not None:
            camera.release()

        if landmarker is not None:
            landmarker.close()

        cv2.destroyAllWindows()

        print("\nWebcam closed.")


if __name__ == "__main__":
    main()
