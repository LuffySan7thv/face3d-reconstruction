import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from src.config import (
    FACE_MODEL,
    LANDMARKS_DIR,
    get_image_paths,
    create_result_directories
)


def extract_landmarks(image_path, detector):
    """استخراج نقاط چهره از یک تصویر"""

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    height, width = image.shape[:2]

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    result = detector.detect(mp_image)

    if not result.face_landmarks:
        print(f"No face detected: {image_path.name}")
        return None

    landmarks = result.face_landmarks[0]

    points = []

    for landmark_id, landmark in enumerate(landmarks):
        points.append({
            "id": landmark_id,
            "x_pixel": landmark.x * width,
            "y_pixel": landmark.y * height,
            "z_relative": landmark.z
        })

    return pd.DataFrame(points)


def extract_all_landmarks():

    create_result_directories()

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(FACE_MODEL)
        ),
        running_mode=RunningMode.IMAGE,
        output_facial_transformation_matrixes=True
    )

    image_paths = get_image_paths()

    if not image_paths:
        raise FileNotFoundError("No input images found.")

    with FaceLandmarker.create_from_options(options) as detector:

        for image_path in image_paths:

            points = extract_landmarks(image_path, detector)

            if points is None:
                continue

            output_path = (
                LANDMARKS_DIR /
                f"{image_path.stem}_landmarks.csv"
            )

            points.to_csv(output_path, index=False)

            print(
                f"{image_path.name}: "
                f"{len(points)} landmarks saved."
            )


if __name__ == "__main__":
    extract_all_landmarks()

