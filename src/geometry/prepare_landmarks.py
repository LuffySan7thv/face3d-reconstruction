import cv2
import numpy as np
import pandas as pd

from src.config import (
    LANDMARKS_DIR,
    GEOMETRY_DIR,
    get_image_paths,
    create_result_directories
)


def prepare_view(image_path):

    # خواندن تصویر
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read: {image_path.name}")

    height, width = image.shape[:2]

    # خواندن نقاط استخراج شده
    csv_path = LANDMARKS_DIR / f"{image_path.stem}_landmarks.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"Missing landmarks: {csv_path}")

    points = pd.read_csv(csv_path)

    # بررسی ستون های ضروری
    required = ["id", "x_pixel", "y_pixel", "z_relative"]

    if not all(column in points.columns for column in required):
        raise ValueError(f"Invalid columns in {csv_path.name}")

    # بررسی شناسه های تکراری
    if points["id"].duplicated().any():
        raise ValueError(f"Duplicate landmark IDs: {image_path.name}")

    # بررسی داده های نامعتبر
    if not np.isfinite(
        points[["x_pixel", "y_pixel", "z_relative"]].to_numpy()
    ).all():
        raise ValueError(f"Invalid numerical values: {image_path.name}")

    # تبدیل مختصات پیکسلی به مختصات نرمال
    points["x_norm"] = points["x_pixel"] / width
    points["y_norm"] = points["y_pixel"] / height

    # اطلاعات تصویر
    points["image_width"] = width
    points["image_height"] = height
    points["view"] = image_path.stem

    return points


def prepare_all_views():

    create_result_directories()

    image_paths = get_image_paths()

    if not image_paths:
        raise FileNotFoundError("No images found.")

    all_views = []

    for image_path in image_paths:

        points = prepare_view(image_path)

        all_views.append(points)

        print(
            f"{image_path.name}: "
            f"{len(points)} points prepared."
        )

    # ترکیب داده های تمام نماها
    combined = pd.concat(all_views, ignore_index=True)

    output_path = GEOMETRY_DIR / "all_views_landmarks.csv"

    combined.to_csv(output_path, index=False)

    print("\nTotal points:", len(combined))
    print("Number of views:", len(all_views))
    print("Saved to:", output_path)


if __name__ == "__main__":
    prepare_all_views()

