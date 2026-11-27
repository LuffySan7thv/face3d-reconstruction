import cv2
import pandas as pd

from src.config import IMAGE_DIR, LANDMARKS_DIR, GEOMETRY_DIR

# نقاط شاخص چهره
IMPORTANT_POINTS = {
    1: "Nose",
    10: "Forehead",
    152: "Chin",
    33: "Left eye",
    263: "Right eye",
    61: "Left mouth",
    291: "Right mouth",
    234: "Left cheek",
    454: "Right cheek",
    168: "Nose bridge",
    197: "Nose center",
    127: "Left face",
    356: "Right face"
}


def inspect_view(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        print("Cannot read:", image_path.name)
        return

    csv_path = LANDMARKS_DIR / (
        f"{image_path.stem}_landmarks.csv"
    )

    points = pd.read_csv(csv_path)

    for landmark_id, label in IMPORTANT_POINTS.items():

        point = points[points["id"] == landmark_id]

        if point.empty:
            continue

        x = int(point.iloc[0]["x_pixel"])
        y = int(point.iloc[0]["y_pixel"])

        cv2.circle(image, (x, y), 5, (0, 0, 255), -1)

        cv2.putText(
            image,
            str(landmark_id),
            (x + 5, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1
        )

    output = GEOMETRY_DIR / f"{image_path.stem}_inspected.jpg"

    cv2.imwrite(str(output), image)

    print("Saved:", output.name)


def main():

    GEOMETRY_DIR.mkdir(parents=True, exist_ok=True)

    for image_path in sorted(IMAGE_DIR.iterdir()):

        if image_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            inspect_view(image_path)


if __name__ == "__main__":
    main()