import cv2
import numpy as np
import pandas as pd

from src.config import (
    IMAGE_DIR,
    LANDMARKS_DIR,
    GEOMETRY_DIR,
    create_result_directories
)


FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356,
    454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21,
    54, 103, 67, 109
]


def create_face_mask(image_path):

    image = cv2.imread(str(image_path))

    csv_path = LANDMARKS_DIR / (
        f"{image_path.stem}_landmarks.csv"
    )

    points = pd.read_csv(csv_path)

    face_points = points[
        points["id"].isin(FACE_OVAL)
    ]

    coordinates = face_points[
        ["x_pixel", "y_pixel"]
    ].to_numpy(dtype=np.int32)

    hull = cv2.convexHull(coordinates)

    height, width = image.shape[:2]

    mask = np.zeros((height, width), dtype=np.uint8)

    cv2.fillConvexPoly(mask, hull, 255)

    return image, mask


def match_face_features():

    create_result_directories()

    reference_path = IMAGE_DIR / "front.png"
    target_path = IMAGE_DIR / "angle_45.jpg"

    image1, mask1 = create_face_mask(reference_path)
    image2, mask2 = create_face_mask(target_path)

    gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=3000)

    kp1, des1 = sift.detectAndCompute(gray1, mask1)
    kp2, des2 = sift.detectAndCompute(gray2, mask2)

    if des1 is None or des2 is None:
        print("Insufficient facial features.")
        return

    matcher = cv2.BFMatcher(cv2.NORM_L2)

    pairs = matcher.knnMatch(des1, des2, k=2)

    good = []

    for pair in pairs:

        if len(pair) < 2:
            continue

        first, second = pair

        if first.distance < 0.75 * second.distance:
            good.append(first)

    print("Face keypoints 1:", len(kp1))
    print("Face keypoints 2:", len(kp2))
    print("Initial matches:", len(good))

    if len(good) < 8:
        print("Not enough matches for geometric verification.")
        return

    p1 = np.float32([
        kp1[m.queryIdx].pt for m in good
    ])

    p2 = np.float32([
        kp2[m.trainIdx].pt for m in good
    ])

    F, inlier_mask = cv2.findFundamentalMat(
        p1,
        p2,
        cv2.FM_RANSAC,
        1.5,
        0.99
    )

    if F is None or inlier_mask is None:
        print("Fundamental matrix estimation failed.")
        return

    inliers = [
        match
        for match, valid in zip(good, inlier_mask.ravel())
        if valid
    ]

    print("Geometric inliers:", len(inliers))

    result = cv2.drawMatches(
        image1,
        kp1,
        image2,
        kp2,
        inliers,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    output = GEOMETRY_DIR / "face_only_matches.jpg"

    cv2.imwrite(str(output), result)

    print("Saved:", output)


if __name__ == "__main__":
    match_face_features()

