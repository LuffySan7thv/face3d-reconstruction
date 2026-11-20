import cv2
import numpy as np

from src.config import (
    IMAGE_DIR,
    GEOMETRY_DIR,
    get_image_paths,
    create_result_directories
)


def match_features(image1, image2):

    gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

    # استخراج ویژگی ها با SIFT
    sift = cv2.SIFT_create(nfeatures=2000)

    keypoints1, descriptors1 = sift.detectAndCompute(gray1, None)
    keypoints2, descriptors2 = sift.detectAndCompute(gray2, None)

    if descriptors1 is None or descriptors2 is None:
        return None, None, 0, 0

    # تطبیق ویژگی ها
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    pairs = matcher.knnMatch(
        descriptors1,
        descriptors2,
        k=2
    )

    # آزمون نسبت Lowe
    good_matches = []

    for pair in pairs:

        if len(pair) < 2:
            continue

        first, second = pair

        if first.distance < 0.75 * second.distance:
            good_matches.append(first)

    if len(good_matches) < 8:
        return keypoints1, keypoints2, good_matches, 0

    # استخراج مختصات نقاط متناظر
    points1 = np.float32([
        keypoints1[m.queryIdx].pt
        for m in good_matches
    ])

    points2 = np.float32([
        keypoints2[m.trainIdx].pt
        for m in good_matches
    ])

    # تخمین ماتریس بنیادی با RANSAC
    F, mask = cv2.findFundamentalMat(
        points1,
        points2,
        cv2.FM_RANSAC,
        1.5,
        0.99
    )

    if F is None or mask is None:
        return keypoints1, keypoints2, good_matches, 0

    inlier_matches = [
        match
        for match, valid in zip(good_matches, mask.ravel())
        if valid
    ]

    return keypoints1, keypoints2, inlier_matches, len(inlier_matches)


def run_matching():

    create_result_directories()

    image_paths = get_image_paths()

    if len(image_paths) < 2:
        raise ValueError("At least two images are required.")

    # نمای روبه رو را مرجع قرار می دهیم
    reference_path = next(
        (p for p in image_paths if p.stem == "front"),
        None
    )

    if reference_path is None:
        raise FileNotFoundError("front image not found.")

    reference = cv2.imread(str(reference_path))

    for image_path in image_paths:

        if image_path == reference_path:
            continue

        current = cv2.imread(str(image_path))

        if current is None:
            print("Cannot read:", image_path.name)
            continue

        kp1, kp2, matches, inliers = match_features(
            reference,
            current
        )

        if matches is None:
            print(f"{image_path.name}: insufficient features.")
            continue

        print(
            f"{image_path.name}: "
            f"{len(matches)} matched features, "
            f"{inliers} geometric inliers."
        )

        visualization = cv2.drawMatches(
            reference,
            kp1,
            current,
            kp2,
            matches,
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )

        output_path = (
            GEOMETRY_DIR /
            f"matches_front_{image_path.stem}.jpg"
        )

        cv2.imwrite(str(output_path), visualization)

        print("Saved:", output_path)


if __name__ == "__main__":
    run_matching()
