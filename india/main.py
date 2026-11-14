
import zipfile
import cv2
import numpy as np
import csv
import os
import re
from collections import OrderedDict

# ==========================================
# CONFIGURARE
# ==========================================

MIN_INLIERS = 20
MIN_MATCHES = 40
MIN_RATIO = 0.80
MIN_OVERLAP = 0.60

LOWE_RATIO = 0.75
SIFT_FEATURES = 3000

INPUT_FILE = "test-input.zip"
OUTPUT_FILE = "output.csv"

IMAGE_CACHE_SIZE = 100
FEATURE_CACHE_SIZE = 200

# ==========================================
# INITIALIZARE
# ==========================================

sift = cv2.SIFT_create(nfeatures=SIFT_FEATURES)
matcher = cv2.BFMatcher(cv2.NORM_L2)

image_cache = OrderedDict()
feature_cache = OrderedDict()


# ==========================================
# SALVARE CSV
# ==========================================

def save_output(results):

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "image_a",
            "image_b"
        ])

        writer.writerows(results)


# ==========================================
# CITIRE IMAGINE
# ==========================================

def get_image(zip_file, filename):

    if filename in image_cache:
        image_cache.move_to_end(filename)
        return image_cache[filename]

    try:

        image_bytes = zip_file.read(filename)

        array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            array,
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            return None

        image_cache[filename] = image

        if len(image_cache) > IMAGE_CACHE_SIZE:
            image_cache.popitem(last=False)

        return image

    except Exception:
        return None


# ==========================================
# EXTRAGERE FEATURE-URI SIFT
# ==========================================

def get_features(zip_file, filename):

    if filename in feature_cache:
        feature_cache.move_to_end(filename)
        return feature_cache[filename]

    image = get_image(zip_file, filename)

    if image is None:
        return None

    keypoints, descriptors = sift.detectAndCompute(
        image,
        None
    )

    if descriptors is None or keypoints is None:
        return None

    result = (
        keypoints,
        descriptors,
        image.shape
    )

    feature_cache[filename] = result

    if len(feature_cache) > FEATURE_CACHE_SIZE:
        feature_cache.popitem(last=False)

    return result


# ==========================================
# EXTRAGERE NUMAR DIN NUMELE FISIERULUI
# ==========================================

def get_number(filename):

    name = os.path.basename(filename)

    match = re.search(r"\d+", name)

    if match:
        return int(match.group())

    return None


# ==========================================
# ANALIZA UNEI PERECHI
# ==========================================

def analyze_pair(zip_file, image_a, image_b):

    features_a = get_features(zip_file, image_a)
    features_b = get_features(zip_file, image_b)

    if features_a is None or features_b is None:
        return False

    kp_a, des_a, shape_a = features_a
    kp_b, des_b, shape_b = features_b

    try:

        matches = matcher.knnMatch(
            des_a,
            des_b,
            k=2
        )

    except cv2.error:
        return False

    # Lowe ratio test
    good_matches = []

    for pair in matches:

        if len(pair) < 2:
            continue

        m, n = pair

        if m.distance < LOWE_RATIO * n.distance:
            good_matches.append(m)

    if len(good_matches) < MIN_MATCHES:
        return False

    # Coordonatele punctelor
    src_points = np.float32([
        kp_a[m.queryIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    dst_points = np.float32([
        kp_b[m.trainIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    # Transformare geometrica
    try:

        homography, mask = cv2.findHomography(
            src_points,
            dst_points,
            cv2.RANSAC,
            5.0
        )

    except cv2.error:
        return False

    if homography is None or mask is None:
        return False

    # Verificare inliers
    inliers = int(np.sum(mask))

    if inliers < MIN_INLIERS:
        return False

    inlier_ratio = inliers / len(good_matches)

    if inlier_ratio < MIN_RATIO:
        return False

    # ======================================
    # CALCUL OVERLAP
    # ======================================

    height_a, width_a = shape_a
    height_b, width_b = shape_b

    mask_a = np.ones(
        (height_a, width_a),
        dtype=np.uint8
    ) * 255

    mask_b = np.ones(
        (height_b, width_b),
        dtype=np.uint8
    ) * 255

    try:

        warped_mask = cv2.warpPerspective(
            mask_a,
            homography,
            (width_b, height_b)
        )

    except cv2.error:
        return False

    intersection = cv2.bitwise_and(
        warped_mask,
        mask_b
    )

    intersection_area = np.count_nonzero(intersection)
    area_a = np.count_nonzero(warped_mask)
    area_b = np.count_nonzero(mask_b)

    if area_a == 0 or area_b == 0:
        return False

    overlap = intersection_area / min(area_a, area_b)

    if overlap < MIN_OVERLAP:
        return False

    return True


# ==========================================
# IDENTIFICARE IMAGINI DIN ZIP
# ==========================================

def get_images(zip_file):

    extensions = (
        ".jpg",
        ".jpeg",
        ".png",
        ".webp"
    )

    images = []

    for filename in zip_file.namelist():

        if filename.lower().endswith(extensions):

            if not filename.endswith("/"):
                images.append(filename)

    return images


# ==========================================
# GENERARE PERECHI CANDIDATE
# ==========================================

def generate_candidates(images):

    numbered_images = []

    for filename in images:

        number = get_number(filename)

        if number is not None:
            numbered_images.append(
                (number, filename)
            )

    numbered_images.sort(
        key=lambda x: x[0]
    )

    candidates = []

    for i in range(len(numbered_images)):

        number_a, image_a = numbered_images[i]

        j = i + 1

        while j < len(numbered_images):

            number_b, image_b = numbered_images[j]

            difference = number_b - number_a

            if difference > 2:
                break

            if image_a != image_b:

                candidates.append(
                    (image_a, image_b)
                )

            j += 1

    return candidates


# ==========================================
# PROGRAM PRINCIPAL
# ==========================================

def main():

    # Creamem CSV-ul de la inceput
    save_output([])

    print("Deschidem arhiva:", INPUT_FILE)

    # Verificam existenta arhivei
    if not os.path.exists(INPUT_FILE):

        print("EROARE: test-input.zip nu exista.")
        return

    # Verificam daca este ZIP valid
    if not zipfile.is_zipfile(INPUT_FILE):

        print("EROARE: test-input.zip nu este o arhiva ZIP valida.")
        return

    # Deschidem arhiva
    try:

        zip_file = zipfile.ZipFile(
            INPUT_FILE,
            "r"
        )

    except Exception as error:

        print("EROARE la deschiderea arhivei:", error)
        return

    with zip_file:

        # Gasim imaginile
        images = get_images(zip_file)

        print("Imagini gasite:", len(images))

        if len(images) < 2:

            print("Nu exista suficiente imagini.")
            return

        # Generam perechile candidate
        candidates = generate_candidates(images)

        print("Perechi candidate:", len(candidates))

        results = []

        total = len(candidates)

        # Analizam fiecare pereche
        for index, (image_a, image_b) in enumerate(
            candidates,
            start=1
        ):

            if analyze_pair(
                zip_file,
                image_a,
                image_b
            ):

                results.append(
                    (image_a, image_b)
                )

            if index % 100 == 0 or index == total:

                print(
                    f"Procesate: {index}/{total} | "
                    f"Duplicate gasite: {len(results)}"
                )

        # Salvam rezultatele finale
        save_output(results)

        print("\n==============================")
        print("ANALIZA TERMINATA!")
        print("Imagini:", len(images))
        print("Perechi candidate:", total)
        print("Duplicate gasite:", len(results))
        print("Fisier generat:", OUTPUT_FILE)
        print("==============================")


if __name__ == "__main__":
    main()
