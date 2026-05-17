from __future__ import annotations

import json
import pickle
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*",
    category=UserWarning,
)

import face_recognition

from common import (
    FACE_DIR,
    LEGACY_DATASET_DIR,
    MODEL_DIR,
    MODEL_PATH,
    PEOPLE_JSON_PATH,
    ensure_directories,
)


def load_people_mapping() -> dict[str, str]:
    # 兼容旧工程中的 people.json，把 Person01 这类目录名映射成真实姓名。
    if not PEOPLE_JSON_PATH.exists():
        return {}

    data = None
    for encoding in ("utf-8", "utf-8-sig", "gbk", "gb18030"):
        try:
            with PEOPLE_JSON_PATH.open("r", encoding=encoding) as file:
                data = json.load(file)
            break
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue

    if not isinstance(data, dict):
        return {}

    mapping: dict[str, str] = {}
    for person_id, info in data.items():
        if not isinstance(info, dict):
            continue
        name = str(info.get("name", "")).strip()
        student_id = str(info.get("student_id", "")).strip()
        mapping[str(person_id)] = name or student_id or str(person_id)
    return mapping


def append_images_from_dir(
    image_paths: list[tuple[str, Path]],
    root_dir: Path,
    people_mapping: dict[str, str] | None = None,
) -> None:
    # 扫描某个目录下的所有图片，并为每张图片附上所属人员名称。
    if not root_dir.exists():
        return

    for person_dir in sorted(root_dir.iterdir()):
        if not person_dir.is_dir():
            continue
        person_name = people_mapping.get(person_dir.name, person_dir.name) if people_mapping else person_dir.name

        for pattern in ("*.jpg", "*.png", "*.jpeg"):
            for image_path in sorted(person_dir.glob(pattern)):
                image_paths.append((person_name, image_path))


def load_training_images() -> list[tuple[str, Path]]:
    # 同时兼容“新采集数据”和“旧工程数据”两种来源。
    image_paths: list[tuple[str, Path]] = []
    append_images_from_dir(image_paths, FACE_DIR)
    append_images_from_dir(image_paths, LEGACY_DATASET_DIR, load_people_mapping())
    return image_paths


def main() -> None:
    training_images = load_training_images()
    if not training_images:
        raise RuntimeError(
            "No training images found. Collect new faces first or place images in data/dataset."
        )

    ensure_directories([MODEL_DIR])

    print(f"Training started. Images found: {len(training_images)}")

    encodings_by_person: dict[str, list[np.ndarray]] = defaultdict(list)
    used_count = 0
    skipped_count = 0

    for person_name, image_path in training_images:
        image = face_recognition.load_image_file(image_path)
        face_locations = face_recognition.face_locations(image, model="hog")

        # 为了保证训练质量，一张训练图中最好只包含 1 张人脸。
        if len(face_locations) != 1:
            skipped_count += 1
            print(f"Skip {image_path.name}: detected face count is {len(face_locations)}")
            continue

        # 提取这张脸的 128 维特征向量，这是后面比对身份的核心数据。
        encodings = face_recognition.face_encodings(
            image,
            known_face_locations=face_locations,
        )
        if not encodings:
            skipped_count += 1
            print(f"Skip {image_path.name}: failed to create a valid face encoding")
            continue

        encodings_by_person[person_name].append(encodings[0])
        used_count += 1
        print(f"Encoded: {person_name} / {image_path.name}")

    if not encodings_by_person:
        raise RuntimeError("Training failed: no valid face encodings were generated.")

    # 把同一个人的多张样本压缩成一个“中心特征”，可以减少误识别并提升实时速度。
    person_names: list[str] = []
    centroid_encodings: list[list[float]] = []
    sample_counts: dict[str, int] = {}

    for person_name in sorted(encodings_by_person):
        stacked = np.vstack(encodings_by_person[person_name])
        centroid = stacked.mean(axis=0)
        person_names.append(person_name)
        centroid_encodings.append(centroid.tolist())
        sample_counts[person_name] = int(len(encodings_by_person[person_name]))

    model_data = {
        "version": 2,
        "person_names": person_names,
        "centroid_encodings": centroid_encodings,
        "sample_counts": sample_counts,
        "image_count": len(training_images),
        "used_count": used_count,
        "skipped_count": skipped_count,
    }

    with MODEL_PATH.open("wb") as file:
        pickle.dump(model_data, file)

    print(f"Training finished. Model saved to: {MODEL_PATH}")
    print(f"Valid samples: {used_count}, skipped samples: {skipped_count}")
    print(f"Known identities: {len(person_names)}")
    for person_name in person_names:
        print(f"  - {person_name}: {sample_counts[person_name]} samples")


if __name__ == "__main__":
    main()
