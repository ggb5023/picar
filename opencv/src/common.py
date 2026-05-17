from __future__ import annotations

from pathlib import Path
from typing import Iterable


# 统一维护项目中的常用路径，其他脚本直接导入即可。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FACE_DIR = DATA_DIR / "faces"
LEGACY_DATASET_DIR = DATA_DIR / "dataset"
PEOPLE_JSON_PATH = DATA_DIR / "people.json"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "face_recognition_model.pkl"


def ensure_directories(paths: Iterable[Path]) -> None:
    # 批量创建目录；如果目录已经存在，不会报错。
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
