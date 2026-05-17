from __future__ import annotations

import argparse
import json
import pickle
import warnings
from collections import Counter, deque
from functools import lru_cache

import cv2
from PIL import Image, ImageDraw, ImageFont

warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*",
    category=UserWarning,
)

import face_recognition
import numpy as np

from common import MODEL_PATH, PEOPLE_JSON_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time face identification.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index.")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.42,
        help="Recognition threshold. Smaller means stricter matching.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=0.20,
        help="Resize scale for faster inference.",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=2,
        help="Run recognition once every N frames to reduce lag.",
    )
    parser.add_argument("--width", type=int, default=640, help="Capture width.")
    parser.add_argument("--height", type=int, default=480, help="Capture height.")
    return parser.parse_args()


def load_model() -> tuple[list[np.ndarray], list[str]]:
    # 读取训练阶段保存的特征向量和人员姓名。
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model file not found. Run train_model.py first.")

    with MODEL_PATH.open("rb") as file:
        model_data = pickle.load(file)

    # 兼容旧模型：如果还是旧格式，就退回到逐样本比对。
    if "centroid_encodings" in model_data and "person_names" in model_data:
        encodings = [np.array(item, dtype=np.float32) for item in model_data["centroid_encodings"]]
        names = list(model_data["person_names"])
    else:
        encodings = [np.array(item, dtype=np.float32) for item in model_data["encodings"]]
        names = list(model_data["names"])
    return encodings, names


def load_student_id_mapping() -> dict[str, str]:
    # 从 people.json 读取“姓名 -> 学号”的映射，用于识别结果展示。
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
    for _, info in data.items():
        if not isinstance(info, dict):
            continue
        name = str(info.get("name", "")).strip()
        student_id = str(info.get("student_id", "")).strip()
        if name and student_id:
            mapping[name] = student_id
    return mapping


def open_camera(camera_index: int, width: int, height: int) -> cv2.VideoCapture:
    # Windows 上优先使用 DirectShow，通常能减少启动慢和卡顿。
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


@lru_cache(maxsize=1)
def load_font(font_size: int = 24) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    # 用系统自带字体渲染中文，避免 OpenCV 对中文显示乱码。
    for font_path in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
    ):
        try:
            return ImageFont.truetype(font_path, font_size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_unicode_labels(
    frame: np.ndarray,
    labels: list[tuple[str, tuple[int, int]]],
) -> np.ndarray:
    # 一次性把所有中文标签画上去，减少图像来回转换带来的额外耗时。
    if not labels:
        return frame

    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    font = load_font()
    for text, position in labels:
        draw.text(position, text, font=font, fill=(0, 0, 0))
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def smooth_label(history: deque[str], current_label: str) -> str:
    # 用最近几帧的结果做一个简单投票，减少标签来回跳动。
    history.append(current_label)
    counts = Counter(history)
    return counts.most_common(1)[0][0]


def main() -> None:
    args = parse_args()
    known_encodings, known_names = load_model()
    student_id_mapping = load_student_id_mapping()

    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera. Check camera connection or camera index.")

    print("Real-time recognition started. Press Q to quit.")
    print(
        f"Current settings: scale={args.scale}, tolerance={args.tolerance}, frame_skip={args.frame_skip}"
    )

    frame_index = 0
    cached_results: list[tuple[int, int, int, int, str, str, str]] = []
    label_history: deque[str] = deque(maxlen=5)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from camera. Retrying...")
                continue

            frame_index += 1

            # 不是每一帧都跑识别，能明显减少 CPU 占用和画面延迟。
            if frame_index % max(1, args.frame_skip) == 0:
                small_frame = cv2.resize(frame, (0, 0), fx=args.scale, fy=args.scale)
                rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

                face_locations = face_recognition.face_locations(rgb_small_frame, model="hog")
                face_encodings = face_recognition.face_encodings(
                    rgb_small_frame,
                    known_face_locations=face_locations,
                )

                new_results: list[tuple[int, int, int, int, str, str, str]] = []
                for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                    # 计算当前人脸和所有已知人脸中心特征之间的距离。
                    distances = face_recognition.face_distance(known_encodings, face_encoding)
                    label = "Unknown"
                    student_id = ""
                    score_text = ""

                    if len(distances) > 0:
                        best_index = int(np.argmin(distances))
                        best_distance = float(distances[best_index])

                        if best_distance <= args.tolerance:
                            raw_label = known_names[best_index]
                            label = smooth_label(label_history, raw_label)
                            student_id = student_id_mapping.get(label, "")
                            confidence = max(0.0, 1.0 - best_distance)
                            score_text = f" {confidence:.2f}"
                        else:
                            label = smooth_label(label_history, "Unknown")

                    # 前面缩小过图像，所以这里把坐标换回原图尺寸。
                    top = int(top / args.scale)
                    right = int(right / args.scale)
                    bottom = int(bottom / args.scale)
                    left = int(left / args.scale)

                    new_results.append((top, right, bottom, left, label, student_id, score_text))

                cached_results = new_results

            # 跳过识别的帧直接复用上一次结果，显示会更流畅。
            unicode_labels: list[tuple[str, tuple[int, int]]] = []
            for top, right, bottom, left, label, student_id, score_text in cached_results:
                color = (0, 255, 0) if label != "Unknown" else (0, 165, 255)
                label_height = 60 if student_id else 35
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.rectangle(frame, (left, bottom - label_height), (right, bottom), color, cv2.FILLED)

                name_text = f"{label}{score_text}"
                id_text = student_id

                if name_text.isascii() and (not id_text or id_text.isascii()):
                    cv2.putText(
                        frame,
                        name_text,
                        (left + 6, bottom - (28 if student_id else 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 0, 0),
                        2,
                    )
                    if student_id:
                        cv2.putText(
                            frame,
                            id_text,
                            (left + 6, bottom - 8),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 0),
                            2,
                        )
                else:
                    unicode_labels.append((name_text, (left + 6, bottom - (56 if student_id else 30))))
                    if student_id:
                        unicode_labels.append((id_text, (left + 6, bottom - 30)))

            frame = draw_unicode_labels(frame, unicode_labels)

            cv2.putText(
                frame,
                f"Scale:{args.scale}  Tol:{args.tolerance}  Skip:{args.frame_skip}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Face Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
