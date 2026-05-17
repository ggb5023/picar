from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import cv2

warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*",
    category=UserWarning,
)

import face_recognition

from common import FACE_DIR, ensure_directories


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect face images for one person.")
    parser.add_argument("--name", required=True, help="Person name or identifier.")
    parser.add_argument("--count", type=int, default=20, help="Number of images to save.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index.")
    parser.add_argument(
        "--interval",
        type=float,
        default=0.3,
        help="Minimum interval between saved images in seconds.",
    )
    return parser.parse_args()


def save_face_image(face_image, output_path: Path) -> None:
    # 统一把保存的人脸缩放到固定大小，方便后续训练时保持样本风格一致。
    resized = cv2.resize(face_image, (200, 200))

    # Windows 下 OpenCV 对中文路径经常保存失败，这里改成先编码再写文件。
    success, encoded = cv2.imencode(output_path.suffix or ".jpg", resized)
    if not success:
        raise RuntimeError(f"Failed to encode image before saving: {output_path}")
    encoded.tofile(str(output_path))


def main() -> None:
    args = parse_args()
    person_dir = FACE_DIR / args.name
    ensure_directories([FACE_DIR, person_dir])

    # 打开摄像头。默认 0 表示电脑的第一个摄像头。
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera. Check camera connection or camera index.")

    print(f"Start collecting images for {args.name}. Target count: {args.count}")
    print("Keep exactly one face in frame. Press Q to quit.")

    saved = 0
    last_saved_at = 0.0

    try:
        while saved < args.count:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from camera. Retrying...")
                continue

            # face_recognition 使用 RGB 格式，而 OpenCV 读到的是 BGR。
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_frame, model="hog")

            preview = frame.copy()
            for top, right, bottom, left in face_locations:
                cv2.rectangle(preview, (left, top), (right, bottom), (0, 255, 0), 2)

            # 只有画面中恰好出现 1 张脸时才保存，避免把多人的画面混进数据集。
            if len(face_locations) == 1 and time.time() - last_saved_at >= args.interval:
                top, right, bottom, left = face_locations[0]
                face_image = frame[top:bottom, left:right]
                if face_image.size > 0:
                    saved += 1
                    output_path = person_dir / f"{args.name}_{saved:03d}.jpg"
                    save_face_image(face_image, output_path)
                    last_saved_at = time.time()
                    print(f"[{saved}/{args.count}] Saved {output_path}")

            # 在窗口左上角显示当前采集进度，方便演示时观察。
            cv2.putText(
                preview,
                f"Name: {args.name}  Saved: {saved}/{args.count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                preview,
                "Keep one face in frame. Press Q to quit.",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Face Collection", preview)

            # 按 Q 可以手动提前结束采集。
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"Collection finished. Total saved images: {saved}")


if __name__ == "__main__":
    main()
