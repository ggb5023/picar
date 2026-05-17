#!/usr/bin/python3
# coding=utf8
import argparse
import time

import cv2

from Functions.ImgAddText import cv2ImgAddText
from face_auth_lib import FaceVisionBackend


def parse_args():
    parser = argparse.ArgumentParser(description='Windows face auth demo based on YuNet + SFace')
    parser.add_argument('--config', default='face_auth_config.yaml', help='Path to face auth YAML config')
    parser.add_argument('--camera-index', type=int, default=None, help='Override camera index from config')
    return parser.parse_args()


def main():
    args = parse_args()
    backend = FaceVisionBackend(args.config)
    runtime = backend.config.get('runtime', {})
    camera_index = args.camera_index if args.camera_index is not None else int(runtime.get('camera_index', 0))
    frame_width = int(runtime.get('frame_width', 640))
    frame_height = int(runtime.get('frame_height', 480))
    recognition_interval = max(1, int(runtime.get('recognition_interval', 1)))

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened() and camera_index == 0:
        # 树莓派上默认索引可能冲突，尝试 V4L2 后端
        cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    if not cap.isOpened():
        # 尝试其他常见索引
        for idx in (-1, 1, 2):
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                break
            cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
            if cap.isOpened():
                break
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)

    if not cap.isOpened():
        raise RuntimeError("Cannot open camera {}".format(camera_index))

    cached_results = []
    frame_count = 0
    last_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.01)
            continue

        frame_count += 1
        if frame_count % recognition_interval == 0:
            cached_results = backend.detect_and_identify(frame)

        display = backend.draw_results(frame.copy(), cached_results)

        now = time.time()
        fps = 1.0 / max(now - last_time, 1e-6)
        last_time = now
        cv2.putText(
            display,
            "FPS: {:.2f}".format(fps),
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        target = backend.select_tracking_target(cached_results)
        if target is not None:
            display = cv2ImgAddText(
                display,
                "Tracking: {} {}".format(target.name, target.student_id),
                10,
                35,
                (0, 255, 0),
                26,
            )

        cv2.imshow('face_auth_demo', display)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
