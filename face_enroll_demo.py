#!/usr/bin/python3
# coding=utf8
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from Functions.ImgAddText import cv2ImgAddText
from face_auth_lib import FaceVisionBackend


def parse_args():
    parser = argparse.ArgumentParser(description='Auto enroll face photos from camera')
    parser.add_argument('--config', default='face_auth_config.yaml', help='Path to face auth YAML config')
    parser.add_argument('--name', required=True, help='Student name')
    parser.add_argument('--student-id', required=True, help='Student ID')
    parser.add_argument('--camera-index', type=int, default=None, help='Override camera index from config')
    parser.add_argument('--count', type=int, default=20, help='How many samples to save')
    parser.add_argument('--interval', type=float, default=0.25, help='Minimum seconds between captures')
    parser.add_argument('--min-face-size', type=int, default=60, help='Minimum face width/height in pixels')
    return parser.parse_args()


def build_sample_dir(config, config_path, name, student_id):
    config_path = Path(config_path).resolve()
    # 先在新配置的 known_people 中查找
    for person in config.get('known_people', []):
        if person.get('name') == name and str(person.get('student_id')) == str(student_id):
            sample_dir = Path(person['sample_dir'])
            if not sample_dir.is_absolute():
                sample_dir = (config_path.parent / sample_dir).resolve()
            return sample_dir
    # 兼容旧配置：在 authorized_people 中查找
    for person in config.get('authorized_people', []):
        if person.get('name') == name and str(person.get('student_id')) == str(student_id):
            sample_dir = Path(person.get('sample_dir', f'face_db/{name}_{student_id}'))
            if not sample_dir.is_absolute():
                sample_dir = (config_path.parent / sample_dir).resolve()
            return sample_dir
    return (config_path.parent / 'face_db' / f'{name}_{student_id}').resolve()


def expand_bbox(frame_shape, bbox, margin_ratio=0.25):
    x, y, w, h = bbox
    margin_x = int(w * margin_ratio)
    margin_y = int(h * margin_ratio)
    x1 = max(0, x - margin_x)
    y1 = max(0, y - margin_y)
    x2 = min(frame_shape[1], x + w + margin_x)
    y2 = min(frame_shape[0], y + h + margin_y)
    return x1, y1, x2, y2


def face_is_clear(face_crop):
    if face_crop is None or face_crop.size == 0:
        return False
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    return blur_score >= 30.0


def main():
    args = parse_args()
    backend = FaceVisionBackend(args.config)
    runtime = backend.config.get('runtime', {})
    camera_index = args.camera_index if args.camera_index is not None else int(runtime.get('camera_index', 0))
    frame_width = int(runtime.get('frame_width', 640))
    frame_height = int(runtime.get('frame_height', 480))

    sample_dir = build_sample_dir(backend.config, backend.config_path, args.name, args.student_id)
    sample_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera {}".format(camera_index))

    last_capture_time = 0.0
    saved_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.01)
            continue

        faces = backend.detect_faces(frame)
        display = frame.copy()
        tip = "Keep one face in frame"
        status_color = (0, 255, 255)

        if len(faces) == 1:
            face = max(faces, key=lambda item: float(item[2] * item[3]))
            x, y, w, h = [int(v) for v in face[:4]]
            bbox = (max(0, x), max(0, y), max(0, w), max(0, h))
            x1, y1, x2, y2 = expand_bbox(frame.shape, bbox)
            face_crop = frame[y1:y2, x1:x2]

            ready = min(w, h) >= args.min_face_size and face_is_clear(face_crop)
            enough_gap = (time.time() - last_capture_time) >= args.interval

            color = (0, 255, 0) if ready else (0, 165, 255)
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

            if ready:
                tip = "Face detected, auto capturing"
                status_color = (0, 255, 0)
                if enough_gap and saved_count < args.count:
                    output_path = sample_dir / f'{args.student_id}_{saved_count + 1:02d}.jpg'
                    # 兼容中文路径保存
                    success, encoded = cv2.imencode('.jpg', face_crop)
                    if success:
                        encoded.tofile(str(output_path))
                    saved_count += 1
                    last_capture_time = time.time()
            else:
                tip = "Move closer and keep face clear"
                status_color = (0, 165, 255)
        elif len(faces) > 1:
            tip = "Only one face is allowed during enrollment"
            status_color = (0, 0, 255)

        display = cv2ImgAddText(display, f'Name: {args.name}', 10, 10, (0, 255, 0), 20)
        display = cv2ImgAddText(display, f'ID: {args.student_id}', 10, 35, (0, 255, 0), 20)
        display = cv2ImgAddText(display, f'Saved: {saved_count}/{args.count}', 10, 60, (0, 255, 0), 20)
        display = cv2ImgAddText(display, tip, 10, 90, status_color, 20)
        cv2.imshow('face_enroll_demo', display)

        if saved_count >= args.count:
            time.sleep(0.8)
            break

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Saved {} samples to {}".format(saved_count, sample_dir))

    # 自动更新配置文件：如果该用户不在 known_people 中则添加
    config = backend.config
    config_path = backend.config_path
    people = config.get('known_people', [])
    exists = any(
        str(p.get('student_id')) == str(args.student_id) and p.get('name') == args.name
        for p in people
    )
    if not exists:
        try:
            rel_path = sample_dir.relative_to(config_path.parent)
        except ValueError:
            rel_path = sample_dir
        people.append({
            'name': args.name,
            'student_id': str(args.student_id),
            'sample_dir': str(rel_path).replace('\\', '/'),
        })
        config['known_people'] = people
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, allow_unicode=True, sort_keys=False)
        print("Updated config: added {} ({}) to known_people".format(args.name, args.student_id))


if __name__ == '__main__':
    main()
