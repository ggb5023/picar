#!/usr/bin/python3
# coding=utf8
from dataclasses import dataclass, replace as dataclass_replace
from pathlib import Path
from typing import List, Optional
from collections import deque, Counter

import cv2
import numpy as np
import yaml

from Functions.ImgAddText import cv2ImgAddText

# 检测当前 OpenCV 是否支持高级人脸 API
_HAS_FACE_YN = hasattr(cv2, 'FaceDetectorYN')
_HAS_FACE_SF = hasattr(cv2, 'FaceRecognizerSF')


def _imread_unicode(filepath):
    """兼容中文路径的图片读取"""
    data = np.fromfile(str(filepath), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


@dataclass
class FaceMatchResult:
    name: str
    student_id: str
    authorized: bool
    bbox: tuple
    center: tuple
    area: int
    score: float
    confidence: float
    face: np.ndarray


class FaceVisionBackend:
    def __init__(self, config_path=None):
        self.repo_root = Path(__file__).resolve().parents[1]
        self.config_path = self._resolve_config_path(config_path)
        self.config = self._load_config(self.config_path)

        runtime = self.config.get('runtime', {})
        self.score_threshold = float(runtime.get('score_threshold', 0.9))
        self.nms_threshold = float(runtime.get('nms_threshold', 0.3))
        self.top_k = int(runtime.get('top_k', 10))
        self.cosine_threshold = float(runtime.get('cosine_threshold', 0.363))
        self.frame_width = int(runtime.get('frame_width', 640))
        self.frame_height = int(runtime.get('frame_height', 480))

        models = self.config.get('models', {})
        self.face_detection_model = self._find_onnx(models.get('face_detection'))
        self.face_recognition_model = self._find_onnx(models.get('face_recognition'))

        self.use_yunet = _HAS_FACE_YN
        self.use_sface = _HAS_FACE_SF

        # ---- 检测器初始化 ----
        if self.use_yunet:
            det_buf = open(str(self.face_detection_model), 'rb').read()
            self.detector = cv2.FaceDetectorYN.create(
                "onnx", det_buf, b"",
                (320, 320),
                self.score_threshold,
                self.nms_threshold,
                self.top_k,
            )
        else:
            # 树莓派：使用 MediaPipe 进行人脸检测
            import mediapipe as mp
            self._mp_face = mp.solutions.face_detection
            self._mp_detector = self._mp_face.FaceDetection(min_detection_confidence=0.5)
            self.detector = None

        # ---- 识别器初始化 ----
        if self.use_sface:
            rec_buf = open(str(self.face_recognition_model), 'rb').read()
            self.recognizer = cv2.FaceRecognizerSF.create(
                "onnx", rec_buf, b"",
            )
        else:
            # 树莓派：使用 cv2.dnn 手动加载 SFace 模型
            self._rec_net = cv2.dnn.readNetFromONNX(str(self.face_recognition_model))
            self.recognizer = None

        self.known_faces = self._load_known_faces()
        # 权限白名单：只有名单中的人员才拥有车辆移动/追踪权限
        self.authorized_names = self._load_authorized_names()
        # 时序投票窗口：记录最近 N 帧主脸身份，防止单帧误识别
        self._vote_window = deque(maxlen=5)
        self._vote_min_count = 3

    def _load_authorized_names(self):
        people = self.config.get('authorized_people', [])
        return {str(p.get('name', '')).strip() for p in people if p.get('name')}

    def _resolve_config_path(self, config_path):
        if config_path is None:
            return self.repo_root / 'face_auth_config.yaml'
        config_path = Path(config_path)
        if not config_path.is_absolute():
            config_path = self.repo_root / config_path
        return config_path

    def _load_config(self, config_path):
        if not config_path.exists():
            raise FileNotFoundError("Face auth config not found: {}".format(config_path))
        with open(config_path, 'r', encoding='utf-8') as file:
            return yaml.safe_load(file) or {}

    def _resolve_path(self, path_value):
        path_obj = Path(path_value)
        if path_obj.is_absolute():
            return path_obj
        return (self.config_path.parent / path_obj).resolve()

    def _find_onnx(self, path_value):
        if not path_value:
            raise ValueError("Model path is missing in face_auth_config.yaml")
        model_path = self._resolve_path(path_value)
        if model_path.is_file():
            return model_path
        if model_path.is_dir():
            candidates = sorted(model_path.glob('*.onnx'))
            if candidates:
                return candidates[0]
        raise FileNotFoundError("Cannot find ONNX model under {}".format(model_path))

    def _detect_largest_face(self, image):
        if image is None or image.size == 0:
            return None
        if self.use_yunet:
            self.detector.setInputSize((image.shape[1], image.shape[0]))
            _, faces = self.detector.detect(image)
            if faces is None or len(faces) == 0:
                return None
            return max(faces, key=lambda face: float(face[2] * face[3]))
        else:
            # MediaPipe 检测
            img_h, img_w = image.shape[:2]
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self._mp_detector.process(rgb)
            if not results.detections:
                return None
            # 找最大脸
            best = None
            best_area = 0
            for det in results.detections:
                bb = det.location_data.relative_bounding_box
                x = int(bb.xmin * img_w)
                y = int(bb.ymin * img_h)
                w = int(bb.width * img_w)
                h = int(bb.height * img_h)
                if w * h > best_area:
                    best_area = w * h
                    best = np.array([x, y, w, h, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, det.score[0]], dtype=np.float32)
            return best

    def _extract_feature(self, image, face):
        x, y, w, h = [int(v) for v in face[:4]]
        x, y = max(0, x), max(0, y)
        if self.use_sface:
            aligned_face = self.recognizer.alignCrop(image, face)
            return self.recognizer.feature(aligned_face)
        else:
            # 手动裁剪 + cv2.dnn 推理（SFace 标准预处理：BGR、(x-127.5)/128、1x3x112x112）
            # 适当扩充边缘，补偿未对齐带来的特征偏差
            margin = int(min(w, h) * 0.15)
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(image.shape[1], x + w + margin)
            y2 = min(image.shape[0], y + h + margin)
            face_crop = image[y1:y2, x1:x2]
            if face_crop.size == 0:
                return np.zeros((1, 128), dtype=np.float32)
            # 关键修正：SFace 使用 BGR 输入，swapRB=False；mean=127.5，scale=1/128
            blob = cv2.dnn.blobFromImage(
                face_crop,
                scalefactor=1.0 / 128.0,
                size=(112, 112),
                mean=(127.5, 127.5, 127.5),
                swapRB=False,
                crop=False,
            )
            self._rec_net.setInput(blob)
            feature = self._rec_net.forward()
            # L2 归一化
            norm = np.linalg.norm(feature)
            if norm > 0:
                feature = feature / norm
            return feature

    def detect_faces(self, frame):
        if self.use_yunet:
            self.detector.setInputSize((frame.shape[1], frame.shape[0]))
            _, faces = self.detector.detect(frame)
            if faces is None:
                return []
            return [np.asarray(face, dtype=np.float32) for face in faces]
        else:
            # MediaPipe 检测
            img_h, img_w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self._mp_detector.process(rgb)
            if not results.detections:
                return []
            faces = []
            for det in results.detections:
                bb = det.location_data.relative_bounding_box
                x = int(bb.xmin * img_w)
                y = int(bb.ymin * img_h)
                w = int(bb.width * img_w)
                h = int(bb.height * img_h)
                face_arr = np.array([x, y, w, h, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, det.score[0]], dtype=np.float32)
                faces.append(face_arr)
            return faces

    def _load_known_faces(self):
        known_faces = []

        # 方式1：从配置 known_people 加载（支持权限与样本分离）
        people = self.config.get('known_people', [])
        if people:
            for person in people:
                sample_dir = self._resolve_path(person['sample_dir'])
                if not sample_dir.exists():
                    continue
                features = []
                for image_path in sorted(sample_dir.iterdir()):
                    if image_path.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.bmp'):
                        continue
                    image = _imread_unicode(image_path)
                    if image is None:
                        continue
                    face = self._detect_largest_face(image)
                    if face is None:
                        continue
                    features.append(self._extract_feature(image, face))
                if not features:
                    continue
                known_faces.append({
                    'name': person['name'],
                    'student_id': str(person.get('student_id', '')),
                    'features': features,
                })
            return known_faces

        # 方式2：自动扫描 face_db/ 目录
        # 目录名格式建议：姓名_学号，如 GuoMaoCong_202300501227
        face_db = self.repo_root / 'face_db'
        if not face_db.exists():
            return known_faces

        for person_dir in sorted(face_db.iterdir()):
            if not person_dir.is_dir():
                continue
            if person_dir.name.startswith('.'):
                continue

            dir_name = person_dir.name
            parts = dir_name.rsplit('_', 1)
            if len(parts) == 2 and parts[1].isdigit():
                name, student_id = parts
            else:
                name = dir_name
                student_id = ""

            features = []
            for image_path in sorted(person_dir.iterdir()):
                if image_path.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.bmp'):
                    continue
                image = _imread_unicode(image_path)
                if image is None:
                    continue
                face = self._detect_largest_face(image)
                if face is None:
                    continue
                features.append(self._extract_feature(image, face))

            if features:
                known_faces.append({
                    'name': name,
                    'student_id': student_id,
                    'features': features,
                })
                print("Loaded known face: {} ({} samples)".format(name, len(features)))

        return known_faces

    def reload_known_faces(self):
        """运行时重新加载已知人脸库（采集新样本后调用）"""
        self.known_faces = self._load_known_faces()
        self.authorized_names = self._load_authorized_names()
        print("Known faces reloaded. Total: {}, Authorized: {}".format(
            len(self.known_faces), self.authorized_names))

    def _match_identity(self, feature):
        best_match = None
        best_score = -1.0

        for person in self.known_faces:
            scores = []
            for known_feature in person['features']:
                if self.use_sface:
                    score = float(
                        self.recognizer.match(
                            feature,
                            known_feature,
                            cv2.FaceRecognizerSF_FR_COSINE,
                        )
                    )
                else:
                    # 手动计算余弦相似度
                    f1 = feature.flatten()
                    f2 = known_feature.flatten()
                    score = float(np.dot(f1, f2) / (np.linalg.norm(f1) * np.linalg.norm(f2) + 1e-8))
                scores.append(score)
            if not scores:
                continue
            # 取 top-3 平均值，避免被单张噪声样本带偏
            scores.sort(reverse=True)
            top_k = scores[:3]
            person_score = sum(top_k) / len(top_k)
            if person_score > best_score:
                best_score = person_score
                best_match = person

        if best_match is None or best_score < self.cosine_threshold:
            return 'Unknown', '', False, best_score

        # 权限检查：只有在 authorized_people 白名单中的人员才有移动权限
        name = best_match['name']
        authorized = name in self.authorized_names
        return name, best_match['student_id'], authorized, best_score

    def detect_and_identify(self, frame) -> List[FaceMatchResult]:
        faces = self.detect_faces(frame)
        if len(faces) == 0:
            return []

        results = []
        for face in faces:
            try:
                feature = self._extract_feature(frame, face)
            except cv2.error:
                continue

            name, student_id, authorized, score = self._match_identity(feature)

            x, y, w, h = [int(v) for v in face[:4]]
            x = max(0, x)
            y = max(0, y)
            w = max(0, w)
            h = max(0, h)
            bbox = (x, y, w, h)
            center = (x + w // 2, y + h // 2)

            results.append(
                FaceMatchResult(
                    name=name,
                    student_id=student_id,
                    authorized=authorized,
                    bbox=bbox,
                    center=center,
                    area=int(w * h),
                    score=score,
                    confidence=float(face[-1]),
                    face=np.asarray(face, dtype=np.float32),
                )
            )
        # 时序投票稳定化：防止主脸被单帧误识别为其他人
        results = self._stabilize_results(results)
        return results

    def _stabilize_results(self, results: List[FaceMatchResult]) -> List[FaceMatchResult]:
        """仅对面积最大的主脸做身份多数票。
        如果当前帧主脸身份与近 5 帧多数不一致（且多数明显胜出），
        则保守地将其降级为 Unknown，避免误据其他人名字与授权。"""
        if not results:
            return results
        main = max(results, key=lambda r: r.area)
        self._vote_window.append(main.name)
        if len(self._vote_window) >= self._vote_min_count:
            top_name, top_count = Counter(self._vote_window).most_common(1)[0]
            if (main.name != 'Unknown'
                    and main.name != top_name
                    and top_count >= self._vote_min_count):
                idx = results.index(main)
                results[idx] = dataclass_replace(
                    main, name='Unknown', student_id='', authorized=False)
        return results

    @staticmethod
    def select_tracking_target(results: List[FaceMatchResult]) -> Optional[FaceMatchResult]:
        authorized_results = [result for result in results if result.authorized]
        if not authorized_results:
            return None
        return max(authorized_results, key=lambda item: item.area)

    def draw_results(self, frame, results: List[FaceMatchResult]):
        for result in results:
            x, y, w, h = result.bbox
            # 已授权：绿色；识别到但未授权：橙色；未知：红色
            if result.authorized:
                color = (0, 255, 0)
            elif result.name != "Unknown":
                color = (0, 165, 255)
            else:
                color = (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            if result.name != "Unknown":
                label = "{} {}".format(result.name, result.student_id)
                status = "Authorized {:.3f}".format(result.score) if result.authorized else "No permission"
            else:
                label = "Unknown"
                status = "No permission"

            text_y = max(5, y - 45)
            frame = cv2ImgAddText(frame, label, x, text_y, color, 20)
            frame = cv2ImgAddText(frame, status, x, text_y + 22, color, 18)
        return frame
