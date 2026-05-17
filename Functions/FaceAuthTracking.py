#!/usr/bin/python3
# coding=utf8
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import signal
import threading
import time
import datetime

import cv2

import Camera
import HiwonderSDK.Board as Board
import HiwonderSDK.PID as PID
import HiwonderSDK.mecanum as mecanum
import yaml_handle
from Functions.FaceVisionBackend import FaceVisionBackend


if sys.version_info.major == 2:
    print('Please run this program with python3!')
    sys.exit(0)


car = mecanum.MecanumChassis()
backend = None

servo1 = 1500
servo2 = 1500
servo_x = servo2
servo_y = servo1

size = (640, 480)
__isRunning = False
center_x, center_y, area = -1, -1, 0
track_lock = threading.Lock()

# 自动采集未知人脸配置
AUTO_CAPTURE_ENABLED = False
AUTO_CAPTURE_MAX = 20
AUTO_CAPTURE_INTERVAL = 0.3
auto_capture_dir = None
auto_capture_count = 0
last_capture_time = 0

# 识别降频缓存
RECOGNITION_INTERVAL = 3
_recognition_counter = 0
_cached_results = []

# 车体PID增益（适度调低温和）
car_x_pid = PID.PID(P=0.030, I=0.00022, D=0.0014)
car_y_pid = PID.PID(P=0.00036, I=0.00014, D=0.00014)
# 云台（摄像头）PID增益：适当提高，跟随更跟手
servo_x_pid = PID.PID(P=0.035, I=0.00015, D=0.0012)
servo_y_pid = PID.PID(P=0.035, I=0.00015, D=0.0012)

# 小车平动速度上限
CAR_MAX_DX = 70
CAR_MAX_DY = 70

# 底盘横向漂移控制：用云台舵机偏离中点的程度驱动
CAR_X_DEADZONE = 80  # 舵机角度偏离中点 < 80 时不启动横向漂移
CAR_X_P_DIRECT = 0.06  # 横向漂移比例增益（基于舵机偏差）

servo_data = None


def load_config():
    global servo_data
    servo_data = yaml_handle.get_yaml_data(yaml_handle.servo_file_path)


def initMove():
    Board.setPWMServoPulse(1, servo1, 1000)
    Board.setPWMServoPulse(2, servo2, 1000)


def car_stop():
    car.set_velocity(0, 90, 0)


def reset():
    global servo1, servo2, servo_x, servo_y
    global center_x, center_y, area
    global _recognition_counter, _cached_results

    _recognition_counter = 0
    _cached_results = []

    servo1 = servo_data['servo1'] + 500
    servo2 = servo_data['servo2']
    servo_x = servo2
    servo_y = servo1
    with track_lock:
        center_x, center_y, area = -1, -1, 0

    car_x_pid.clear()
    car_y_pid.clear()
    servo_x_pid.clear()
    servo_y_pid.clear()


def init():
    global backend, size
    print("FaceAuthTracking Init")
    load_config()
    reset()
    initMove()
    try:
        backend = FaceVisionBackend(PROJECT_ROOT / 'face_auth_config.yaml')
        size = (backend.frame_width, backend.frame_height)
    except Exception as e:
        print("FaceVisionBackend init failed:", e)
        backend = None


def start():
    global __isRunning
    reset()
    __isRunning = True
    print("FaceAuthTracking Start")


def stop():
    global __isRunning
    reset()
    initMove()
    car_stop()
    __isRunning = False
    print("FaceAuthTracking Stop")


def exit():
    global __isRunning
    reset()
    initMove()
    car_stop()
    __isRunning = False
    print("FaceAuthTracking Exit")


car_en = False


def move():
    global __isRunning, car_en
    global servo_x, servo_y

    while True:
        img_w, img_h = size
        if __isRunning:
            with track_lock:
                cx, cy, ar = center_x, center_y, area
            if cx != -1 and cy != -1:
                # === 云台水平控制 ===
                servo_x_pid.SetPoint = img_w / 2.0
                servo_x_pid.update(cx)
                servo_x += int(servo_x_pid.output)
                servo_x = 800 if servo_x < 800 else servo_x
                servo_x = 2200 if servo_x > 2200 else servo_x

                # === 云台垂直控制 ===
                if abs(cy - img_h / 2.0) < 10:
                    cy = img_h / 2.0
                servo_y_pid.SetPoint = img_h / 2.0
                servo_y_pid.update(cy)
                servo_y += int(servo_y_pid.output)
                servo_y = 1000 if servo_y < 1000 else servo_y
                servo_y = 1900 if servo_y > 1900 else servo_y

                Board.setPWMServoPulse(1, servo_y, 20)
                Board.setPWMServoPulse(2, servo_x, 20)

                # === 底盘前后控制（基于目标面积） ===
                if abs(ar - 30000) < 2000 or servo_y < 1100:
                    car_y_pid.SetPoint = ar
                else:
                    car_y_pid.SetPoint = 30000
                car_y_pid.update(ar)
                dy = car_y_pid.output
                dy = 0 if abs(dy) < 15 else dy  # 降低纵向死区
                dy = max(-CAR_MAX_DY, min(CAR_MAX_DY, dy))

                # === 底盘横向漂移（基于云台舵机偏离中点的程度） ===
                # 逻辑：云台转到极限都拉不回中心时，底盘才跟着漂移
                # servo2 是舵机中点（1500），servo_x 是当前角度
                servo_x_offset = servo_x - servo2  # 正数表示舵机向右转
                if abs(servo_x_offset) > CAR_X_DEADZONE:
                    dx = servo_x_offset * CAR_X_P_DIRECT
                    dx = max(-CAR_MAX_DX, min(CAR_MAX_DX, dx))
                else:
                    dx = 0

                car.translation(dx, dy)
                car_en = True
                time.sleep(0.03)  # PID更新频率约33Hz
            else:
                if car_en:
                    car_stop()
                    car_en = False
                time.sleep(0.01)
        else:
            if car_en:
                car_stop()
                car_en = False
            time.sleep(0.01)


th = threading.Thread(target=move)
th.setDaemon(True)
th.start()


def run(img):
    global center_x, center_y, area
    global auto_capture_dir, auto_capture_count, last_capture_time
    global _recognition_counter, _cached_results

    if not __isRunning:
        return img

    if backend is None:
        with track_lock:
            center_x, center_y, area = -1, -1, 0
        return img

    # 识别降频：每 RECOGNITION_INTERVAL 帧做一次完整识别
    if _recognition_counter % RECOGNITION_INTERVAL == 0:
        _cached_results = backend.detect_and_identify(img)
    _recognition_counter += 1
    results = _cached_results

    # 自动采集未知人脸
    if AUTO_CAPTURE_ENABLED:
        for result in results:
            if result.name == "Unknown":
                now = time.time()
                if now - last_capture_time >= AUTO_CAPTURE_INTERVAL:
                    if auto_capture_dir is None:
                        ts = datetime.datetime.now().strftime("%m%d_%H%M%S")
                        auto_capture_dir = PROJECT_ROOT / 'face_db' / 'AutoPerson_{}'.format(ts)
                        auto_capture_dir.mkdir(parents=True, exist_ok=True)
                        auto_capture_count = 0
                        print("Auto capture started: {}".format(auto_capture_dir))

                    if auto_capture_count < AUTO_CAPTURE_MAX:
                        x, y, w, h = result.bbox
                        margin = int(min(w, h) * 0.2)
                        x1 = max(0, x - margin)
                        y1 = max(0, y - margin)
                        x2 = min(img.shape[1], x + w + margin)
                        y2 = min(img.shape[0], y + h + margin)
                        face_crop = img[y1:y2, x1:x2]
                        if face_crop.size > 0:
                            save_path = auto_capture_dir / '{:03d}.jpg'.format(auto_capture_count)
                            cv2.imwrite(str(save_path), face_crop)
                            auto_capture_count += 1
                            last_capture_time = now
                            print("Auto captured [{}/{}]: {}".format(
                                auto_capture_count, AUTO_CAPTURE_MAX, save_path))

                            if auto_capture_count >= AUTO_CAPTURE_MAX:
                                print("Auto capture finished. Reloading known faces...")
                                backend.reload_known_faces()
                                auto_capture_dir = None
                break  # 只采集第一个未知人脸

    img = backend.draw_results(img, results)

    target = backend.select_tracking_target(results)
    with track_lock:
        if target is None:
            center_x, center_y, area = -1, -1, 0
        else:
            center_x, center_y = target.center
            area = target.area
    return img


def manual_stop(signum, frame):
    global __isRunning
    print('Closing...')
    __isRunning = False
    car_stop()
    initMove()


if __name__ == '__main__':
    init()
    start()
    camera = Camera.Camera()
    camera.camera_open(correction=True)
    signal.signal(signal.SIGINT, manual_stop)

    while __isRunning:
        img = camera.frame
        if img is not None:
            frame = img.copy()
            Frame = run(frame)  # run() 内部已做垂直翻转
            frame_resize = cv2.resize(Frame, (320, 240))
            cv2.imshow('frame', frame_resize)
            key = cv2.waitKey(1)
            if key == 27:
                break
        else:
            time.sleep(0.01)

    camera.camera_close()
    cv2.destroyAllWindows()
