#!/usr/bin/python3
# coding=utf8
import sys
import time

sys.path.append('/home/pi/TurboPi/')
import HiwonderSDK.Board as Board


def angle_to_pulse(angle):
    return int(500 + angle / 180.0 * 2000)


def set_servo_angle(servo_id, angle, use_time=500):
    Board.setPWMServoPulse(servo_id, angle_to_pulse(angle), use_time)


def nod():
    # Servo 1 usually controls camera pitch.
    for _ in range(3):
        set_servo_angle(1, 30, 500)
        time.sleep(0.6)
        set_servo_angle(1, 120, 500)
        time.sleep(0.6)


def shake():
    # Servo 2 usually controls camera yaw.
    for _ in range(3):
        set_servo_angle(2, 30, 500)
        time.sleep(0.6)
        set_servo_angle(2, 120, 500)
        time.sleep(0.6)


if __name__ == '__main__':
    try:
        nod()
        time.sleep(1)
        shake()

    finally:
        set_servo_angle(1, 90, 500)
        set_servo_angle(2, 90, 500)
