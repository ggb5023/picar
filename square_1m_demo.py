#!/usr/bin/python3
# coding=utf8
import sys
import time
import signal

sys.path.append('/home/pi/TurboPi/')
import HiwonderSDK.mecanum as mecanum


chassis = mecanum.MecanumChassis()
running = True
forward_angular_correction = -0.02


def stop(signum, frame):
    global running
    running = False
    print('Stopping...')
    chassis.set_velocity(0, 0, 0)


def forward(duration):
    speed = 50
    chassis.set_velocity(speed, 90, forward_angular_correction)
    time.sleep(duration)
    chassis.set_velocity(0, 0, 0)
    time.sleep(0.2)


def turn_right_90():
    turn_speed = 0.5
    turn_time = 0.75
    chassis.set_velocity(0, 90, turn_speed)
    time.sleep(turn_time)
    chassis.set_velocity(0, 0, 0)
    time.sleep(0.2)


signal.signal(signal.SIGINT, stop)


if __name__ == '__main__':
    try:
        chassis.set_velocity(0, 0, 0)
        time.sleep(0.5)

        long_side_time = 3.78
        short_side_time = 3.70
        side_times = [long_side_time, short_side_time, long_side_time, short_side_time]

        for side_time in side_times:
            if not running:
                break
            forward(side_time)
            turn_right_90()

    finally:
        chassis.set_velocity(0, 0, 0)
        print('Stopped')
