#!/usr/bin/python3
# coding=utf8
import sys
import time
import signal

sys.path.append('/home/pi/TurboPi/')
import HiwonderSDK.mecanum as mecanum


chassis = mecanum.MecanumChassis()
running = True


def stop(signum, frame):
    global running
    running = False
    print('Stopping...')
    chassis.set_velocity(0, 0, 0)


def move(speed, direction, duration):
    if not running:
        return
    chassis.set_velocity(speed, direction, 0)
    time.sleep(duration)
    chassis.set_velocity(0, 0, 0)
    time.sleep(0.2)


signal.signal(signal.SIGINT, stop)


if __name__ == '__main__':
    try:
        speed = 50
        time_40cm = 2.0
        time_20cm = 1.0

        # Clockwise rectangle: forward, right, backward, left.
        move(speed, 90, time_40cm)
        move(speed, 0, time_20cm)
        move(speed, 270, time_40cm)
        move(speed, 180, time_20cm)

    finally:
        chassis.set_velocity(0, 0, 0)
        print('Stopped')
