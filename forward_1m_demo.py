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


signal.signal(signal.SIGINT, stop)


if __name__ == '__main__':
    try:
        speed = 50
        forward_time = 4.55

        if running:
            chassis.set_velocity(speed, 90, 0)
            time.sleep(forward_time)

    finally:
        chassis.set_velocity(0, 0, 0)
        print('Stopped')
