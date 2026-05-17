#!/usr/bin/python3
# coding=utf8
import sys
import time
import signal

sys.path.append('/home/pi/TurboPi/')
import HiwonderSDK.Board as Board


running = True


def angle_to_pulse(angle):
    return int(500 + angle / 180.0 * 2000)


def stop(signum, frame):
    global running
    running = False
    print('Stopping...')
    Board.setPWMServoPulse(2, angle_to_pulse(90), 500)


signal.signal(signal.SIGINT, stop)


if __name__ == '__main__':
    try:
        while running:
            Board.setPWMServoPulse(2, angle_to_pulse(30), 500)
            time.sleep(1)

            Board.setPWMServoPulse(2, angle_to_pulse(120), 2000)
            time.sleep(2.5)

    finally:
        Board.setPWMServoPulse(2, angle_to_pulse(90), 500)
        print('Stopped')
