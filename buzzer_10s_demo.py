#!/usr/bin/python3
# coding=utf8
import sys
import time

sys.path.append('/home/pi/TurboPi/')
import HiwonderSDK.Board as Board


if __name__ == '__main__':
    try:
        Board.setBuzzer(0)

        # Beep once per second for 10 seconds: 0.3s on, 0.7s off.
        for _ in range(10):
            Board.setBuzzer(1)
            time.sleep(0.3)
            Board.setBuzzer(0)
            time.sleep(0.7)

    finally:
        Board.setBuzzer(0)
