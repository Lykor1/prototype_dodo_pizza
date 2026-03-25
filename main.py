import sys
from argparse import ArgumentParser

import cv2


def parse_arguments():
    parser = ArgumentParser()
    parser.add_argument('--video', type=str, required=True, help='Путь до видео (.mp4)')

    return parser.parse_args()


def main(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f'[ERROR] Не удалось открыть видео {video_path}.')
        sys.exit(1)

    ret, frame = cap.read()

    if not ret:
        print('[ERROR] Не удалось прочитать первый кадр.')
        sys.exit(1)

    roi = cv2.selectROI('Table selection', frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow('Table selection')
    print(f'[INFO] Выбранный столик: {roi}')

    x, y, w, h = roi
    debug_frame = frame.copy()
    cv2.rectangle(debug_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow('Выбранные столик', debug_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    # args = parse_arguments()
    # main(args.video)
    main('видео 1.mp4')
