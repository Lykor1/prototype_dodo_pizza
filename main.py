import sys
from argparse import ArgumentParser
from typing import Tuple, List

import cv2
from ultralytics import YOLO


def parse_arguments() -> None:
    parser = ArgumentParser()
    parser.add_argument('--video', type=str, required=True, help='Путь до видео (.mp4)')

    return parser.parse_args()


def select_table_roi(frame: cv2.typing.MatLike) -> Tuple[cv2.typing.Rect, int, int, int, int]:
    """
    Выделение области столика на первом кадре видео
    """
    print('[INFO] Выберите область столика и нажмите ENTER или SPACE')
    cv2.namedWindow('Table selection', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Table selection', 1024, 768)
    roi = cv2.selectROI('Table selection', frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow('Table selection')
    x, y, w, h = roi
    if w == 0 or h == 0:
        print('[WARNING] Область столика не выбрана.')
        sys.exit(1)

    return roi, x, y, w, h


def detect_people(frame: cv2.typing.MatLike, model: YOLO) -> List[Tuple[int, int, int, int]]:
    """
    Получение списка bbox людей
    """
    results, *_ = model(frame, verbose=False)
    people_boxes = []

    for box in results.boxes:
        cls_id = int(box.cls[0])
        if cls_id == 0:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            people_boxes.append((x1, y1, x2, y2))

    return people_boxes


def is_intersection_with_table(box: Tuple[int, int, int, int], roi: cv2.typing.Rect) -> bool:
    bx1, by1, bx2, by2 = box
    rx, ry, rw, rh = roi

    return not (bx2 < rx or bx1 > rx + rw or by2 < ry or by1 > ry + rh)


def main(video_path: str) -> None:
    """
    Основной скрипт для запуска
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f'[ERROR] Не удалось открыть видео {video_path}.')
        sys.exit(1)

    ret, frame = cap.read()
    if not ret:
        print('[ERROR] Не удалось прочитать первый кадр.')
        sys.exit(1)

    roi, x, y, w, h = select_table_roi(frame)
    print(f'[INFO] Выбранный столик: {roi}')

    print('[INFO] Загрузка модели YOLO...')
    model = YOLO('yolov8n.pt')
    print('[INFO] Модель загружена.')

    cv2.namedWindow('Processing', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Processing', 1280, 720)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        people_boxes = detect_people(frame, model)
        people_in_roi = [box for box in people_boxes if is_intersection_with_table(box, roi)]
        if len(people_in_roi) == 0:
            color = (0, 255, 0)
        else:
            color = (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        for (x1, y1, x2, y2) in people_boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.imshow('Processing', frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    # args = parse_arguments()
    # main(args.video)
    main('видео 1.mp4')
