import sys
import time
from argparse import ArgumentParser
from typing import Tuple, List

import cv2
import pandas as pd
from ultralytics import YOLO

"""
Константы
"""

EMPTY = 'empty'
OCCUPIED = 'occupied'
MIN_EVENT_INTERVAL = 2.


def parse_arguments() -> None:
    """
    Парсинг флагов в командной строке
    """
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
    """
    Проверка на пересечение
    """
    bx1, by1, bx2, by2 = box
    rx, ry, rw, rh = roi

    return not (bx2 < rx or bx1 > rx + rw or by2 < ry or by1 > ry + rh)


def main(video_path: str) -> None:
    """
    Основной скрипт для запуска
    """
    # Инициация видео
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f'[ERROR] Не удалось открыть видео {video_path}.')
        sys.exit(1)

    # Получение первого кадра
    ret, frame = cap.read()
    if not ret:
        print('[ERROR] Не удалось прочитать первый кадр.')
        sys.exit(1)

    # Выделение стола
    roi, x, y, w, h = select_table_roi(frame)
    print(f'[INFO] Выбранный столик: {roi}')

    # Загрузка модели
    print('[INFO] Загрузка модели YOLO...')
    model = YOLO('yolov8n.pt')
    print('[INFO] Модель загружена.')

    print('[INFO] Для закрытия окна нажмите Esc.')

    cv2.namedWindow('Processing', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Processing', 1280, 720)

    # Настройки для состояний
    current_state = EMPTY
    last_event_time = 0
    events = []

    # Основной цикл анализа видео
    while True:
        # Получение кадра
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = time.time()

        # Получение координат людей
        people_boxes = detect_people(frame, model)
        # Проверка на пересечение области человека и области стола
        people_in_roi = [box for box in people_boxes if is_intersection_with_table(box, roi)]
        # Определение текущего состояния
        new_state = OCCUPIED if len(people_in_roi) > 0 else EMPTY
        # Проверка переходного состояния
        if new_state != current_state:
            time_since_last_event = timestamp - last_event_time

            if time_since_last_event > MIN_EVENT_INTERVAL:
                if current_state == EMPTY and new_state == OCCUPIED:
                    print(f'[EVENT] К столику подошли в {timestamp:.2f}')
                    events.append({
                        'timestamp': timestamp,
                        'event': 'table_enter',
                    })

                elif current_state == OCCUPIED and new_state == EMPTY:
                    print(f'[EVENT] Столик освободился в {timestamp:.2f}')
                    events.append({
                        'timestamp': timestamp,
                        'event': 'table_freed',
                    })

                current_state = new_state
                last_event_time = timestamp
        # Выбор цвета
        color = (0, 255, 0) if current_state == EMPTY else (0, 0, 255)
        # Окрашивание столика
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # Отображение людей
        for (x1, y1, x2, y2) in people_boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        # Текст состояний
        cv2.putText(
            frame,
            f'State: {current_state}',
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )
        cv2.imshow('Processing', frame)

        # Выход по ESC
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    # Аналитика
    print('[INFO] Начало аналитики...')
    if len(events) == 0:
        print('[WARNING] Нет событий для анализа.')
        sys.exit(0)

    # Приведение событий "Подходит к столику" и "Столик освободился" к состояниям
    mapped_events = []
    for event in events:
        if event['event'] == 'table_enter':
            mapped_events.append({
                'Временная метка': event['timestamp'],
                'Событие': 'Занят',
            })
        elif event['event'] == 'table_freed':
            mapped_events.append({
                'Временная метка': event['timestamp'],
                'Событие': 'Пуст'
            })

    # Создание DataFrame
    df = pd.DataFrame(mapped_events)
    df = df.sort_values('timestamp').reset_index(drop=True)
    print(f'[INFO] DataFrame событий:\n{df}')

    # Расчёт интервалов
    durations = []

    for i in range(len(df) - 1):
        current_event = df.iloc[i]
        next_event = df.iloc[i + 1]

        if current_event['event'] == 'Пуст' and next_event['event'] == 'Занят':
            delta = next_event['timestamp'] - current_event['timestamp']
            durations.append(delta)

    if len(durations) == 0:
        print('[ERROR] Нет валидных пар "Пуст" -> "Занят"')
        sys.exit(0)

    avg_time = sum(durations) / len(durations)
    print('[INFO] Интервалы (сек.):')
    for duration in durations:
        print(f'{duration:.2f}')
    print(f'[INFO] Среднее время до повторного занятия стола: {avg_time:.2f} сек.')


if __name__ == '__main__':
    # args = parse_arguments()
    # main(args.video)
    main('видео 1.mp4')
