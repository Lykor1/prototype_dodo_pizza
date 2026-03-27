import argparse
import sys
from argparse import ArgumentParser
from typing import Tuple, List, Dict, Any

import cv2
import pandas as pd
from ultralytics import YOLO

"""
Константы
"""

EMPTY = 'empty'
OCCUPIED = 'occupied'
MIN_EVENT_INTERVAL = 2.
OUTPUT_VIDEO_NAME = 'output.mp4'
OUTPUT_CSV_FILE_NAME = 'output.csv'


def parse_arguments() -> argparse.Namespace:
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
    Проверка на пересечение bbox человека с областью стола
    """
    bx1, by1, bx2, by2 = box
    rx, ry, rw, rh = roi

    return not (bx2 < rx or bx1 > rx + rw or by2 < ry or by1 > ry + rh)


def init_video_capture(video_path: str) -> Tuple[cv2.VideoCapture, float, int, int]:
    """
    Открытие видео и получение параметров
    """
    # Инициация видео
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f'[ERROR] Не удалось открыть видео {video_path}.')
        sys.exit(1)

    # Настройка параметров для записи видео
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    return cap, fps, width, height


def read_first_frame(cap: cv2.VideoCapture) -> cv2.Mat:
    """
    Чтение первого кадра видео
    """
    ret, frame = cap.read()
    if not ret:
        print('[ERROR] Не удалось прочитать первый кадр.')
        sys.exit(1)

    return frame


def load_yolo_model() -> YOLO:
    """
    Загрузка модели YOLOv8
    """
    print('[INFO] Загрузка модели YOLO...')
    model = YOLO('yolov8n.pt')
    print('[INFO] Модель загружена.')

    return model


def create_video_writer(fps: float, width: int, height: int) -> cv2.VideoWriter:
    """
    Создание объекта для записи видео
    """
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO_NAME, fourcc, fps, (width, height))

    return out


def process_video(
        cap: cv2.VideoCapture,
        out: cv2.VideoWriter,
        model: YOLO,
        roi: cv2.typing.Rect,
        fps: float
) -> List[Dict[str, Any]]:
    """
    Основной цикл обработки видео
    """
    x, y, w, h = roi
    current_state = EMPTY
    last_event_time = 0.
    events: List[Dict[str, Any]] = []
    frame_idx = 0

    print('[INFO] Для закрытия окна нажмите Esc.')
    cv2.namedWindow('Processing', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Processing', 1280, 720)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_idx / fps
        people_boxes = detect_people(frame, model)
        people_in_roi = [box for box in people_boxes if is_intersection_with_table(box, roi)]
        new_state = OCCUPIED if len(people_in_roi) > 0 else EMPTY

        if new_state != current_state:
            time_since_last_event = timestamp - last_event_time

            if time_since_last_event > MIN_EVENT_INTERVAL:

                if current_state == EMPTY and new_state == OCCUPIED:
                    print(f'[EVENT] К столику подошли в {timestamp:.2f}')
                    events.append({
                        'Временная метка': timestamp,
                        'Событие': 'Занят',
                    })

                elif current_state == OCCUPIED and new_state == EMPTY:
                    print(f'[EVENT] Столик освободился в {timestamp:.2f}')
                    events.append({
                        'Временная метка': timestamp,
                        'Событие': 'Пуст',
                    })

                current_state = new_state
                last_event_time = timestamp

        color = (0, 255, 0) if current_state == EMPTY else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        for (x1, y1, x2, y2) in people_boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

        cv2.putText(
            frame,
            f'State: {current_state}',
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        out.write(frame)
        cv2.imshow('Processing', frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

        frame_idx += 1

    return events


def analyze_events(events: List[Dict[str, Any]]) -> None:
    """
    Анализ собранных данных событий: создание DataFrame, вычисление интервалов, сохранение CSV
    """
    print('[INFO] Начало аналитики...')
    if not events:
        print('[WARNING] Нет событий для анализа.')
        sys.exit(0)

    df = pd.DataFrame(events)
    df = df.sort_values('Временная метка').reset_index(drop=True)
    print(f'[INFO] DataFrame событий:\n{df}')

    df.to_csv(OUTPUT_CSV_FILE_NAME, index=False)
    print(f'[INFO] Данные о событиях сохранены в {OUTPUT_CSV_FILE_NAME}.')

    durations = []
    for i in range(len(df) - 1):
        current_event = df.iloc[i]
        next_event = df.iloc[i + 1]
        if current_event['Событие'] == 'Пуст' and next_event['Событие'] == 'Занят':
            delta = next_event['Временная метка'] - current_event['Временная метка']
            durations.append(delta)

    if not durations:
        print('[ERROR] Нет валидных пар "Пуст" -> "Занят"')
        sys.exit(0)

    avg_time = sum(durations) / len(durations)
    print('[INFO] Интервалы (сек.):')
    for duration in durations:
        print(f'{duration:.2f}')
    print(f'[INFO] Среднее время до повторного занятия стола: {avg_time:.2f} сек.')


def main(video_path: str) -> None:
    """
    Основной скрипт для запуска
    """
    cap, fps, width, height = init_video_capture(video_path)
    first_frame = read_first_frame(cap)
    roi, x, y, w, h = select_table_roi(first_frame)
    print(f'[INFO] Выбранный столик: {roi}')

    model = load_yolo_model()

    out = create_video_writer(fps, width, height)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    events = process_video(cap, out, model, roi, fps)
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    analyze_events(events)


if __name__ == '__main__':
    args = parse_arguments()
    main(args.video)
