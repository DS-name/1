import os
import sys
import cv2
import numpy as np
import time
import logging
from datetime import datetime
from typing import List, Tuple, Optional
import threading
import queue
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import shutil
import warnings

warnings.filterwarnings('ignore')

print("=== ЗАПУСК ПРОГРАММЫ ===")
print(f"Python: {sys.version}")
print(f"OpenCV: {cv2.__version__}")
print(f"Tkinter доступен: {tk.TkVersion if hasattr(tk, 'TkVersion') else 'N/A'}")


#КОНСТАНТЫ И НАСТРОЙКИ_____________________________________________________________________
class Config:
    """Класс конфигурации программы"""

    # Пути к файлам
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_DIR = os.path.join(BASE_DIR, "models")
    DATA_DIR = os.path.join(BASE_DIR, "data")
    LOGS_DIR = os.path.join(BASE_DIR, "logs")
    CAPTURES_DIR = os.path.join(BASE_DIR, "captures")

    MODEL_PATH = os.path.join(MODEL_DIR, "screw_classifier.pkl")
    SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
    LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")

    # Директории для данных обучения
    TRAIN_DATA_DIR = os.path.join(DATA_DIR, "train")
    TEST_DATA_DIR = os.path.join(DATA_DIR, "test")

    # Классы для классификации
    CLASSES = {
        'good': {'name': 'Годный', 'color': (0, 255, 0), 'code': 1},
        'bad': {'name': 'Брак', 'color': (0, 0, 255), 'code': 0}
    }

    # Параметры USB-камеры (оптимизировано для Logitech C270)
    CAMERA_SETTINGS = {
        'preferred_width': 1280,
        'preferred_height': 720,
        'fps': 30,
        'brightness': 50,
        'contrast': 50,
        'saturation': 50
    }

    # Параметры обработки изображений (оптимизировано для саморезов)
    IMAGE_PROCESSING = {
        'blur_size': (3, 3),
        'adaptive_block_size': 31,
        'adaptive_c': 5,
        'canny_low': 50,
        'canny_high': 150,
        'min_area': 500,  # Минимальная площадь объекта
        'max_area': 20000,  # Максимальная площадь объекта
        'min_aspect_ratio': 0.3,
        'max_aspect_ratio': 3.0
    }

    # Параметры машинного обучения
    MACHINE_LEARNING = {
        'classifier_type': 'random_forest',
        'test_size': 0.2,
        'random_state': 42,
        'n_estimators': 80,  # Уменьшено для быстродействия
        'confidence_threshold': 0.8,
        'min_train_samples': 30
    }

    # Параметры интерфейса
    UI = {
        'window_title': "Сортировка саморезов (Logitech C270)",
        'window_size': (1200, 700),
        'update_interval': 50,  # Уменьшено для более плавного обновления
        'log_lines_limit': 200,
        'max_display_size': (800, 600)  # Добавлено для ограничения размера изображений
    }

    @classmethod
    def ensure_directories(cls):
        """Создание всех необходимых директорий"""
        directories = [
            cls.MODEL_DIR,
            cls.DATA_DIR,
            cls.LOGS_DIR,
            cls.CAPTURES_DIR,
            cls.TRAIN_DATA_DIR,
            cls.TEST_DATA_DIR,
            os.path.join(cls.TRAIN_DATA_DIR, 'good'),
            os.path.join(cls.TRAIN_DATA_DIR, 'bad'),
            os.path.join(cls.TEST_DATA_DIR, 'good'),
            os.path.join(cls.TEST_DATA_DIR, 'bad')
        ]

        for directory in directories:
            os.makedirs(directory, exist_ok=True)


#МОДУЛЬ ЛОГИРОВАНИЯ________________________________________________________________________
class SimpleLogger:
    """Упрощенная система логирования"""

    def __init__(self):
        Config.ensure_directories()

        self.logger = logging.getLogger('ScrewSorter')
        self.logger.setLevel(logging.INFO)

        # Очищаем существующие обработчики
        self.logger.handlers.clear()

        # Консольный обработчик
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

        # GUI очередь
        self.gui_queue = queue.Queue(maxsize=200)

        self.info("Система логирования инициализирована")

    def info(self, msg):
        self.logger.info(msg)
        self._add_to_gui_queue(f"INFO: {msg}")

    def error(self, msg):
        self.logger.error(msg)
        self._add_to_gui_queue(f"ERROR: {msg}")

    def warning(self, msg):
        self.logger.warning(msg)
        self._add_to_gui_queue(f"WARN: {msg}")

    def _add_to_gui_queue(self, msg):
        try:
            if self.gui_queue.full():
                self.gui_queue.get_nowait()
            self.gui_queue.put(msg)
        except (queue.Empty, queue.Full):
            pass


#УПРАВЛЕНИЕ USB-КАМЕРОЙ____________________________________________________________________
class USBCamera:
    """Класс для работы с USB-камерой Logitech C270"""

    def __init__(self, logger: SimpleLogger):
        self.logger = logger
        self.camera = None
        self.is_camera_active = False
        self.current_fps = 0
        self.frame_count = 0
        self.last_frame_time = time.time()

    def connect(self) -> bool:
        """Подключение к USB-камеры"""
        try:
            if self.is_camera_active:
                self.logger.info("Камера уже подключена")
                return True

            # Пробуем разные индексы камер
            for camera_index in range(3):  # Проверяем до 3 камер
                try:
                    self.logger.info(f"Попытка подключения к камере с индексом {camera_index}")
                    self.camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)  # Используем DSHOW для Windows

                    if not self.camera.isOpened():
                        self.logger.info(f"Камера {camera_index} не открылась, пробуем следующий индекс")
                        self.camera.release()
                        continue

                    # Даем камере время на инициализацию
                    time.sleep(0.5)

                    if not self.camera.isOpened():
                        self.logger.info(f"Камера {camera_index} не открылась после паузы")
                        self.camera.release()
                        continue

                    # Настраиваем параметры для Logitech C270
                    self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_SETTINGS['preferred_width'])
                    self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_SETTINGS['preferred_height'])
                    self.camera.set(cv2.CAP_PROP_FPS, Config.CAMERA_SETTINGS['fps'])

                    # Дополнительные настройки для стабильности
                    self.camera.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                    self.camera.set(cv2.CAP_PROP_FOCUS, 50)
                    self.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # 0.25 = manual mode
                    self.camera.set(cv2.CAP_PROP_EXPOSURE, 50)

                    # Пробуем получить тестовый кадр
                    ret, test_frame = self.camera.read()
                    if not ret or test_frame is None:
                        self.logger.warning(f"Не удалось получить кадр с камеры {camera_index}")
                        self.camera.release()
                        continue

                    # Получаем фактическое разрешение
                    width = int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    fps = self.camera.get(cv2.CAP_PROP_FPS)

                    self.is_camera_active = True

                    self.logger.info(f"Подключено к камере {camera_index}: {width}x{height}@{fps:.1f}FPS")

                    # Проверка FPS
                    if fps < 15:
                        self.logger.warning(f"Низкий FPS камеры: {fps:.1f}")

                    return True

                except (cv2.error, OSError, RuntimeError) as connect_error:
                    self.logger.error(f"Ошибка при подключении к камере {camera_index}: {connect_error}")
                    if self.camera:
                        self.camera.release()
                    continue

            self.logger.error("Не найдено доступных USB-камер")
            return False

        except Exception as connect_error:  # pylint: disable=broad-except
            self.logger.error(f"Ошибка подключения к камере: {connect_error}")
            return False

    def capture_frame(self) -> Optional[np.ndarray]:
        """Захват кадра с камеры"""
        try:
            if not self.is_camera_active:
                return None

            ret, frame = self.camera.read()

            if not ret:
                # Пробуем переподключиться если кадр не получен
                self.logger.warning("Не удалось получить кадр с камеры")
                return None

            # Расчет FPS
            self.frame_count += 1
            current_time = time.time()

            if current_time - self.last_frame_time >= 1.0:
                self.current_fps = self.frame_count
                self.frame_count = 0
                self.last_frame_time = current_time

            return frame

        except (cv2.error, OSError, RuntimeError) as capture_error:
            self.logger.error(f"Ошибка захвата кадра: {capture_error}")
            return None

    def disconnect(self):
        """Отключение от камеры"""
        try:
            if self.camera:
                self.camera.release()
                self.camera = None
            self.is_camera_active = False
            self.logger.info("Камера отключена")
        except (cv2.error, OSError, RuntimeError) as disconnect_error:
            self.logger.error(f"Ошибка отключения камеры: {disconnect_error}")


#ОБРАБОТКА ИЗОБРАЖЕНИЙ_____________________________________________________________________
class ImageProcessor:
    """Обработка изображений для детекции саморезов"""

    def __init__(self, logger: SimpleLogger):
        self.logger = logger

    def preprocess_image(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Предобработка изображения для обнаружения саморезов"""
        try:
            if image is None:
                return None

            # Конвертация в градации серого
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # Улучшение контраста
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)

            # Размытие для удаления шума
            blurred = cv2.GaussianBlur(enhanced, Config.IMAGE_PROCESSING['blur_size'], 0)

            # Бинаризация
            binary = cv2.adaptiveThreshold(
                blurred, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                Config.IMAGE_PROCESSING['adaptive_block_size'],
                Config.IMAGE_PROCESSING['adaptive_c']
            )

            # Морфологические операции
            kernel = np.ones((3, 3), np.uint8)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

            return binary

        except (cv2.error, ValueError, TypeError) as process_error:
            self.logger.error(f"Ошибка предобработки: {process_error}")
            return None

    def detect_screws(self, binary_image: np.ndarray) -> List[np.ndarray]:
        """Детектция саморезов на изображении"""
        try:
            if binary_image is None:
                return []

            # Находим контуры
            contours, _ = cv2.findContours(
                binary_image,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            filtered_contours = []

            for contour in contours:
                # Вычисляем площадь
                area = cv2.contourArea(contour)

                # Фильтрация по площади
                if area < Config.IMAGE_PROCESSING['min_area'] or area > Config.IMAGE_PROCESSING['max_area']:
                    continue

                # Вычисляем ограничивающий прямоугольник
                x_pos, y_pos, width, height = cv2.boundingRect(contour)

                # Фильтрация по соотношению сторон (саморезы обычно вытянутые)
                if height > 0:
                    aspect_ratio = width / height
                    if (aspect_ratio < Config.IMAGE_PROCESSING['min_aspect_ratio'] or
                            aspect_ratio > Config.IMAGE_PROCESSING['max_aspect_ratio']):
                        continue

                filtered_contours.append(contour)

            # Сортируем по площади (от большего к меньшему)
            filtered_contours.sort(key=cv2.contourArea, reverse=True)

            return filtered_contours

        except (cv2.error, ValueError, TypeError) as detection_error:
            self.logger.error(f"Ошибка детектирования: {detection_error}")
            return []

    def extract_features(self, image: np.ndarray, contour: np.ndarray) -> Optional[np.ndarray]:
        """Извлечение признаков из самореза"""
        try:
            # Получаем ROI (область интереса)
            x_pos, y_pos, width, height = cv2.boundingRect(contour)

            # Добавляем отступы
            margin = 10
            x_pos = max(0, x_pos - margin)
            y_pos = max(0, y_pos - margin)
            width = min(image.shape[1] - x_pos, width + 2 * margin)
            height = min(image.shape[0] - y_pos, height + 2 * margin)

            # Вырезаем ROI
            roi = image[y_pos:y_pos + height, x_pos:x_pos + width]

            if roi.size == 0:
                return None

            # Конвертируем при необходимости
            if len(roi.shape) == 3:
                roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            else:
                roi_gray = roi

            # Простые признаки для классификации
            features = []

            # 1. Статистика интенсивности
            mean_val = np.mean(roi_gray)
            std_val = np.std(roi_gray)
            features.extend([mean_val, std_val])

            # 2. Геометрические признаки
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            features.extend([area, perimeter])

            # 3. Отношение сторон
            aspect_ratio = width / height if height > 0 else 0
            features.append(aspect_ratio)

            # 4. Компактность
            if perimeter > 0:
                compactness = (perimeter ** 2) / (4 * np.pi * area) if area > 0 else 0
                features.append(compactness)

            # 5. Гистограмма градиентов (упрощенная)
            sobel_x = cv2.Sobel(roi_gray, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(roi_gray, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
            features.append(np.mean(gradient_magnitude))
            features.append(np.std(gradient_magnitude))

            return np.array(features, dtype=np.float32)

        except (cv2.error, ValueError, TypeError, ZeroDivisionError) as feature_error:
            self.logger.error(f"Ошибка извлечения признаков: {feature_error}")
            return None

    @staticmethod
    def draw_results(image: np.ndarray, contours: List[np.ndarray],
                     predictions: List[str], confidences: List[float]) -> np.ndarray:
        """Отрисовка результатов на изображении"""
        result_image = image.copy()

        # Счетчики для текущего кадра
        good_count = 0
        bad_count = 0

        for i, (contour, prediction, confidence) in enumerate(zip(contours, predictions, confidences)):
            # Выбираем цвет в зависимости от класса
            if prediction == 'good':
                color = (0, 255, 0)  # Зеленый
                label = "GOOD"
                good_count += 1
            else:
                color = (0, 0, 255)  # Красный
                label = "BAD"
                bad_count += 1

            # Рисуем ограничивающий прямоугольник
            x_pos, y_pos, width, height = cv2.boundingRect(contour)
            cv2.rectangle(result_image, (x_pos, y_pos), (x_pos + width, y_pos + height), color, 2)

            # Добавляем текст с номером и уверенностью
            text = f"#{i + 1}: {label} ({confidence:.2f})"
            cv2.putText(result_image, text, (x_pos, y_pos - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Добавляем статистику для текущего кадра
        total = len(predictions)

        if total > 0:
            stats_text = f"Good: {good_count} | Bad: {bad_count} | Total: {total}"
            cv2.putText(result_image, stats_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return result_image


#СИСТЕМА МАШИННОГО ОБУЧЕНИЯ________________________________________________________________
class MachineLearningSystem:
    """Система машинного обучения для классификации саморезов"""

    def __init__(self, logger: SimpleLogger):
        self.logger = logger
        self.classifier = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.is_trained = False

        # Загружаем модель если существует
        self.load_model()

        self.logger.info("Система машинного обучения инициализирована")

    def create_classifier(self):
        """Создание классификатора"""
        try:
            self.classifier = RandomForestClassifier(
                n_estimators=Config.MACHINE_LEARNING['n_estimators'],
                random_state=Config.MACHINE_LEARNING['random_state'],
                n_jobs=-1
            )
            self.logger.info("Создан классификатор Random Forest")
            return True
        except (ValueError, RuntimeError) as classifier_error:
            self.logger.error(f"Ошибка создания классификатора: {classifier_error}")
            return False

    def load_model(self):
        """Загрузка модели из файлов"""
        try:
            if (os.path.exists(Config.MODEL_PATH) and
                    os.path.exists(Config.SCALER_PATH) and
                    os.path.exists(Config.LABEL_ENCODER_PATH)):

                with open(Config.MODEL_PATH, 'rb') as model_file:
                    self.classifier = pickle.load(model_file)

                with open(Config.SCALER_PATH, 'rb') as scaler_file:
                    self.scaler = pickle.load(scaler_file)

                with open(Config.LABEL_ENCODER_PATH, 'rb') as encoder_file:
                    self.label_encoder = pickle.load(encoder_file)

                # Проверяем, что модель корректно загружена
                if self.classifier and hasattr(self.classifier, 'n_features_in_'):
                    self.is_trained = True
                    self.logger.info("Модель загружена из файла")
                    return True
                self.logger.warning("Загруженная модель некорректна, создаю новую")
                return self.create_classifier()
            self.logger.info("Файлы модели не найдены, создаю новую модель")
            return self.create_classifier()

        except (FileNotFoundError, pickle.PickleError, EOFError) as load_error:
            self.logger.error(f"Ошибка загрузки модели: {load_error}")
            return self.create_classifier()

    def save_model(self):
        """Сохранение модели в файлы"""
        try:
            Config.ensure_directories()

            from typing import BinaryIO

            with open(Config.MODEL_PATH, 'wb') as model_file:
                file_obj: BinaryIO = model_file
                pickle.dump(self.classifier, file_obj, protocol=pickle.HIGHEST_PROTOCOL)# type: ignore

            with open(Config.SCALER_PATH, 'wb') as scaler_file:
                file_obj: BinaryIO = scaler_file
                pickle.dump(self.scaler, file_obj, protocol=pickle.HIGHEST_PROTOCOL)# type: ignore

            with open(Config.LABEL_ENCODER_PATH, 'wb') as encoder_file:
                file_obj: BinaryIO = encoder_file
                pickle.dump(self.label_encoder, file_obj, protocol=pickle.HIGHEST_PROTOCOL)# type: ignore

            self.logger.info("Модель сохранена")
            return True

        except (IOError, pickle.PickleError) as save_error:
            self.logger.error(f"Ошибка сохранения модели: {save_error}")
            return False

    def load_training_data(self, data_dir: str) -> Tuple[List[np.ndarray], List[str]]:
        """Загрузка данных для обучения"""
        features = []
        labels = []

        try:
            self.logger.info(f"Загрузка данных из: {data_dir}")

            for class_name in ['good', 'bad']:
                class_dir = os.path.join(data_dir, class_name)

                if not os.path.exists(class_dir):
                    self.logger.warning(f"Директория не существует: {class_dir}")
                    continue

                # Получаем список изображений
                image_files = [f for f in os.listdir(class_dir)
                               if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

                self.logger.info(f"Найдено {len(image_files)} изображений для класса '{class_name}'")

                # Создаем обработчик изображений
                img_processor = ImageProcessor(self.logger)

                for img_file in image_files:
                    img_path = os.path.join(class_dir, img_file)

                    try:
                        # Загрузка изображения
                        image = cv2.imread(img_path)
                        if image is None:
                            continue

                        # Предобработка
                        binary = img_processor.preprocess_image(image)
                        if binary is None:
                            continue

                        # Детектирование объектов
                        contours = img_processor.detect_screws(binary)

                        if contours:
                            # Берем самый большой объект
                            main_contour = max(contours, key=cv2.contourArea)

                            # Извлечение признаков
                            feature = img_processor.extract_features(image, main_contour)

                            if feature is not None:
                                features.append(feature)
                                labels.append(class_name)

                    except Exception as file_error:  # pylint: disable=broad-except
                        self.logger.error(f"Ошибка обработки {img_file}: {file_error}")
                        continue

            self.logger.info(f"Загружено {len(features)} образцов для обучения")
            return features, labels

        except (OSError, IOError) as data_error:
            self.logger.error(f"Ошибка загрузки данных: {data_error}")
            return [], []

    def train_model(self) -> bool:
        """Обучение модели"""
        try:
            # Загрузка данных
            features, labels = self.load_training_data(Config.TRAIN_DATA_DIR)

            if len(features) < Config.MACHINE_LEARNING['min_train_samples']:
                self.logger.error(
                    f"Недостаточно данных для обучения. Минимум: {Config.MACHINE_LEARNING['min_train_samples']}")
                return False

            # Преобразование данных
            x = np.array(features)
            y = np.array(labels)

            # Кодирование меток
            y_encoded = self.label_encoder.fit_transform(y)

            # Разделение на обучающую и тестовую выборки
            x_train, x_test, y_train, y_test = train_test_split(
                x, y_encoded,
                test_size=Config.MACHINE_LEARNING['test_size'],
                random_state=Config.MACHINE_LEARNING['random_state'],
                stratify=y_encoded
            )

            # Масштабирование признаков
            x_train_scaled = self.scaler.fit_transform(x_train)
            x_test_scaled = self.scaler.transform(x_test)

            # Создание классификатора если нужно
            if self.classifier is None:
                self.create_classifier()

            # Обучение модели
            self.classifier.fit(x_train_scaled, y_train)

            # Оценка модели
            train_score = self.classifier.score(x_train_scaled, y_train)
            test_score = self.classifier.score(x_test_scaled, y_test)

            self.is_trained = True

            # Сохранение модели
            self.save_model()

            self.logger.info(f"Модель обучена. Точность на обучающей выборке: {train_score:.4f}")
            self.logger.info(f"Точность на тестовой выборке: {test_score:.4f}")

            return True

        except (ValueError, RuntimeError, MemoryError) as train_error:
            self.logger.error(f"Ошибка обучения модели: {train_error}")
            return False

    def predict(self, features: np.ndarray) -> Tuple[str, float]:
        """Предсказание класса для объекта"""
        try:
            if not self.is_trained or self.classifier is None:
                return 'bad', 0.0

            # Преобразование в 2D массив если нужно
            if features.ndim == 1:
                features = features.reshape(1, -1)

            # Проверка количества признаков
            if features.shape[1] != self.classifier.n_features_in_:
                self.logger.error(f"Неверное количество признаков: {features.shape[1]}, "
                                  f"ожидается {self.classifier.n_features_in_}")
                return 'bad', 0.0

            # Масштабирование признаков
            features_scaled = self.scaler.transform(features)

            # Предсказание с вероятностями
            probabilities = self.classifier.predict_proba(features_scaled)[0]
            prediction_idx = np.argmax(probabilities)
            confidence = probabilities[prediction_idx]

            # Получение имени класса
            if prediction_idx < len(self.label_encoder.classes_):
                class_name = self.label_encoder.classes_[prediction_idx]
            else:
                class_name = 'bad'

            # Проверка порога уверенности
            if confidence < Config.MACHINE_LEARNING['confidence_threshold']:
                class_name = 'bad'
                confidence = 0.0

            return class_name, float(confidence)

        except (ValueError, RuntimeError, AttributeError) as predict_error:
            self.logger.error(f"Ошибка предсказания: {predict_error}")
            return 'bad', 0.0


#ГЛАВНЫЙ ИНТЕРФЕЙС_________________________________________________________________________
class MainApplication:
    """Главное окно приложения"""

    def __init__(self, root):
        print("Инициализация MainApplication...")

        self.root = root

        # Инициализация переменных интерфейса
        self.camera_button = None
        self.start_stop_button = None
        self.capture_button = None
        self.camera_status_label = None
        self.fps_label = None
        self.model_status_label = None
        self.total_label = None
        self.good_label = None
        self.bad_label = None
        self.log_text = None
        self.image_label = None

        try:
            # Пробуем установить иконку если есть
            icon_path = os.path.join(Config.BASE_DIR, "icon.ico")
            if os.path.exists(icon_path):
                self.root.iconbitmap(icon_path)
        except (tk.TclError, IOError):
            pass

        self.root.title(Config.UI['window_title'])
        self.root.geometry(f"{Config.UI['window_size'][0]}x{Config.UI['window_size'][1]}")

        # Устанавливаем минимальный размер окна
        self.root.minsize(800, 600)

        # Делаем окно поверх других временно
        self.root.attributes('-topmost', True)
        self.root.update()
        self.root.attributes('-topmost', False)

        # Инициализация системы
        print("Создание директорий...")
        Config.ensure_directories()

        # Создание компонентов системы
        print("Инициализация компонентов...")
        self.logger = SimpleLogger()
        self.image_processor = ImageProcessor(self.logger)
        self.ml_system = MachineLearningSystem(self.logger)
        self.camera = USBCamera(self.logger)

        # Состояние системы
        self.is_processing = False
        self.is_camera_connected = False
        self.processing_thread = None  # Добавлено для управления потоком

        # Статистика для текущего кадра
        self.current_frame_stats = {
            'total': 0,  # Всего объектов в текущем кадре
            'good': 0,  # Годных в текущем кадре
            'bad': 0  # Брака в текущем кадре
        }

        # Очередь для изображений - УВЕЛИЧЕНА для плавности
        self.image_queue = queue.Queue(maxsize=5)

        # Создание интерфейса
        print("Создание интерфейса...")
        self.setup_ui()

        # НЕ автоподключаем камеру сразу - делаем это после показа окна
        print("Откладываем автоподключение к камере...")
        self.root.after(1000, self.delayed_auto_connect)  # Задержка 1 секунда

        # Запуск обновления интерфейса
        print("Запуск обновления интерфейса...")
        self.update_ui()

        # Обработка закрытия окна
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.logger.info("Система сортировки саморезов запущена")
        print("=== ИНИЦИАЛИЗАЦИЯ ЗАВЕРШЕНА ===")

    def delayed_auto_connect(self):
        """Отложенное автоподключение к камере"""
        print("Запуск отложенного автоподключения к камере...")
        try:
            self.auto_connect_camera()
        except Exception as auto_connect_error:  # pylint: disable=broad-except
            print(f"Ошибка при отложенном автоподключении: {auto_connect_error}")
            self.logger.error(f"Ошибка при автоподключении к камере: {auto_connect_error}")

    def setup_ui(self):
        """Настройка пользовательского интерфейса"""
        try:
            # Основной контейнер
            main_container = ttk.Frame(self.root, padding="10")
            main_container.grid(row=0, column=0, sticky="nsew")

            self.root.columnconfigure(0, weight=1)
            self.root.rowconfigure(0, weight=1)
            main_container.columnconfigure(1, weight=1)
            main_container.rowconfigure(0, weight=1)

            # ========== ЛЕВАЯ ПАНЕЛЬ: УПРАВЛЕНИЕ ==========
            left_panel = ttk.Frame(main_container)
            left_panel.grid(row=0, column=0, sticky="nsw")

            # Панель управления камерой
            camera_frame = ttk.LabelFrame(left_panel, text="Управление камерой", padding="10")
            camera_frame.grid(row=0, column=0, pady=(0, 10), sticky=tk.W)

            self.camera_button = ttk.Button(
                camera_frame,
                text="ПОДКЛЮЧИТЬ КАМЕРУ",
                command=self.toggle_camera_connection,
                width=30
            )
            self.camera_button.grid(row=0, column=0, pady=5)

            self.start_stop_button = ttk.Button(
                camera_frame,
                text="ЗАПУСТИТЬ ОБРАБОТКУ",
                command=self.toggle_processing,
                width=30
            )
            self.start_stop_button.grid(row=1, column=0, pady=5)

            self.capture_button = ttk.Button(
                camera_frame,
                text="ЗАХВАТ КАДРА",
                command=self.capture_single_frame,
                width=30
            )
            self.capture_button.grid(row=2, column=0, pady=5)

            # Статус камеры
            self.camera_status_label = ttk.Label(camera_frame, text="Камера: Отключена")
            self.camera_status_label.grid(row=3, column=0, pady=5)

            self.fps_label = ttk.Label(camera_frame, text="FPS: 0.0")
            self.fps_label.grid(row=4, column=0, pady=5)

            # Панель обучения модели
            training_frame = ttk.LabelFrame(left_panel, text="Обучение модели", padding="10")
            training_frame.grid(row=1, column=0, pady=(0, 10), sticky=tk.W)

            ttk.Button(
                training_frame,
                text="ОБУЧИТЬ МОДЕЛЬ",
                command=self.train_model_dialog,
                width=30
            ).grid(row=0, column=0, pady=5)

            ttk.Button(
                training_frame,
                text="СОБРАТЬ ДАННЫЕ",
                command=self.collect_data_dialog,
                width=30
            ).grid(row=1, column=0, pady=5)

            ttk.Button(
                training_frame,
                text="ИМПОРТ ИЗОБРАЖЕНИЙ",
                command=self.import_images,
                width=30
            ).grid(row=2, column=0, pady=5)

            self.model_status_label = ttk.Label(training_frame, text="Модель: Не обучена")
            self.model_status_label.grid(row=3, column=0, pady=5)

            # Статистика текущего кадра
            stats_frame = ttk.LabelFrame(left_panel, text="Обработано", padding="10")
            stats_frame.grid(row=2, column=0, pady=(0, 10), sticky=tk.W)

            self.total_label = ttk.Label(stats_frame, text="Всего: 0")
            self.total_label.grid(row=0, column=0, sticky=tk.W, pady=2)

            self.good_label = ttk.Label(stats_frame, text="Годные: 0")
            self.good_label.grid(row=1, column=0, sticky=tk.W, pady=2)

            self.bad_label = ttk.Label(stats_frame, text="Брак: 0")
            self.bad_label.grid(row=2, column=0, sticky=tk.W, pady=2)

            # Журнал событий
            log_frame = ttk.LabelFrame(left_panel, text="Журнал событий", padding="10")
            log_frame.grid(row=3, column=0, sticky="nsew")

            left_panel.rowconfigure(3, weight=1)

            self.log_text = scrolledtext.ScrolledText(log_frame, height=12, width=35,
                                                      font=('Courier', 9), wrap=tk.WORD)
            self.log_text.grid(row=0, column=0, sticky="nsew")  # ДОБАВЬТЕ ЭТУ СТРОКУ

            log_frame.columnconfigure(0, weight=1)
            log_frame.rowconfigure(0, weight=1)

            # ========== ПРАВАЯ ПАНЕЛЬ: ИЗОБРАЖЕНИЕ ==========
            right_panel = ttk.LabelFrame(main_container, text="Изображение с камеры", padding="10")
            right_panel.grid(row=0, column=1, sticky="nsew")  # ДОБАВЬТЕ ЭТУ СТРОКУ!

            right_panel.columnconfigure(0, weight=1)
            right_panel.rowconfigure(0, weight=1)

            # Контейнер для изображения
            self.image_label = ttk.Label(right_panel, background='black')
            self.image_label.grid(row=0, column=0, sticky="nsew")

            right_panel.rowconfigure(0, weight=1)
            right_panel.columnconfigure(0, weight=1)

            print("Интерфейс создан успешно")

        except (tk.TclError, AttributeError) as ui_error:
            print(f"Ошибка создания интерфейса: {ui_error}")
            import traceback
            traceback.print_exc()
            raise

    def auto_connect_camera(self):
        """Автоматическое подключение к камере в отдельном потоке"""
        print("Начало автоподключения к камере...")

        def connect_task():
            try:
                print("Запуск задачи подключения в отдельном потоке...")
                if self.camera.connect():
                    self.is_camera_connected = True
                    # Обновляем GUI из главного потока
                    self.root.after(0, lambda: self.camera_button.config(text="ОТКЛЮЧИТЬ КАМЕРУ"))
                    self.root.after(0, lambda: self.camera_status_label.config(text="Камера: Подключена"))
                    print("Камера успешно подключена")
                else:
                    self.logger.warning("Не удалось автоматически подключить камеру")
                    print("Не удалось подключить камеру")

            except Exception as connect_task_error:  # pylint: disable=broad-except
                error_msg = f"Ошибка подключения камеры: {connect_task_error}"
                print(error_msg)
                self.logger.error(error_msg)
                # Показываем сообщение в GUI
                self.root.after(0, lambda: messagebox.showwarning(
                    "Внимание",
                    "Не удалось подключиться к камере.\nПроверьте подключение и нажмите 'Подключить камеру' вручную."
                ))

        # Запускаем подключение в отдельном потоке
        print("Создание потока для подключения к камере...")
        threading.Thread(target=connect_task, daemon=True).start()

    def toggle_camera_connection(self):
        """Переключение подключения камеры"""
        try:
            if self.is_camera_connected:
                # Останавливаем обработку если она идет
                if self.is_processing:
                    self.toggle_processing()

                self.camera.disconnect()
                self.is_camera_connected = False
                self.camera_button.config(text="ПОДКЛЮЧИТЬ КАМЕРУ")
                self.camera_status_label.config(text="Камера: Отключена")
            else:
                def connect_in_thread():
                    try:
                        if self.camera.connect():
                            self.is_camera_connected = True
                            self.root.after(0, lambda: self.camera_button.config(text="ОТКЛЮЧИТЬ КАМЕРУ"))
                            self.root.after(0, lambda: self.camera_status_label.config(text="Камера: Подключена"))
                        else:
                            self.root.after(0, lambda: messagebox.showerror("Ошибка", "Не удалось подключить камеру"))
                    except Exception as connect_error:  # pylint: disable=broad-except
                        self.root.after(0, lambda: messagebox.showerror(
                            "Ошибка", f"Ошибка подключения: {str(connect_error)}"))

                # Запускаем в отдельном потоке
                threading.Thread(target=connect_in_thread, daemon=True).start()

        except Exception as toggle_error:  # pylint: disable=broad-except
            self.logger.error(f"Ошибка переключения камеры: {toggle_error}")

    def toggle_processing(self):
        """Переключение режима обработки"""
        if self.is_processing:
            # Останавливаем обработку
            self.is_processing = False
            self.start_stop_button.config(text="ЗАПУСТИТЬ ОБРАБОТКУ")
            self.logger.info("Обработка остановлена")

            # Очищаем очередь
            while not self.image_queue.empty():
                try:
                    self.image_queue.get_nowait()
                except queue.Empty:
                    break

            # Ждем завершения потока
            if self.processing_thread and self.processing_thread.is_alive():
                self.processing_thread.join(timeout=2.0)
        else:
            # Запускаем обработку
            if not self.is_camera_connected:
                messagebox.showwarning("Предупреждение", "Камера не подключена")
                return

            self.is_processing = True
            self.start_stop_button.config(text="ОСТАНОВИТЬ ОБРАБОТКУ")
            self.logger.info("Обработка запущена")

            # Очищаем очередь перед запуском
            while not self.image_queue.empty():
                try:
                    self.image_queue.get_nowait()
                except queue.Empty:
                    break

            # Запускаем поток обработки
            self.processing_thread = threading.Thread(target=self.processing_loop, daemon=True)
            self.processing_thread.start()

    def processing_loop(self):
        """Цикл обработки изображений - ИСПРАВЛЕННАЯ ВЕРСИЯ"""
        try:
            self.logger.info("Начало обработки в отдельном потоке")

            while self.is_processing and self.is_camera_connected:
                try:

                    # Захват кадра
                    frame = self.camera.capture_frame()

                    if frame is None:
                        time.sleep(0.05)  # Короткая пауза при отсутствии кадра
                        continue

                    # Создаем копию для отображения
                    display_frame = frame.copy()

                    # Обработка изображения
                    binary = self.image_processor.preprocess_image(frame)

                    if binary is not None:
                        # Детектирование
                        contours = self.image_processor.detect_screws(binary)

                        if contours:
                            predictions = []
                            confidences = []

                            # Обнуляем счетчики перед обработкой текущего кадра
                            current_good = 0
                            current_bad = 0

                            # Обработка каждого объекта
                            for contour in contours:
                                # Извлечение признаков
                                features = self.image_processor.extract_features(frame, contour)

                                if features is not None:
                                    # Классификация
                                    class_name, confidence = self.ml_system.predict(features)

                                    predictions.append(class_name)
                                    confidences.append(confidence)

                                    # Обновление статистики для текущего кадра
                                    if class_name == 'good':
                                        current_good += 1
                                    else:
                                        current_bad += 1

                            # Сохраняем статистику для текущего кадра
                            self.current_frame_stats = {
                                'total': len(predictions),
                                'good': current_good,
                                'bad': current_bad
                            }

                            # Отрисовка результатов
                            if predictions:  # Только если есть предсказания
                                display_frame = self.image_processor.draw_results(
                                    display_frame, contours, predictions, confidences
                                )

                    # Очищаем очередь если она переполнена
                    if self.image_queue.full():
                        try:
                            self.image_queue.get_nowait()
                        except queue.Empty:
                            pass

                    # Добавляем в очередь
                    try:
                        self.image_queue.put(display_frame, timeout=0.01)
                    except queue.Full:
                        pass

                    # Небольшая задержка для снижения нагрузки
                    time.sleep(0.03)  # ~30 FPS

                except Exception as frame_error:  # pylint: disable=broad-except
                    self.logger.error(f"Ошибка в обработке кадра: {frame_error}")
                    time.sleep(0.1)

        except Exception as loop_error:  # pylint: disable=broad-except
            self.logger.error(f"Ошибка в цикле обработки: {loop_error}")

    def update_ui(self):
        """Обновление пользовательского интерфейса - ИСПРАВЛЕННАЯ ВЕРСИЯ"""
        try:
            # Обновление изображения
            if not self.image_queue.empty():
                image = None
                try:
                    image = self.image_queue.get_nowait()
                except queue.Empty:
                    pass

                if image is not None:
                    # Преобразование для Tkinter
                    try:
                        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        image_pil = Image.fromarray(image_rgb)

                        # Получаем размеры метки
                        label_width = self.image_label.winfo_width()
                        label_height = self.image_label.winfo_height()

                        # Если метка еще не отрисована, используем дефолтные размеры
                        if label_width < 10 or label_height < 10:
                            label_width = Config.UI['max_display_size'][0]
                            label_height = Config.UI['max_display_size'][1]

                        # Ограничиваем максимальный размер
                        max_width = Config.UI['max_display_size'][0]
                        max_height = Config.UI['max_display_size'][1]

                        display_width = min(label_width, max_width)
                        display_height = min(label_height, max_height)

                        if display_width > 0 and display_height > 0:
                            img_ratio = image_pil.width / image_pil.height
                            label_ratio = display_width / display_height

                            if img_ratio > label_ratio:
                                new_width = display_width
                                new_height = int(display_width / img_ratio)
                            else:
                                new_height = display_height
                                new_width = int(display_height * img_ratio)

                            # Гарантируем минимальный размер
                            new_width = max(10, new_width)
                            new_height = max(10, new_height)

                            # Изменяем размер
                            image_pil = image_pil.resize((new_width, new_height), Image.Resampling.LANCZOS)

                            # Освобождаем предыдущее изображение
                            if hasattr(self.image_label, '_current_photo'):
                                self.image_label._current_photo = None

                            # Отображение
                            photo = ImageTk.PhotoImage(image_pil)
                            self.image_label.configure(image=photo)
                            self.image_label.image = photo
                            self.image_label._current_photo = photo
                    except (cv2.error, ValueError, TypeError) as image_error:
                        self.logger.error(f"Ошибка преобразования изображения: {image_error}")

            # Обновление статистики текущего кадра
            self.total_label.config(text=f"Всего: {self.current_frame_stats['total']}")
            self.good_label.config(text=f"Годных: {self.current_frame_stats['good']}")
            self.bad_label.config(text=f"Брака: {self.current_frame_stats['bad']}")

            # Обновление статуса камеры
            self.fps_label.config(text=f"FPS: {self.camera.current_fps}")

            # Обновление статуса модели
            model_status = "Обучена" if self.ml_system.is_trained else "Не обучена"
            self.model_status_label.config(text=f"Модель: {model_status}")

            # Обновление журнала
            self.update_logs()

        except (AttributeError, tk.TclError):
            # Тихий сброс ошибок в UI потоке
            pass

        # Планирование следующего обновления
        self.root.after(Config.UI['update_interval'], self.update_ui)

    def update_logs(self):
        """Обновление окна журнала"""
        try:
            while not self.logger.gui_queue.empty():
                log_entry = self.logger.gui_queue.get_nowait()
                self.log_text.insert(tk.END, log_entry + "\n")
                self.log_text.see(tk.END)

                # Ограничение количества строк
                if int(self.log_text.index('end-1c').split('.')[0]) > Config.UI['log_lines_limit']:
                    self.log_text.delete(1.0, 2.0)
        except (AttributeError, tk.TclError):
            pass

    def capture_single_frame(self):
        """Захват одиночного кадра"""
        try:
            if not self.is_camera_connected:
                messagebox.showwarning("Предупреждение", "Камера не подключена")
                return

            frame = self.camera.capture_frame()
            if frame is not None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = os.path.join(Config.CAPTURES_DIR, f"capture_{timestamp}.jpg")

                cv2.imwrite(filename, frame)
                self.logger.info(f"Кадр сохранен: {filename}")
                messagebox.showinfo("Сохранение", f"Кадр сохранен:\n{filename}")

        except (cv2.error, IOError) as capture_error:
            self.logger.error(f"Ошибка захвата кадра: {capture_error}")

    def train_model_dialog(self):
        """Диалог обучения модели"""
        try:
            dialog = tk.Toplevel(self.root)
            dialog.title("Обучение модели")
            dialog.geometry("300x200")
            dialog.transient(self.root)
            dialog.grab_set()

            ttk.Label(dialog, text="Обучение модели", font=('Arial', 12, 'bold')).pack(pady=20)

            progress_label = ttk.Label(dialog, text="Подготовка...")
            progress_label.pack(pady=10)

            def train_task():
                try:
                    def update_progress(progress_text):
                        self.root.after(0, lambda: progress_label.config(text=progress_text))

                    self.root.after(0, lambda: update_progress("Загрузка данных..."))

                    success = self.ml_system.train_model()

                    if success:
                        self.root.after(0, lambda: update_progress("Обучение завершено!"))
                        self.root.after(0, self.logger.info("Модель успешно обучена"))
                        self.root.after(1000, dialog.destroy)
                        self.root.after(1000, lambda: messagebox.showinfo("Обучение", "Модель успешно обучена"))
                    else:
                        self.root.after(0, lambda: update_progress("Ошибка обучения!"))
                        self.root.after(2000, dialog.destroy)
                        self.root.after(2000, lambda: messagebox.showerror("Ошибка", "Не удалось обучить модель"))

                except Exception as train_task_error:  # pylint: disable=broad-except
                    self.root.after(0, self.logger.error(f"Ошибка обучения: {train_task_error}"))
                    self.root.after(0, lambda: progress_label.config(text=f"Ошибка: {str(train_task_error)[:30]}"))
                    self.root.after(3000, dialog.destroy)

            # Запуск в отдельном потоке
            threading.Thread(target=train_task, daemon=True).start()

        except tk.TclError as dialog_error:
            self.logger.error(f"Ошибка открытия диалога: {dialog_error}")

    def collect_data_dialog(self):
        """Диалог сбора данных"""
        try:
            if not self.is_camera_connected:
                messagebox.showwarning("Предупреждение", "Камера не подключена")
                return

            dialog = tk.Toplevel(self.root)
            dialog.title("Сбор данных")
            dialog.geometry("300x300")
            dialog.transient(self.root)
            dialog.grab_set()

            ttk.Label(dialog, text="Сбор данных для обучения", font=('Arial', 12, 'bold')).pack(pady=10)

            # Выбор класса
            ttk.Label(dialog, text="Класс:").pack(pady=5)
            class_var = tk.StringVar(value='good')
            ttk.Radiobutton(dialog, text="Годный", variable=class_var, value='good').pack()
            ttk.Radiobutton(dialog, text="Брак", variable=class_var, value='bad').pack()

            # Количество изображений
            ttk.Label(dialog, text="Количество:").pack(pady=5)
            count_var = tk.StringVar(value='50')
            count_entry = ttk.Entry(dialog, textvariable=count_var, width=10)
            count_entry.pack()

            progress_label = ttk.Label(dialog, text="Готово")
            progress_label.pack(pady=10)

            def collect_task():
                try:
                    class_name = class_var.get()

                    # Валидация ввода
                    try:
                        image_count = int(count_var.get())
                        if image_count <= 0 or image_count > 1000:
                            raise ValueError
                    except ValueError:
                        self.root.after(0, lambda: messagebox.showerror("Ошибка", "Некорректное количество (1-1000)"))
                        self.root.after(0, dialog.destroy)
                        return

                    # Создаем директорию
                    class_dir = os.path.join(Config.TRAIN_DATA_DIR, class_name)
                    os.makedirs(class_dir, exist_ok=True)

                    # Останавливаем обработку на время сбора
                    was_processing = self.is_processing
                    if was_processing:
                        self.root.after(0, self.toggle_processing)

                    collected_count = 0
                    for img_index in range(image_count):
                        # Проверка отмены
                        if not dialog.winfo_exists():
                            break

                        def update_progress(current_index, total_count):
                            if dialog.winfo_exists():
                                progress_label.config(text=f"Сбор {current_index + 1}/{total_count}...")

                        self.root.after(0, lambda idx=img_index, cnt=image_count: update_progress(idx, cnt))

                        frame = self.camera.capture_frame()
                        if frame is not None:
                            timestamp = datetime.now().strftime("%H%M%S_%f")[:-3]
                            filename = f"{class_name}_{timestamp}.jpg"
                            filepath = os.path.join(class_dir, filename)

                            cv2.imwrite(filepath, frame)
                            collected_count += 1

                        time.sleep(0.2)  # Задержка между кадрами

                    # Восстанавливаем состояние обработки
                    if was_processing and dialog.winfo_exists():
                        self.root.after(0, self.toggle_processing)

                    if dialog.winfo_exists():
                        def final_update(collected, total):
                            progress_label.config(text=f"Собрано: {collected}/{total}")
                            self.logger.info(f"Собрано {collected} изображений класса '{class_name}'")
                            dialog.after(2000, lambda d=dialog: d.destroy())  # type: ignore
                            messagebox.showinfo("Сбор данных", f"Собрано {collected} изображений")

                        self.root.after(0, lambda: final_update(collected_count, image_count))

                except Exception as collect_task_error:  # pylint: disable=broad-except
                    self.root.after(0, self.logger.error(f"Ошибка сбора данных: {collect_task_error}"))
                    if dialog.winfo_exists():
                        self.root.after(0, lambda: progress_label.config(
                            text=f"Ошибка: {str(collect_task_error)[:30]}"))
                        self.root.after(3000, dialog.destroy)

            ttk.Button(dialog, text="Начать сбор",
                       command=lambda: threading.Thread(target=collect_task, daemon=True).start(),
                       width=15).pack(pady=10)

            ttk.Button(dialog, text="Отмена", command=dialog.destroy, width=15).pack(pady=5)

        except tk.TclError as dialog_error:
            self.logger.error(f"Ошибка открытия диалога: {dialog_error}")

    def import_images(self):
        """Импорт изображений"""
        try:
            filenames = filedialog.askopenfilenames(
                title="Выберите изображения",
                filetypes=[
                    ("Изображения", "*.png;*.jpg;*.jpeg;*.bmp"),
                    ("Все файлы", "*.*")
                ]
            )

            if not filenames:
                return

            # Диалог выбора класса
            dialog = tk.Toplevel(self.root)
            dialog.title("Выбор класса")
            dialog.geometry("200x150")
            dialog.transient(self.root)
            dialog.grab_set()

            ttk.Label(dialog, text="Выберите класс:").pack(pady=20)

            class_var = tk.StringVar(value='good')
            ttk.Radiobutton(dialog, text="Годный", variable=class_var, value='good').pack()
            ttk.Radiobutton(dialog, text="Брак", variable=class_var, value='bad').pack()

            def import_selected():
                class_name = class_var.get()
                dialog.destroy()
                self._import_files(filenames, class_name)

            ttk.Button(dialog, text="Импортировать", command=import_selected).pack(pady=10)

        except tk.TclError as import_error:
            self.logger.error(f"Ошибка импорта: {import_error}")

    def _import_files(self, filenames, class_name):
        """Импорт выбранных файлов"""
        try:
            class_dir = os.path.join(Config.TRAIN_DATA_DIR, class_name)
            os.makedirs(class_dir, exist_ok=True)

            imported_count = 0
            for filename in filenames:
                try:
                    # Генерируем новое имя
                    timestamp = datetime.now().strftime("%H%M%S_%f")[:-3]
                    file_ext = os.path.splitext(filename)[1].lower()
                    new_filename = f"imported_{class_name}_{timestamp}{file_ext}"
                    new_filepath = os.path.join(class_dir, new_filename)

                    # Копируем файл
                    shutil.copy2(filename, new_filepath)
                    imported_count += 1

                except (IOError, shutil.Error) as copy_error:
                    self.logger.error(f"Ошибка копирования {filename}: {copy_error}")

            self.logger.info(f"Импортировано {imported_count} изображений класса '{class_name}'")
            messagebox.showinfo("Импорт", f"Импортировано {imported_count}/{len(filenames)} изображений")

        except (OSError, IOError) as import_files_error:
            self.logger.error(f"Ошибка импорта файлов: {import_files_error}")

    def on_closing(self):
        """Обработка закрытия приложения"""
        try:
            if messagebox.askokcancel("Выход", "Вы уверены, что хотите выйти?"):
                # Останавливаем обработку
                self.is_processing = False

                # Ждем завершения потока обработки
                if self.processing_thread and self.processing_thread.is_alive():
                    self.processing_thread.join(timeout=1.0)

                # Отключаем камеру
                self.camera.disconnect()

                # Сохраняем модель если обучена
                if self.ml_system.is_trained:
                    self.ml_system.save_model()

                # Закрываем окно
                self.root.quit()
                self.root.destroy()

        except tk.TclError:
            # Окно уже закрыто или произошла ошибка Tkinter
            pass
        except Exception as exc:  # pylint: disable=broad-except
            # Логируем другие ошибки и пытаемся закрыть
            self.logger.error(f"Ошибка при закрытии приложения: {exc}")
            try:
                if hasattr(self, 'root') and self.root:
                    self.root.quit()
                    self.root.destroy()
            except tk.TclError:
                pass
#ТОЧКА ВХОДА________________________________________________________________________________
def main():
    """Точка входа в программу"""
    print("=== ЗАПУСК ГЛАВНОЙ ФУНКЦИИ ===")

    try:
        print("Создание корневого окна Tkinter...")
        root = tk.Tk()

        # Проверяем, что окно создано
        print(f"Окно создано: {root}")
        print(f"Идентификатор окна: {root.winfo_id()}")

        # Создаем экземпляр приложения
        print("Создание MainApplication...")
        _ = MainApplication(root)  # Переменная не используется намеренно

        print("Запуск главного цикла Tkinter...")
        root.mainloop()

        print("=== ПРОГРАММА ЗАВЕРШЕНА ===")

    except Exception as main_error:  # pylint: disable=broad-except
        print(f"Критическая ошибка в main(): {main_error}")
        import traceback
        traceback.print_exc()

        # Пробуем показать окно с ошибкой
        try:
            error_root = tk.Tk()
            error_root.withdraw()  # Скрываем основное окно
            messagebox.showerror("Критическая ошибка",
                                 f"Программа завершилась с ошибкой:\n\n{str(main_error)}\n\n"
                                 f"Подробности в консоли.")
            error_root.destroy()
        except tk.TclError:
            pass


if __name__ == "__main__":
    print("=== НАЧАЛО ВЫПОЛНЕНИЯ СКРИПТА ===")
    main()