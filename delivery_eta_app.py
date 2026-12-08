#!/usr/bin/env python3
"""
Desktop-приложение для прогнозирования времени доставки (delivery-eta).
Использует две обученные модели из best_models_info.json:
    - model_best_r2.pkl  (лучшая по R²)
    - model_best_mse.pkl (лучшая по MSE)

Интерфейс: PySide6, минималистичный, сине-серые цвета.
"""

import os, sys, json, random, traceback
import numpy as np
import pandas as pd
import joblib

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QFont, QColor, QPalette
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QComboBox, QPushButton, QLineEdit, QTextEdit, QMessageBox,
    QGroupBox, QFrame, QScrollArea, QSizePolicy,
)


# ----------------------------------------------------------------------
# Конфигурация
# ----------------------------------------------------------------------
APP_DIR        = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR     = APP_DIR  # папка с .pkl и .json файлами
MODELS_INFO    = os.path.join(MODELS_DIR, 'best_models_info.json')

# Минималистичная сине-серая палитра
COLOR_BG       = '#2C3E50'   # тёмно-сине-серый фон
COLOR_PANEL    = '#34495E'   # панель
COLOR_ACCENT   = '#3498DB'   # акцентный синий
COLOR_ACCENT_HOVER = '#5DADE2'
COLOR_TEXT     = '#ECF0F1'   # почти белый текст
COLOR_TEXT_DIM = '#BDC3C7'   # приглушённый
COLOR_INPUT_BG = '#2C3E50'   # фон поля ввода
COLOR_INPUT_BORDER = '#566573'
COLOR_SUCCESS  = '#27AE60'
COLOR_ERROR    = '#E74C3C'
COLOR_HISTORY  = '#283747'

STYLE = f"""
QMainWindow, QWidget {{
    background-color: {COLOR_BG};
    color: {COLOR_TEXT};
    font-family: 'Segoe UI', 'Arial', sans-serif;
    font-size: 13px;
}}
QLabel {{
    color: {COLOR_TEXT};
    background: transparent;
}}
QLabel#title {{
    font-size: 16px;
    font-weight: bold;
    color: {COLOR_ACCENT};
}}
QLabel#section {{
    font-size: 13px;
    font-weight: bold;
    color: {COLOR_TEXT};
    padding: 4px 0;
}}
QLabel#dim {{
    color: {COLOR_TEXT_DIM};
    font-size: 12px;
}}
QComboBox {{
    background-color: {COLOR_INPUT_BG};
    color: {COLOR_TEXT};
    border: 1px solid {COLOR_INPUT_BORDER};
    border-radius: 4px;
    padding: 6px 10px;
    min-height: 22px;
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
}}
QComboBox QAbstractItemView {{
    background-color: {COLOR_INPUT_BG};
    color: {COLOR_TEXT};
    selection-background-color: {COLOR_ACCENT};
    border: 1px solid {COLOR_INPUT_BORDER};
}}
QLineEdit {{
    background-color: {COLOR_INPUT_BG};
    color: {COLOR_TEXT};
    border: 1px solid {COLOR_INPUT_BORDER};
    border-radius: 4px;
    padding: 6px 10px;
    font-family: 'Consolas', 'Courier New', monospace;
}}
QLineEdit:focus {{
    border: 1px solid {COLOR_ACCENT};
}}
QPushButton {{
    background-color: {COLOR_ACCENT};
    color: white;
    border: none;
    border-radius: 4px;
    padding: 8px 16px;
    font-weight: bold;
}}
QPushButton:hover {{
    background-color: {COLOR_ACCENT_HOVER};
}}
QPushButton:pressed {{
    background-color: #2980B9;
}}
QPushButton#secondary {{
    background-color: {COLOR_PANEL};
    border: 1px solid {COLOR_INPUT_BORDER};
}}
QPushButton#secondary:hover {{
    background-color: #465668;
}}
QPushButton#danger {{
    background-color: {COLOR_ERROR};
}}
QPushButton#danger:hover {{
    background-color: #C0392B;
}}
QTextEdit {{
    background-color: {COLOR_HISTORY};
    color: {COLOR_TEXT};
    border: 1px solid {COLOR_INPUT_BORDER};
    border-radius: 4px;
    padding: 6px;
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 12px;
}}
QGroupBox {{
    background-color: {COLOR_PANEL};
    border: 1px solid {COLOR_INPUT_BORDER};
    border-radius: 6px;
    margin-top: 12px;
    padding-top: 12px;
    color: {COLOR_TEXT};
    font-weight: bold;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    color: {COLOR_ACCENT};
}}
QScrollArea {{
    background: transparent;
    border: none;
}}
QScrollBar:vertical {{
    background: {COLOR_HISTORY};
    width: 10px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {COLOR_INPUT_BORDER};
    min-height: 20px;
    border-radius: 5px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
"""


# ----------------------------------------------------------------------
# Загрузчик моделей
# ----------------------------------------------------------------------
class ModelRegistry:
    """Загружает метаданные и .pkl модели при запуске приложения."""

    def __init__(self, json_path: str):
        self.json_path = json_path
        self.info = None
        self.models = {}  # label -> {'bundle': ..., 'meta': ...}
        self.load()

    def load(self):
        if not os.path.exists(self.json_path):
            raise FileNotFoundError(
                f'Не найден файл {self.json_path}. '
                f'Поместите best_models_info.json и .pkl файлы в папку приложения.')
        with open(self.json_path, 'r', encoding='utf-8') as f:
            self.info = json.load(f)
        for m in self.info['models']:
            label = m['label']
            pkl_path = os.path.join(MODELS_DIR, m['model_file'])
            if not os.path.exists(pkl_path):
                raise FileNotFoundError(f'Не найден файл модели: {pkl_path}')
            bundle = joblib.load(pkl_path)
            self.models[label] = {'bundle': bundle, 'meta': m}

    def labels(self):
        return list(self.models.keys())

    def get(self, label):
        return self.models[label]

    def display_name(self, label):
        m = self.models[label]['meta']
        return f"{label}  —  {m['selector']['name']} + {m['tester']['name']}  ({m['n_features']} признаков)"


# ----------------------------------------------------------------------
# Главное окно
# ----------------------------------------------------------------------
class MainWindow(QMainWindow):
    MAX_HISTORY = 5

    def __init__(self, registry: ModelRegistry):
        super().__init__()
        self.registry = registry
        self.history = []  # список строк истории
        self.current_label = None

        self.setWindowTitle('Прогнозирование времени доставки — delivery-eta')
        self.setMinimumSize(QSize(720, 720))
        self.resize(720, 760)

        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(10)

        # --- Заголовок ---
        title = QLabel('Прогнозирование времени доставки')
        title.setObjectName('title')
        title.setAlignment(Qt.AlignCenter)
        outer.addWidget(title)

        subtitle = QLabel('Выберите модель и введите значения признаков для прогноза')
        subtitle.setObjectName('dim')
        subtitle.setAlignment(Qt.AlignCenter)
        outer.addWidget(subtitle)

        # --- Выбор модели ---
        model_box = QGroupBox('Модель')
        model_layout = QVBoxLayout(model_box)
        model_layout.setSpacing(8)

        self.combo_models = QComboBox()
        for label in registry.labels():
            self.combo_models.addItem(registry.display_name(label), userData=label)
        # По умолчанию — первая модель
        self.combo_models.setCurrentIndex(0)
        self.current_label = registry.labels()[0]
        self.combo_models.currentIndexChanged.connect(self.on_model_changed)
        model_layout.addWidget(self.combo_models)

        # Описание модели
        self.model_info_label = QLabel()
        self.model_info_label.setObjectName('dim')
        self.model_info_label.setWordWrap(True)
        self.model_info_label.setTextFormat(Qt.RichText)
        model_layout.addWidget(self.model_info_label)

        outer.addWidget(model_box)

        # --- Ввод данных ---
        input_box = QGroupBox('Ввод признаков')
        input_layout = QVBoxLayout(input_box)
        input_layout.setSpacing(8)

        hint = QLabel(f'Введите значения признаков через запятую или пробел. '
                      f'Порядок — как в описании модели.')
        hint.setObjectName('dim')
        hint.setWordWrap(True)
        input_layout.addWidget(hint)

        self.input_field = QLineEdit()
        self.input_field.setPlaceholderText('Например: 0.05, -1.2, 2.3, ...')
        input_layout.addWidget(self.input_field)

        # Кнопки примеров + запуск
        btn_row1 = QHBoxLayout()
        btn_row1.setSpacing(6)
        self.btn_sample_mean = QPushButton('Загрузить средние')
        self.btn_sample_mean.setObjectName('secondary')
        self.btn_sample_mean.clicked.connect(self.fill_mean)
        btn_row1.addWidget(self.btn_sample_mean)

        self.btn_sample_median = QPushButton('Загрузить медианы')
        self.btn_sample_median.setObjectName('secondary')
        self.btn_sample_median.clicked.connect(self.fill_median)
        btn_row1.addWidget(self.btn_sample_median)

        self.btn_sample_random = QPushButton('Случайные значения')
        self.btn_sample_random.setObjectName('secondary')
        self.btn_sample_random.clicked.connect(self.fill_random)
        btn_row1.addWidget(self.btn_sample_random)

        self.btn_sample_zeros = QPushButton('Нули')
        self.btn_sample_zeros.setObjectName('secondary')
        self.btn_sample_zeros.clicked.connect(self.fill_zeros)
        btn_row1.addWidget(self.btn_sample_zeros)

        input_layout.addLayout(btn_row1)

        btn_row2 = QHBoxLayout()
        btn_row2.setSpacing(6)
        self.btn_predict = QPushButton('▶ Запустить прогноз')
        self.btn_predict.setMinimumHeight(36)
        self.btn_predict.clicked.connect(self.on_predict)
        btn_row2.addWidget(self.btn_predict, 1)

        self.btn_clear = QPushButton('Очистить')
        self.btn_clear.setObjectName('secondary')
        self.btn_clear.clicked.connect(self.input_field.clear)
        btn_row2.addWidget(self.btn_clear)

        input_layout.addLayout(btn_row2)

        # Поле вывода результата
        self.output_field = QLineEdit()
        self.output_field.setReadOnly(True)
        self.output_field.setPlaceholderText('Здесь появится результат прогноза')
        self.output_field.setMinimumHeight(36)
        input_layout.addWidget(self.output_field)

        outer.addWidget(input_box)

        # --- История предсказаний ---
        history_box = QGroupBox('История предсказаний (последние 5)')
        history_layout = QVBoxLayout(history_box)
        self.history_view = QTextEdit()
        self.history_view.setReadOnly(True)
        self.history_view.setMinimumHeight(120)
        self.history_view.setPlaceholderText('История пуста. Сделайте первый прогноз.')
        history_layout.addWidget(self.history_view)
        outer.addWidget(history_box)

        # --- Нижние кнопки ---
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(8)
        self.btn_features = QPushButton('📋 Список признаков модели')
        self.btn_features.setObjectName('secondary')
        self.btn_features.setMinimumHeight(36)
        self.btn_features.clicked.connect(self.show_features_dialog)
        bottom_row.addWidget(self.btn_features, 1)

        self.btn_exit = QPushButton('✕ Закрыть приложение')
        self.btn_exit.setObjectName('danger')
        self.btn_exit.setMinimumHeight(36)
        self.btn_exit.clicked.connect(self.close)
        bottom_row.addWidget(self.btn_exit, 1)

        outer.addLayout(bottom_row)

        # Первичная отрисовка описания модели
        self._update_model_info()

    # ---------- Обработчики ----------
    def on_model_changed(self, idx: int):
        label = self.combo_models.itemData(idx)
        if not label:
            return
        self.current_label = label
        self.input_field.clear()
        self.output_field.clear()
        self._update_model_info()

    def _update_model_info(self):
        meta = self.registry.get(self.current_label)['meta']
        sel = meta['selector']
        tst = meta['tester']
        m = meta['metrics_on_test']
        html = (
            f"<b>Алгоритм отбора:</b> {sel['name']}<br>"
            f"<b>Гиперпараметры отбора:</b> {sel['hyperparameters']}<br>"
            f"<b>Модель-тестировщик:</b> {tst['name']}<br>"
            f"<b>Гиперпараметры модели:</b> {tst['hyperparameters']}<br>"
            f"<b>Целевая переменная:</b> {self.registry.info.get('target', 'delivery_eta_minutes')} "
            f"(преобразование: {tst.get('target_transform', 'log1p')})<br>"
            f"<b>Отобрано признаков:</b> {meta['n_features']}<br>"
            f"<b>Качество на тесте:</b> R²={m['r2']:.4f}, MSE={m['mse']:.4f}, "
            f"RMSE={m['rmse']:.4f}, MAE={m['mae']:.4f}"
        )
        self.model_info_label.setText(html)

    # ---------- Заполнение поля ввода примерами ----------
    def _fill_with(self, kind: str):
        meta = self.registry.get(self.current_label)['meta']
        feats = meta['features']
        stats = meta['feature_statistics']
        if kind == 'mean':
            vals = [stats[f]['mean'] for f in feats]
        elif kind == 'median':
            vals = [stats[f]['median'] for f in feats]
        elif kind == 'zeros':
            vals = [0.0 for _ in feats]
        elif kind == 'random':
            vals = []
            for f in feats:
                s = stats[f]
                # Случайное значение в диапазоне [min, max],偏向 медиане
                lo, hi = s['min'], s['max']
                vals.append(random.uniform(lo, hi))
        else:
            return
        # Форматируем с 4 знаками
        text = ', '.join(f'{v:.4f}' for v in vals)
        self.input_field.setText(text)

    def fill_mean(self):    self._fill_with('mean')
    def fill_median(self):  self._fill_with('median')
    def fill_random(self):  self._fill_with('random')
    def fill_zeros(self):   self._fill_with('zeros')

    # ---------- Прогноз ----------
    def on_predict(self):
        try:
            meta = self.registry.get(self.current_label)['meta']
            bundle = self.registry.get(self.current_label)['bundle']
            feats = meta['features']
            n_expected = len(feats)

            # 1. Парсинг ввода
            text = self.input_field.text().strip()
            if not text:
                raise ValueError('Поле ввода пустое. Введите значения признаков '
                                 'или используйте кнопку загрузки примера.')

            # Допускаем запятую, точку с запятой, пробел, таб как разделители
            import re
            tokens = re.split(r'[,\s;]+', text)
            tokens = [t for t in tokens if t]
            if len(tokens) != n_expected:
                raise ValueError(
                    f'Ожидалось {n_expected} значений, получено {len(tokens)}. '
                    f'Количество признаков не совпадает с выбранной моделью.'
                )

            # 2. Преобразование в числа
            values = []
            for i, t in enumerate(tokens):
                try:
                    values.append(float(t))
                except ValueError:
                    raise ValueError(
                        f'Не удалось распознать число в позиции {i+1}: "{t}". '
                        f'Используйте точку как десятичный разделитель.'
                    )

            # 3. Проверка на NaN / Inf
            for i, v in enumerate(values):
                if not np.isfinite(v):
                    raise ValueError(
                        f'Значение в позиции {i+1} не является конечным числом: {v}.')

            # 4. Формирование DataFrame
            X = pd.DataFrame([values], columns=feats)

            # 5. Предсказание
            model = bundle['model']
            scaler = bundle['scaler']
            tester = bundle['tester']
            if tester == 'knn' and scaler is not None:
                X_in = scaler.transform(X)
            else:
                X_in = X
            # GB и Ridge обучались на log1p(target), поэтому inverse = expm1
            pred_log = model.predict(X_in)
            pred = float(np.expm1(pred_log[0]))
            pred = max(0.0, pred)  # обрезаем отрицательные

            # 6. Вывод
            self.output_field.setText(f'{pred:.2f} минут')
            self.output_field.setStyleSheet(
                f'color: {COLOR_SUCCESS}; font-weight: bold; font-size: 14px;'
            )

            # 7. Добавление в историю
            self._add_history(values, pred)

        except ValueError as e:
            self._show_error('Ошибка ввода', str(e))
            self.output_field.setText('Ошибка: прогноз не выполнен')
            self.output_field.setStyleSheet(f'color: {COLOR_ERROR};')
        except Exception as e:
            tb = traceback.format_exc()
            self._show_error('Непредвиденная ошибка',
                             f'{type(e).__name__}: {e}\n\n{tb}')
            self.output_field.setText('Ошибка: прогноз не выполнен')
            self.output_field.setStyleSheet(f'color: {COLOR_ERROR};')

    def _add_history(self, values, pred):
        meta = self.registry.get(self.current_label)['meta']
        label = self.current_label
        n = len(values)
        # Краткая строка: модель, время, первые 3 значения + результат
        import time
        ts = time.strftime('%H:%M:%S')
        first3 = ', '.join(f'{v:.2f}' for v in values[:3])
        more = ', ...' if n > 3 else ''
        line = f'[{ts}] {label} | n={n} | {first3}{more} → {pred:.2f} мин'
        self.history.append(line)
        # Оставляем только последние 5
        self.history = self.history[-self.MAX_HISTORY:]
        self.history_view.setPlainText('\n'.join(self.history))

    # ---------- Диалог с признаками ----------
    def show_features_dialog(self):
        meta = self.registry.get(self.current_label)['meta']
        feats = meta['features']
        stats = meta['feature_statistics']

        dlg = QMessageBox(self)
        dlg.setWindowTitle(f'Признаки модели — {self.current_label}')
        dlg.setIcon(QMessageBox.Information)

        lines = [f'Модель: {self.current_label}']
        lines.append(f'Всего признаков: {len(feats)}')
        lines.append(f'Целевая: {meta["tester"].get("target_transform", "log1p")}(delivery_eta_minutes)')
        lines.append('')
        lines.append(f'{"№":>3}  {"Признак":<15}  {"min":>10}  {"mean":>10}  '
                     f'{"max":>10}  {"median":>10}  {"std":>10}')
        lines.append('-' * 80)
        for i, f in enumerate(feats, 1):
            s = stats[f]
            lines.append(
                f'{i:>3}  {f:<15}  {s["min"]:>10.4f}  {s["mean"]:>10.4f}  '
                f'{s["max"]:>10.4f}  {s["median"]:>10.4f}  {s["std"]:>10.4f}'
            )

        dlg.setText('\n'.join(lines))
        # Чтобы текст не сжимался, делаем крупный диалог
        dlg.resize(900, 600)
        # Используем detail для полной таблицы
        dlg.setDetailedText('\n'.join(lines))
        # А в основном тексте — краткое сообщение
        dlg.setText(f'Модель {self.current_label} использует {len(feats)} признаков.\n'
                    f'Нажмите "Show Details..." для просмотра полной таблицы '
                    f'с min / mean / max / median / std по каждому признаку.')
        dlg.exec()

    # ---------- Всплывающие ошибки ----------
    def _show_error(self, title: str, message: str):
        QMessageBox.critical(self, title, message)


# ----------------------------------------------------------------------
# Точка входа
# ----------------------------------------------------------------------
def main():
    # Загрузка моделей
    try:
        registry = ModelRegistry(MODELS_INFO)
    except Exception as e:
        # Если модели не загрузились — показываем ошибку в консоль и выходим
        print(f'Ошибка загрузки моделей: {e}', file=sys.stderr)
        sys.exit(1)

    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    app.setApplicationName('Delivery ETA Predictor')

    window = MainWindow(registry)
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
