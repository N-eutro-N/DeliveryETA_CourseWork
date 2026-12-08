import os, sys, json, random, re, logging, traceback, time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import joblib
from telegram import (
    Update, InlineKeyboardButton, InlineKeyboardMarkup, ReplyKeyboardMarkup,
    ReplyKeyboardRemove,
)
from telegram.constants import ParseMode, ChatAction
from telegram.ext import (
    Application, CommandHandler, MessageHandler, CallbackQueryHandler,
    ContextTypes, filters,
)

APP_DIR     = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = APP_DIR
MODELS_INFO = os.path.join(MODELS_DIR, 'best_models_info.json')

BOT_TOKEN   = "8179951177:AAE9it9lAe_QHWFrLeNlOPrdrQcpnWyt7yU"

MAX_HISTORY = 5

logging.basicConfig(
    format='%(asctime)s — %(name)s — %(levelname)s — %(message)s',
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

class ModelRegistry:
    def __init__(self, json_path: str):
        self.json_path = json_path
        self.info = None
        self.models = {}
        self.load()

    def load(self):
        if not os.path.exists(self.json_path):
            raise FileNotFoundError(
                f'Не найден {self.json_path}. Поместите best_models_info.json '
                f'и .pkl файлы в папку со скриптом бота.')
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


# ----------------------------------------------------------------------
# Хранилище состояния пользователей
# ----------------------------------------------------------------------
user_state: Dict[int, Dict] = {}  


def get_state(user_id: int) -> Dict:
    if user_id not in user_state:
        user_state[user_id] = {
            'label': registry.labels()[0] if registry.labels() else None,
            'history': [],
        }
    return user_state[user_id]


# ----------------------------------------------------------------------
# Формирование текста с информацией о модели
# ----------------------------------------------------------------------
def format_model_info(meta: dict) -> str:
    sel = meta['selector']
    tst = meta['tester']
    m = meta['metrics_on_test']
    return (
        f"*Информация о модели*\n\n"
        f"*Алгоритм отбора:* {sel['name']}\n"
        f"*HP отбора:* `{sel['hyperparameters']}`\n\n"
        f"*Модель:* {tst['name']}\n"
        f"*HP модели:* `{tst['hyperparameters']}`\n"
        f"*Преобразование target:* `{tst.get('target_transform', 'log1p')}`\n\n"
        f"*Признаков отобрано:* {meta['n_features']}\n\n"
        f"*Качество на тесте:*\n"
        f"   R² = `{m['r2']:.4f}`\n"
        f"   MSE = `{m['mse']:.4f}`\n"
        f"   RMSE = `{m['rmse']:.4f}`\n"
        f"   MAE = `{m['mae']:.4f}`"
    )


def format_features_list(meta: dict) -> str:
    feats = meta['features']
    stats = meta['feature_statistics']
    lines = [
        f"*Признаки модели* `{meta['label']}`\n",
        f"Всего: *{len(feats)}*",
        f"Целевая: `{meta['tester'].get('target_transform', 'log1p')}(delivery_eta_minutes)`\n",
        "```\n",
        f"{'№':>3}  {'Признак':<14}  {'min':>8}  {'mean':>8}  {'max':>8}  {'median':>8}  {'std':>8}",
        '-' * 78,
    ]
    for i, f in enumerate(feats, 1):
        s = stats[f]
        lines.append(
            f'{i:>3}  {f:<14}  {s["min"]:>8.3f}  {s["mean"]:>8.3f}  '
            f'{s["max"]:>8.3f}  {s["median"]:>8.3f}  {s["std"]:>8.3f}'
        )
    lines.append('```')
    # Защита от лимита Telegram в 4096 символов
    text = '\n'.join(lines)
    if len(text) > 4000:
        # Если слишком длинно — обрезаем, показываем первые 30 + последние 5
        head = '\n'.join(lines[:5 + 30])
        tail_lines = ['... (обрезано) ...'] + lines[-7:]
        tail = '\n'.join(tail_lines)
        text = head + '\n...\n' + tail
    return text


# ----------------------------------------------------------------------
# Парсинг и предсказание
# ----------------------------------------------------------------------
def parse_input(text: str, n_expected: int) -> List[float]:
    """Парсит строку с числами, разделёнными запятыми/пробелами/;"""
    if not text or not text.strip():
        raise ValueError('Пустой ввод. Введите значения или используйте /mean, /median, /random, /zeros.')
    tokens = re.split(r'[,\s;]+', text.strip())
    tokens = [t for t in tokens if t]
    if len(tokens) != n_expected:
        raise ValueError(
            f'Ожидалось {n_expected} значений, получено {len(tokens)}. '
            f'Количество признаков не совпадает с моделью.')
    values = []
    for i, t in enumerate(tokens):
        try:
            v = float(t)
        except ValueError:
            raise ValueError(
                f'Не удалось распознать число в позиции {i+1}: "{t}". '
                f'Используйте точку как десятичный разделитель.')
        if not np.isfinite(v):
            raise ValueError(f'Значение в позиции {i+1} не является конечным числом: {v}.')
        values.append(v)
    return values


def predict_values(label: str, values: List[float]) -> float:
    bundle = registry.get(label)['bundle']
    meta = registry.get(label)['meta']
    feats = meta['features']
    X = pd.DataFrame([values], columns=feats)
    model = bundle['model']
    scaler = bundle['scaler']
    tester = bundle['tester']
    if tester == 'knn' and scaler is not None:
        X_in = scaler.transform(X)
    else:
        X_in = X
    pred_log = model.predict(X_in)
    pred = float(np.expm1(pred_log[0]))
    return max(0.0, pred)


def fill_example(label: str, kind: str) -> List[float]:
    meta = registry.get(label)['meta']
    feats = meta['features']
    stats = meta['feature_statistics']
    if kind == 'mean':
        return [stats[f]['mean'] for f in feats]
    elif kind == 'median':
        return [stats[f]['median'] for f in feats]
    elif kind == 'zeros':
        return [0.0 for _ in feats]
    elif kind == 'random':
        return [random.uniform(stats[f]['min'], stats[f]['max']) for f in feats]
    raise ValueError(f'Unknown kind: {kind}')


def add_history(user_id: int, label: str, n: int, first_vals: List[float], pred: float):
    state = get_state(user_id)
    ts = time.strftime('%H:%M:%S')
    first3 = ', '.join(f'{v:.2f}' for v in first_vals[:3])
    more = ', ...' if n > 3 else ''
    line = f'[{ts}] {label} | n={n} | {first3}{more} → *{pred:.2f} мин*'
    state['history'].append(line)
    state['history'] = state['history'][-MAX_HISTORY:]


# ----------------------------------------------------------------------
# Клавиатуры
# ----------------------------------------------------------------------
def model_keyboard() -> InlineKeyboardMarkup:
    buttons = []
    for label in registry.labels():
        meta = registry.get(label)['meta']
        text = f'{label} ({meta["selector"]["name"]}, {meta["n_features"]} признаков)'
        buttons.append([InlineKeyboardButton(text, callback_data=f'model:{label}')])
    return InlineKeyboardMarkup(buttons)


def main_menu_keyboard() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        [
            ['/info', '/features', '/model'],
            ['/mean', '/median', '/random', '/zeros'],
            ['/history', '/help'],
        ],
        resize_keyboard=True,
    )


# ----------------------------------------------------------------------
# Обработчики команд
# ----------------------------------------------------------------------
async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    state = get_state(user_id)
    text = (
        f"*Привет, {update.effective_user.first_name}!*\n\n"
        f"Я бот для прогнозирования времени доставки (delivery-eta).\n\n"
        f"Текущая модель: *{state['label']}*\n\n"
        f"Что я умею:\n"
        f"• /model — выбрать модель\n"
        f"• /info — параметры текущей модели\n"
        f"• /features — список всех признаков со статистиками\n"
        f"• /mean, /median, /random, /zeros — заполнить примерами и прогнозировать\n"
        f"• Просто отправьте числа через запятую — получите прогноз\n"
        f"• /history — последние 5 прогнозов\n"
        f"• /help — полный список команд"
    )
    await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN,
                                     reply_markup=main_menu_keyboard())


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (
        "*Список команд:*\n\n"
        "*Управление моделью:*\n"
        "/start — приветствие\n"
        "/model — сменить модель\n"
        "/info — информация о текущей модели\n"
        "/features — список всех признаков с min/mean/max/median/std\n\n"
        "*Прогноз:*\n"
        "/mean — прогноз на средних значениях\n"
        "/median — прогноз на медианах\n"
        "/random — случайные значения + прогноз\n"
        "/zeros — все нули + прогноз\n"
        "Или просто отправьте числа через запятую/пробел\n\n"
        "*История:*\n"
        "/history — последние 5 прогнозов\n"
    )
    await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN,
                                     reply_markup=main_menu_keyboard())


async def cmd_model(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = "Выберите модель:"
    await update.message.reply_text(text, reply_markup=model_keyboard())


async def cmd_info(update: Update, context: ContextTypes.DEFAULT_TYPE):
    state = get_state(update.effective_user.id)
    meta = registry.get(state['label'])['meta']
    text = format_model_info(meta)
    await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN,
                                     reply_markup=main_menu_keyboard())


async def cmd_features(update: Update, context: ContextTypes.DEFAULT_TYPE):
    state = get_state(update.effective_user.id)
    meta = registry.get(state['label'])['meta']
    text = format_features_list(meta)
    if len(text) <= 4096:
        await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN)
    else:
        chunks = []
        cur = ''
        for line in text.split('\n'):
            if len(cur) + len(line) + 1 > 4000:
                chunks.append(cur)
                cur = line
            else:
                cur = cur + '\n' + line if cur else line
        if cur:
            chunks.append(cur)
        for chunk in chunks:
            await update.message.reply_text(chunk, parse_mode=ParseMode.MARKDOWN)


async def cmd_history(update: Update, context: ContextTypes.DEFAULT_TYPE):
    state = get_state(update.effective_user.id)
    if not state['history']:
        await update.message.reply_text('История пуста. Сделайте первый прогноз.',
                                         reply_markup=main_menu_keyboard())
        return
    text = '*Последние прогнозы:*\n\n' + '\n'.join(state['history'])
    await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN,
                                     reply_markup=main_menu_keyboard())


async def cmd_predict_example(update: Update, context: ContextTypes.DEFAULT_TYPE, kind: str):
    """Общая функция для /mean /median /random /zeros"""
    user_id = update.effective_user.id
    state = get_state(user_id)
    label = state['label']
    try:
        values = fill_example(label, kind)
        await context.bot.send_chat_action(chat_id=update.effective_chat.id,
                                            action=ChatAction.TYPING)
        pred = predict_values(label, values)
        n = len(values)
        kind_names = {'mean': 'средние', 'median': 'медианы',
                      'random': 'случайные', 'zeros': 'нули'}
        text = (
            f"*Прогноз готов*\n\n"
            f"Модель: `{label}`\n"
            f"Режим: {kind_names.get(kind, kind)}\n"
            f"Признаков: {n}\n\n"
            f"*Прогноз: {pred:.2f} минут*"
        )
        await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN)
        add_history(user_id, label, n, values, pred)
    except Exception as e:
        await update.message.reply_text(
            f"Ошибка: {type(e).__name__}: {e}",
            reply_markup=main_menu_keyboard())


async def cmd_mean(update: Update, context):    await cmd_predict_example(update, context, 'mean')
async def cmd_median(update: Update, context):  await cmd_predict_example(update, context, 'median')
async def cmd_random(update: Update, context):  await cmd_predict_example(update, context, 'random')
async def cmd_zeros(update: Update, context):   await cmd_predict_example(update, context, 'zeros')


# ----------------------------------------------------------------------
# Обработчик inline-кнопок (выбор модели)
# ----------------------------------------------------------------------
async def on_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    data = query.data
    if data.startswith('model:'):
        label = data.split(':', 1)[1]
        if label not in registry.models:
            await query.edit_message_text(f'Неизвестная модель: {label}')
            return
        state = get_state(query.from_user.id)
        state['label'] = label
        meta = registry.get(label)['meta']
        text = (
            f"Модель изменена на *{label}*\n\n"
            f"{format_model_info(meta)}"
        )
        await query.edit_message_text(text, parse_mode=ParseMode.MARKDOWN,
                                       reply_markup=None)


# ----------------------------------------------------------------------
# Обработчик текстовых сообщений 
# ----------------------------------------------------------------------
async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    state = get_state(user_id)
    label = state['label']
    meta = registry.get(label)['meta']
    n_expected = meta['n_features']
    text = update.message.text

    if text.startswith('/'):
        return

    try:
        values = parse_input(text, n_expected)
        await context.bot.send_chat_action(chat_id=update.effective_chat.id,
                                            action=ChatAction.TYPING)
        pred = predict_values(label, values)
        n = len(values)
        reply = (
            f"*Прогноз готов*\n\n"
            f"Модель: `{label}`\n"
            f"Признаков: {n}\n\n"
            f"*Прогноз: {pred:.2f} минут*"
        )
        await update.message.reply_text(reply, parse_mode=ParseMode.MARKDOWN)
        add_history(user_id, label, n, values, pred)
    except ValueError as e:
        await update.message.reply_text(f"*Ошибка ввода:*\n{e}",
                                         parse_mode=ParseMode.MARKDOWN,
                                         reply_markup=main_menu_keyboard())
    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f'Prediction error: {tb}')
        # Отправляем только краткое сообщение пользователю
        await update.message.reply_text(
            f"*Внутренняя ошибка:*\n`{type(e).__name__}: {e}`",
            parse_mode=ParseMode.MARKDOWN,
            reply_markup=main_menu_keyboard())


# ----------------------------------------------------------------------
# Обработка ошибок
# ----------------------------------------------------------------------
async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE):
    logger.error(f'Exception: {context.error}', exc_info=context.error)
    if isinstance(update, Update) and update.effective_chat:
        try:
            await context.bot.send_message(
                chat_id=update.effective_chat.id,
                text='Произошла непредвиденная ошибка. Попробуйте ещё раз.',
            )
        except Exception:
            pass


# ----------------------------------------------------------------------
# Глобальный реестр (инициализируется при запуске)
# ----------------------------------------------------------------------
registry: ModelRegistry = None


def main():
    global registry
    if not BOT_TOKEN:
        sys.exit(1)

    print('Загрузка моделей ...')
    registry = ModelRegistry(MODELS_INFO)
    print(f'Загружено моделей: {len(registry.labels())}')
    for label in registry.labels():
        meta = registry.get(label)['meta']
        print(f'  - {label}: {meta["selector"]["name"]} + {meta["tester"]["name"]} '
              f'({meta["n_features"]} признаков)')

    print(f'\nЗапуск бота ...')
    app = Application.builder().token(BOT_TOKEN).build()

    # Команды
    app.add_handler(CommandHandler('start',  cmd_start))
    app.add_handler(CommandHandler('help',   cmd_help))
    app.add_handler(CommandHandler('model',  cmd_model))
    app.add_handler(CommandHandler('info',   cmd_info))
    app.add_handler(CommandHandler('features', cmd_features))
    app.add_handler(CommandHandler('history', cmd_history))
    app.add_handler(CommandHandler('mean',    cmd_mean))
    app.add_handler(CommandHandler('median',  cmd_median))
    app.add_handler(CommandHandler('random',  cmd_random))
    app.add_handler(CommandHandler('zeros',   cmd_zeros))

    # Inline-кнопки
    app.add_handler(CallbackQueryHandler(on_callback))

    # Текстовые сообщения (ввод значений)
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))

    # Ошибки
    app.add_error_handler(on_error)

    # Запуск
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == '__main__':
    main()
