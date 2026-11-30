"""Crypto Futures Analyzer — анализ фьючерсного рынка без автоторговли.

Что делает программа:
  1. берёт свечи с биржи (Bybit или Binance, бессрочные фьючерсы USDT) через ccxt;
  2. считает EMA 20/50, ATR, RSI и MACD;
  3. находит фракталы — локальные максимумы и минимумы (индикатор Fractals);
  4. строит по фракталам структуру рынка (HH/HL или LH/LL);
  5. кластеризует уровни поддержки и сопротивления;
  6. находит незакрытые FVG (имбалансы) и замеряет, насколько они заполнены;
  7. определяет BOS — слом структуры по закрытию свечи;
  8. оценивает вероятные направления движения по истории похожих ситуаций;
  9. собирает кандидатов на вход (зона, стоп, TP1, TP2, RR) и проверяет их
     локальным валидатором;
 10. по желанию отправляет кандидатов нейросети (ключ в файле .env);
 11. рисует свечи, уровни, FVG, BOS, стакан, веер направлений и план сделки.

Все расстояния (стоп, фильтр FVG, близость цены) считаются в ATR, поэтому
одинаковые настройки работают и для BTC, и для DOGE.

Запуск: двойной клик по START.bat или `streamlit run app.py`.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from datetime import datetime, timedelta
from datetime import time as dtime
from io import BytesIO
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests
from plotly.subplots import make_subplots

import ccxt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# =====================================================================
# ОСНОВНЫЕ НАСТРОЙКИ
# =====================================================================

REFRESH_SECONDS = 10  # как часто обновляется график

# Биржи (ccxt id). Bybit стоит первой: она отдаёт более глубокий стакан.
EXCHANGES = {
    "Bybit": "bybit",
    "Binance": "binanceusdm",
}

PAIRS = {
    "BTC/USDT": "BTC/USDT:USDT",
    "ETH/USDT": "ETH/USDT:USDT",
    "SOL/USDT": "SOL/USDT:USDT",
    "BNB/USDT": "BNB/USDT:USDT",
    "XRP/USDT": "XRP/USDT:USDT",
    "DOGE/USDT": "DOGE/USDT:USDT",
    "SUI/USDT": "SUI/USDT:USDT",
    "LINK/USDT": "LINK/USDT:USDT",
    "AVAX/USDT": "AVAX/USDT:USDT",
    "NEAR/USDT": "NEAR/USDT:USDT",
    "RENDER/USDT": "RENDER/USDT:USDT",
    # мемкоины: на Bybit PEPE/BONK/FLOKI торгуются контрактами ×1000,
    # поэтому символ называется 1000PEPE и т.д. Цены у них «на 1000 монет».
    "PEPE/USDT": "1000PEPE/USDT:USDT",
    "WIF/USDT": "WIF/USDT:USDT",
    "BONK/USDT": "1000BONK/USDT:USDT",
    "POPCAT/USDT": "POPCAT/USDT:USDT",
    "FLOKI/USDT": "1000FLOKI/USDT:USDT",
}

TIMEFRAMES = ["5m", "15m", "30m", "1h", "4h", "1d"]

# длительность одной свечи в минутах — нужна для перевода горизонта в часы
TIMEFRAME_MINUTES = {
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}

TIMEZONES = ["Europe/Moscow", "UTC", "Europe/London", "America/New_York"]

# Старший таймфрейм для проверки направления сделки
HIGHER_TIMEFRAME = {
    "5m": "30m",
    "15m": "1h",
    "30m": "4h",
    "1h": "1d",
    "4h": "1d",
    "1d": None,
}

# Торговые сессии: (подпись, часовой пояс, начало, конец, цвет).
# Время задано в местном времени биржи, поэтому переход на летнее время
# учитывается автоматически.
SESSIONS = (
    ("Азия", "Asia/Tokyo", dtime(9, 0), dtime(17, 0), "#2196f3"),
    ("Лондон", "Europe/London", dtime(8, 0), dtime(16, 30), "#9c27b0"),
    ("Нью-Йорк", "America/New_York", dtime(9, 30), dtime(16, 0), "#ff9800"),
)

COLORS = {
    "bull": "#26a69a",
    "bear": "#ef5350",
    "support": "#00e676",
    "resistance": "#ff5252",
    "ema_fast": "#2196f3",
    "ema_slow": "#ff9800",
    "muted": "#9e9e9e",
}

# --- нейросеть -------------------------------------------------------
# Ключ берётся из файла рядом с приложением: подойдёт .env или любой *.env
# (например apiAI.env, keys.env) со строкой DEEPSEEK_API_KEY=...
# По умолчанию используется DeepSeek — тот же класс моделей, что и помощник,
# который писал этот код.
AI_TIMEOUT = 60
AI_KEY_NAMES = ("DEEPSEEK_API_KEY", "AI_API_KEY", "OPENAI_API_KEY")


def load_env_files() -> list[str]:
    """Читает ключи из .env и любых файлов *.env рядом с приложением.

    Имя файла значения не имеет: .env, apiAI.env, keys.env — читаются все.
    Понимает комментарии, пробелы вокруг «=», кавычки, приставку export и BOM.
    """
    base = Path(__file__).resolve().parent
    candidates = [base / ".env"]
    candidates += sorted(
        path for path in base.glob("*.env") if path.name not in (".env", ".env.example")
    )

    loaded: list[str] = []
    for path in candidates:
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue

        found_keys: list[str] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            if key.lower().startswith("export "):
                key = key[len("export "):].strip()
            value = value.strip().strip('"').strip("'").strip()
            if not key or not value:
                continue
            if not os.environ.get(key):  # систему не перебиваем, пустое значение — заполняем
                os.environ[key] = value
            found_keys.append(key)

        if found_keys:
            loaded.append(path.name)
    return loaded


LOADED_ENV_FILES = load_env_files()

AI_BASE_URL = os.getenv("AI_BASE_URL", "https://api.deepseek.com")
DEFAULT_AI_MODEL = os.getenv("AI_MODEL", "deepseek-chat")


TREND_LABELS = {
    "bullish": "бычья ↑",
    "bearish": "медвежья ↓",
    "neutral": "боковик →",
}

CHART_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": [
        "zoom2d", "pan2d", "select2d", "lasso2d",
        "zoomIn2d", "zoomOut2d", "autoScale2d", "resetScale2d",
    ],
}

# Критические проверки валидатора: без них сценарий не показывается.
CRITICAL_CHECKS = (
    "BOS по закрытию и свежий",
    "FVG рядом с уровнем",
    "FVG с правильной стороны уровня",
    "FVG не заполнен",
    "RR по TP2 не ниже минимума",
    "Цена не ушла от зоны",
    "Согласовано со старшим таймфреймом",
    "RSI не в крайней зоне",
    "Согласовано с BTC (корреляция)",
)

# При корреляции альткоина с BTC выше этого порога сделка должна идти
# по тренду BTC: лонг запрещён при медвежьем BTC, шорт — при бычьем.
# 0.7 — мягче: до ~60% корреляции терпимо, блокируем только явную связь.
BTC_CORR_THRESHOLD = 0.7


# =====================================================================
# МЕЛОЧИ: ФОРМАТИРОВАНИЕ И ТАЙМЗОНЫ
# =====================================================================

def fmt_price(value: float) -> str:
    """Форматирует цену: меньше знаков на дорогих монетах, больше на дешёвых.

    На BTC/ETH сотые доли ничего не решают — убираем лишние знаки, чтобы
    подписи на графике не распирали его. На DOGE/PEPE сотые важны — оставляем.
    """
    if value is None or not np.isfinite(value):
        return "—"
    value = float(value)
    a = abs(value)
    if a >= 10000:
        return f"{value:,.0f}".replace(",", " ")   # 81 235
    if a >= 1000:
        return f"{value:,.1f}".replace(",", " ")   # 2 419.8
    if a >= 100:
        return f"{value:.2f}"                       # 104.51
    if a >= 1:
        return f"{value:.3f}"                       # 5.173
    if a >= 0.01:
        return f"{value:.5f}"                       # 0.08115
    return f"{value:.6f}"                           # 0.003933


def price_tick_format(price: float) -> str:
    """Формат оси Y на графике (d3-format): компактные подписи без лишних нулей."""
    a = abs(float(price))
    if a >= 10000:
        return ",.0f"
    if a >= 1000:
        return ",.1f"
    if a >= 100:
        return ".2f"
    if a >= 1:
        return ".3f"
    if a >= 0.01:
        return ".5f"
    return ".6f"


def fmt_money(value: float) -> str:
    """Форматирует деньги в долларах: $1 234.56."""
    if value is None or not np.isfinite(value):
        return "—"
    value = float(value)
    sign = "−" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}".replace(",", " ")


def price_format(value: float) -> str:
    """Формат для поля ввода: сколько знаков показывать в зависимости от цены."""
    value = abs(float(value))
    if value >= 1000:
        return "%.2f"
    if value >= 1:
        return "%.4f"
    if value >= 0.01:
        return "%.6f"
    return "%.8f"


def price_step(value: float) -> float:
    """Шаг изменения для поля ввода цены."""
    value = abs(float(value))
    if value >= 1000:
        return 1.0
    if value >= 1:
        return 0.01
    return 0.000001


def fmt_pct(value: float) -> str:
    return "—" if value is None or not np.isfinite(value) else f"{value:+.2f}%"


def safe_zone(name: str) -> ZoneInfo | None:
    """Возвращает часовой пояс или None, если база таймзон недоступна."""
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return None


# =====================================================================
# ДАННЫЕ С БИРЖИ
# =====================================================================

@st.cache_resource(show_spinner=False)
def get_exchange(exchange_id: str) -> ccxt.Exchange:
    """Подключение к бирже (бессрочные фьючерсы USDT)."""
    exchange_class = getattr(ccxt, exchange_id)
    return exchange_class({"enableRateLimit": True, "options": {"defaultType": "swap"}})


@st.cache_data(ttl=20, show_spinner=False)
def load_ohlcv(
    exchange_id: str,
    symbol: str,
    timeframe: str,
    limit: int,
    timezone: str,
) -> pd.DataFrame:
    """Свечи и индикаторы без обращения к тикеру.

    Кэш на 20 секунд: данных это не портит (свеча закрывается раз в 5–30 минут),
    зато при переключении настроек сайт отвечает мгновенно вместо повторных
    запросов к бирже.
    """
    candles = get_exchange(exchange_id).fetch_ohlcv(
        symbol=symbol, timeframe=timeframe, limit=limit
    )
    if not candles:
        raise ValueError("Биржа не вернула свечи.")

    df = pd.DataFrame(
        candles,
        columns=["timestamp", "open", "high", "low", "close", "volume"],
    )
    df["timestamp_utc"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["timestamp"] = df["timestamp_utc"].dt.tz_convert(timezone)

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)

    df["ema_20"] = close.ewm(span=20, adjust=False).mean()
    df["ema_50"] = close.ewm(span=50, adjust=False).mean()
    df["atr_14"] = average_true_range(high, low, close, period=14)
    df["rsi_14"] = relative_strength_index(close, period=14)

    macd_line, signal_line, histogram = macd_lines(close)
    df["macd"] = macd_line
    df["macd_signal"] = signal_line
    df["macd_hist"] = histogram

    return df


@st.cache_data(ttl=20, show_spinner=False)
def load_market_data(
    exchange_id: str,
    symbol: str,
    timeframe: str,
    limit: int,
    timezone: str,
) -> tuple[pd.DataFrame, dict]:
    """Свечи с индикаторами плюс данные тикера (цена, изменение за сутки)."""
    df = load_ohlcv(exchange_id, symbol, timeframe, limit, timezone)

    ticker = get_exchange(exchange_id).fetch_ticker(symbol=symbol)
    close = df["close"]
    info = {
        "last": float(ticker.get("last") or close.iloc[-1]),
        "percentage": float(ticker.get("percentage") or 0.0),
        "high": float(ticker.get("high") or df["high"].max()),
        "low": float(ticker.get("low") or df["low"].min()),
        "quote_volume": float(ticker.get("quoteVolume") or 0.0),
    }
    return df, info


def average_true_range(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """ATR по Уайлдеру — средний истинный диапазон."""
    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1 / period, adjust=False).mean()


def relative_strength_index(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI по Уайлдеру. Выше 70 — перекупленность, ниже 30 — перепроданность."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()

    rsi = 100 - 100 / (1 + gain / loss)
    # нет потерь — крайняя перекупленность, нет движения — нейтральные 50
    rsi = rsi.mask((loss <= 0) & (gain > 0), 100.0)
    rsi = rsi.mask((loss <= 0) & (gain <= 0), 50.0)
    return rsi


def macd_lines(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD: быстрая линия, сигнальная линия и гистограмма."""
    fast_ema = close.ewm(span=fast, adjust=False).mean()
    slow_ema = close.ewm(span=slow, adjust=False).mean()
    macd_line = fast_ema - slow_ema
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line, macd_line - signal_line


def higher_timeframe_view(
    exchange_id: str,
    symbol: str,
    timeframe: str,
    timezone: str,
) -> dict | None:
    """Взгляд на старший таймфрейм: тренд, структура и EMA.

    Вход против старшего таймфрейма — одна из причин отклонить сценарий.
    """
    higher = HIGHER_TIMEFRAME.get(timeframe)
    if higher is None:
        return None

    df = load_ohlcv(exchange_id, symbol, higher, 200, timezone)
    if len(df) < 60:
        return None

    close = float(df["close"].iloc[-1])
    ema_fast = float(df["ema_20"].iloc[-1])
    ema_slow = float(df["ema_50"].iloc[-1])
    bias = structure_bias(find_fractals(df, 2, 2))

    bullish = close > ema_slow and ema_fast > ema_slow
    bearish = close < ema_slow and ema_fast < ema_slow
    if bullish and bias != "bearish":
        trend = "bullish"
    elif bearish and bias != "bullish":
        trend = "bearish"
    else:
        trend = "neutral"

    return {
        "timeframe": higher,
        "trend": trend,
        "bias": bias,
        "close": close,
        "ema_20": ema_fast,
        "ema_50": ema_slow,
    }


# =====================================================================
# ФРАКТАЛЫ И СТРУКТУРА РЫНКА
# =====================================================================

def find_fractals(df: pd.DataFrame, left: int = 2, right: int = 2) -> list[dict]:
    """Фракталы: максимум выше `left` свечей слева и `right` свечей справа.

    Классический индикатор Fractals (5 свечей = 2 слева и 2 справа).
    Последние `right` свечей фракталами стать не могут: справа ещё нет
    подтверждающих свечей — это нормально и совпадает с поведением TradingView.

    Возвращает список словарей: {kind: "high"/"low", index, price, timestamp}.
    """
    n = len(df)
    if n < left + right + 1:
        return []

    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    index = np.arange(left, n - right)

    left_high = np.max(np.stack([high[index - k] for k in range(1, left + 1)]), axis=0)
    right_high = np.max(np.stack([high[index + k] for k in range(1, right + 1)]), axis=0)
    left_low = np.min(np.stack([low[index - k] for k in range(1, left + 1)]), axis=0)
    right_low = np.min(np.stack([low[index + k] for k in range(1, right + 1)]), axis=0)

    up_mask = (high[index] > left_high) & (high[index] > right_high)
    down_mask = (low[index] < left_low) & (low[index] < right_low)

    stamps = df["timestamp"]
    fractals: list[dict] = []
    for i in index[up_mask]:
        fractals.append({
            "kind": "high",
            "index": int(i),
            "price": float(high[i]),
            "timestamp": stamps.iloc[int(i)],
        })
    for i in index[down_mask]:
        fractals.append({
            "kind": "low",
            "index": int(i),
            "price": float(low[i]),
            "timestamp": stamps.iloc[int(i)],
        })

    fractals.sort(key=lambda f: f["index"])
    return fractals


def structure_bias(fractals: list[dict]) -> str:
    """Тренд по последним двум максимумам и минимумам."""
    highs = [f for f in fractals if f["kind"] == "high"]
    lows = [f for f in fractals if f["kind"] == "low"]
    if len(highs) < 2 or len(lows) < 2:
        return "neutral"
    higher_high = highs[-1]["price"] > highs[-2]["price"]
    higher_low = lows[-1]["price"] > lows[-2]["price"]
    lower_high = highs[-1]["price"] < highs[-2]["price"]
    lower_low = lows[-1]["price"] < lows[-2]["price"]
    if higher_high and higher_low:
        return "bullish"
    if lower_high and lower_low:
        return "bearish"
    return "neutral"


# =====================================================================
# УРОВНИ ПОДДЕРЖКИ И СОПРОТИВЛЕНИЯ
# =====================================================================

def merge_close_levels(levels: list[dict], tolerance: float) -> list[dict]:
    """Склеивает уровни, которые стоят слишком близко друг к другу.

    Цена уровня берётся как среднее по всем фракталам объединённых зон —
    так уровень встаёт в середину скопления, а не в край.
    """
    if not levels:
        return []

    ordered = sorted(levels, key=lambda level: level["price"])
    merged: list[list[dict]] = [[ordered[0]]]
    for level in ordered[1:]:
        group = merged[-1]
        group_high = max(item["high"] for item in group)
        group_low = min(item["low"] for item in group)
        width = max(group_high, level["high"]) - min(group_low, level["low"])
        # склеиваем, только если зоны почти вплотную и вместе не становятся
        # слишком широкими — иначе один «уровень» растянулся бы на весь график
        if (level["low"] - group_high) <= tolerance and width <= tolerance * 3:
            group.append(level)
        else:
            merged.append([level])

    result = []
    for group in merged:
        prices = [item["price"] for item in group]
        lows = [item["low"] for item in group]
        highs = [item["high"] for item in group]
        result.append({
            "price": float(np.mean(prices)),
            "low": float(min(lows)),
            "high": float(max(highs)),
            "touches": int(sum(item["touches"] for item in group)),
            "zones": len(group),  # сколько отдельных скоплений объединилось
            "highs": int(sum(item.get("highs", 0) for item in group)),
            "lows": int(sum(item.get("lows", 0) for item in group)),
            "last_index": int(max(item["last_index"] for item in group)),
            "width": float(max(highs) - min(lows)),
        })
    return result


def cluster_levels(
    points: list[dict],
    tolerance: float,
    last_price: float,
    max_levels: int = 3,
) -> tuple[list[dict], list[dict]]:
    """Собирает близкие экстремумы в одну зону и делит их по стороне цены.

    Близкие фракталы (например 83 018 и 83 071) — это один уровень, а не два.
    Дополнительно склеиваются зоны, которые стоят почти вплотную, поэтому
    рядом с ценой не появляется три отдельных «сопротивления».
    Сила уровня = сколько фракталов в него попало (сколько раз цена
    отталкивалась), цена уровня — среднее по этим фракталам.
    """
    if not points:
        return [], []

    ordered = sorted(points, key=lambda p: p["price"])
    clusters: list[list[dict]] = []
    current: list[dict] = [ordered[0]]

    for point in ordered[1:]:
        mean = float(np.mean([p["price"] for p in current]))
        if abs(point["price"] - mean) <= tolerance:
            current.append(point)
        else:
            clusters.append(current)
            current = [point]
    clusters.append(current)

    levels = []
    for cluster in clusters:
        prices = [p["price"] for p in cluster]
        levels.append({
            "price": float(np.mean(prices)),
            "low": float(min(prices)),
            "high": float(max(prices)),
            "touches": len(cluster),
            "zones": 1,
            "highs": sum(1 for p in cluster if p["kind"] == "high"),
            "lows": sum(1 for p in cluster if p["kind"] == "low"),
            "last_index": max(p["index"] for p in cluster),
            "width": float(max(prices) - min(prices)),
        })

    levels = merge_close_levels(levels, tolerance)

    supports = [lvl for lvl in levels if lvl["price"] < last_price]
    resistances = [lvl for lvl in levels if lvl["price"] >= last_price]

    def strength(level: dict) -> tuple:
        return (-level["touches"], -level["last_index"])

    supports.sort(key=strength)
    resistances.sort(key=strength)
    return supports[:max_levels], resistances[:max_levels]


# =====================================================================
# FVG (ИМБАЛАНСЫ)
# =====================================================================

def find_fvg(df: pd.DataFrame, max_zones: int = 40) -> list[dict]:
    """Ищет незакрытые FVG (fair value gap).

    Бычий FVG: минимум третьей свечи выше максимума первой.
    Медвежий FVG: максимум третьей свечи ниже минимума первой.
    Зона считается закрытой, когда цена полностью её перекрыла.
    Последняя свеча может быть незакрытой, поэтому новые FVG ищутся
    только по закрытым свечам.

    Лимит зон поднят специально: раньше в расчёт попадали только 12 самых
    свежих имбалансов, и крупные старые зоны (например на 6 ATR) терялись.
    """
    n = len(df)
    if n < 4:
        return []

    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    stamps = df["timestamp"]

    # минимум/максимум всех свечей ПОСЛЕ данной (включая формирующуюся)
    low_after = np.minimum.accumulate(low[::-1])[::-1]
    high_after = np.maximum.accumulate(high[::-1])[::-1]

    index = np.arange(2, n - 1)  # третья свеча FVG, только закрытые
    if index.size == 0:
        return []

    first_high = high[index - 2]
    first_low = low[index - 2]
    third_high = high[index]
    third_low = low[index]

    bull = third_low > first_high
    bear = third_high < first_low

    zones: list[dict] = []
    for pos in np.flatnonzero(bull | bear):
        i = int(index[pos])
        nxt = i + 1
        min_after = float(low_after[nxt]) if nxt < n else np.inf
        max_after = float(high_after[nxt]) if nxt < n else -np.inf

        if bull[pos]:
            zone_low = float(first_high[pos])
            zone_high = float(third_low[pos])
            filled = min_after <= zone_low
            depth = zone_high - max(min_after, zone_low) if min_after < zone_high else 0.0
            kind = "bullish"
        else:
            zone_low = float(third_high[pos])
            zone_high = float(first_low[pos])
            filled = max_after >= zone_high
            depth = min(max_after, zone_high) - zone_low if max_after > zone_low else 0.0
            kind = "bearish"

        if filled or zone_high <= zone_low:
            continue

        height = zone_high - zone_low
        zones.append({
            "type": kind,
            "low": zone_low,
            "high": zone_high,
            "mid": (zone_low + zone_high) / 2,
            "start": stamps.iloc[i - 2],
            "index": i,
            "age": (n - 1) - i,
            "fill_ratio": float(np.clip(depth / height, 0.0, 1.0)),
            "height": height,
        })

    zones.sort(key=lambda z: z["index"], reverse=True)
    return zones[:max_zones]


def distance_to_zone(price: float, zone: dict) -> float:
    """Расстояние от цены до зоны FVG (0, если цена внутри зоны)."""
    if zone["low"] <= price <= zone["high"]:
        return 0.0
    return min(abs(price - zone["low"]), abs(price - zone["high"]))


def merge_fvg_zones(
    zones: list[dict],
    htf_zones: list[dict],
    atr: float,
    gap_atr: float = 0.25,
) -> list[dict]:
    """Объединяет пересекающиеся имбалансы в одну зону.

    Один и тот же имбаланс на младшем таймфрейме часто «рассыпается» на
    несколько мелких зон, а на старшем выглядит как одна большая. Поэтому:

      * зоны одного направления, которые пересекаются или стоят вплотную,
        склеиваются в одну;
      * если объединённая зона пересекается с имбалансом старшего таймфрейма,
        она помечается как зона старшего ТФ — такие имбалансы сильнее.
    """
    if not zones:
        return []

    gap = atr * gap_atr
    ordered = sorted(zones, key=lambda z: z["low"])
    merged: list[dict] = []

    for zone in ordered:
        if merged:
            last = merged[-1]
            same_side = last["type"] == zone["type"]
            overlaps = zone["low"] <= last["high"] + gap
            if same_side and overlaps:
                last["low"] = min(last["low"], zone["low"])
                last["high"] = max(last["high"], zone["high"])
                last["start"] = min(last["start"], zone["start"])
                last["index"] = max(last["index"], zone["index"])
                last["age"] = min(last["age"], zone["age"])
                last["parts"] += 1
                last["fill_ratio"] = max(last["fill_ratio"], zone["fill_ratio"])
                continue

        merged.append({
            **zone,
            "parts": 1,
            "htf": False,
            "htf_timeframe": "",
        })

    for item in merged:
        item["height"] = item["high"] - item["low"]
        item["mid"] = (item["low"] + item["high"]) / 2
        for htf_zone in htf_zones:
            if htf_zone["type"] != item["type"]:
                continue
            if htf_zone["low"] <= item["high"] + gap and htf_zone["high"] >= item["low"] - gap:
                item["htf"] = True
                item["htf_timeframe"] = htf_zone.get("timeframe", "")
                break

    merged.sort(key=lambda z: z["index"], reverse=True)
    return merged


def fvg_label(zone: dict, atr: float) -> str:
    """Подпись имбаланса на графике: размер, объединение и старший ТФ."""
    size = f"{zone['height'] / atr:.1f} ATR" if atr else "ИМБ"
    text = f"ИМБ {size}"
    if zone.get("parts", 1) > 1:
        text += f" · {zone['parts']} зоны"
    if zone.get("htf"):
        text += " · старший ТФ"
    return text


def attach_levels(
    zones: list[dict],
    supports: list[dict],
    resistances: list[dict],
    atr: float,
    max_distance_atr: float,
) -> list[dict]:
    """Привязывает FVG к уровням и считает расстояние до них.

    Для бычьего FVG подходящий уровень — поддержка (цена отталкивалась вверх),
    для медвежьего — сопротивление. Расстояние считается **от края зоны**, а не
    от её середины: крупный имбаланс, который касается уровня своим краем,
    теперь считается «рядом с уровнем», хотя его середина далеко.
    """
    if atr <= 0:
        return []

    result = []
    for zone in zones:
        if zone["type"] == "bullish":
            candidates = supports
            side_ok = lambda level: level["price"] <= zone["high"] + atr * 0.25
        else:
            candidates = resistances
            side_ok = lambda level: level["price"] >= zone["low"] - atr * 0.25

        if not candidates:
            continue

        best = min(candidates, key=lambda lvl: distance_to_zone(lvl["price"], zone))
        distance = distance_to_zone(best["price"], zone)
        distance_atr = distance / atr
        mid_distance_atr = abs(best["price"] - zone["mid"]) / atr

        enriched = dict(zone)
        enriched.update({
            "level_price": float(best["price"]),
            "level_touches": int(best["touches"]),
            "distance": float(distance),
            "distance_atr": float(distance_atr),
            "distance_mid_atr": float(mid_distance_atr),
            "level_inside": bool(zone["low"] <= best["price"] <= zone["high"]),
            "side_ok": bool(side_ok(best)),
            "near_level": bool(distance_atr <= max_distance_atr),
        })
        result.append(enriched)

    return result


# =====================================================================
# BOS — СЛОМ СТРУКТУРЫ
# =====================================================================

def find_bos(
    df: pd.DataFrame,
    fractals: list[dict],
    atr: float,
    fresh_bars: int,
) -> list[dict]:
    """Ищет слом структуры по ЗАКРЫТИЮ свечи за значимым свингом.

    Берётся самый свежий свинг, который реально был пробит закрытием свечи
    (а не просто «последний фрактал», как раньше — из-за этого BOS почти
    никогда не находился). Учитывается свежесть: если уровень пробили давно,
    событие устарело и больше не считается сломом структуры.
    """
    n = len(df)
    closes = df["close"].to_numpy(float)
    events: list[dict] = []

    for kind, above in (("high", True), ("low", False)):
        points = sorted(
            (f for f in fractals if f["kind"] == kind),
            key=lambda f: f["index"],
            reverse=True,
        )
        for swing in points:
            level = float(swing["price"])
            after = closes[swing["index"] + 1:]
            if after.size == 0:
                continue

            hits = np.flatnonzero(after > level) if above else np.flatnonzero(after < level)
            if hits.size == 0:
                continue  # свинг ещё не пробит — смотрим следующий, более старый

            break_index = swing["index"] + 1 + int(hits[0])
            bars_since = n - 1 - break_index
            if bars_since > fresh_bars:
                break  # слом структуры был слишком давно

            events.append({
                "type": "bullish" if above else "bearish",
                "level": level,
                "swing_index": swing["index"],
                "swing_timestamp": swing["timestamp"],
                "break_index": break_index,
                "break_timestamp": df["timestamp"].iloc[break_index],
                "bars_since": int(bars_since),
                "strength_atr": float(abs(closes[break_index] - level) / atr) if atr > 0 else 0.0,
            })
            break

    events.sort(key=lambda e: e["bars_since"])
    return events


# =====================================================================
# СТАКАН ОРДЕРОВ И ЛИКВИДНОСТЬ
# =====================================================================

def fetch_order_book_data(
    exchange_id: str,
    symbol: str,
    limit: int = 1000,
) -> tuple[list[dict], list[dict]]:
    """Книга лимитных ордеров.

    ccxt отдаёт уровни как [цена, объём], но некоторые биржи — словарями,
    поэтому поддерживаем оба варианта.
    """
    try:
        book = get_exchange(exchange_id).fetch_order_book(symbol, limit=limit)
    except Exception:
        return [], []

    def parse(levels) -> list[dict]:
        parsed = []
        for level in levels:
            if isinstance(level, dict):
                price = float(level.get("price") or 0)
                volume = float(level.get("amount") or level.get("baseVolume") or 0)
            else:
                price = float(level[0])
                volume = float(level[1])
            if price > 0 and volume > 0:
                parsed.append({"price": price, "volume": volume})
        return parsed

    bids = parse(book.get("bids") or [])
    asks = parse(book.get("asks") or [])
    bids.sort(key=lambda x: x["price"], reverse=True)
    asks.sort(key=lambda x: x["price"])
    return bids, asks


def aggregate_book(levels: list[dict], bucket: float) -> list[dict]:
    """Склеивает соседние уровни стакана в ценовые корзины."""
    if not levels or bucket <= 0:
        return []
    frame = pd.DataFrame(levels)
    frame["bucket"] = (frame["price"] / bucket).round()
    grouped = frame.groupby("bucket", as_index=False).agg(
        price=("price", "mean"),
        volume=("volume", "sum"),
    )
    grouped.sort_values("price", inplace=True)
    return grouped.to_dict("records")


def book_imbalance(bids: list[dict], asks: list[dict], price: float, window: float) -> float | None:
    """Перевес стакана: объём покупок / объём продаж рядом с ценой."""
    if not bids or not asks or window <= 0:
        return None
    bid_volume = sum(b["volume"] for b in bids if b["price"] >= price - window)
    ask_volume = sum(a["volume"] for a in asks if a["price"] <= price + window)
    if ask_volume <= 0:
        return None
    return bid_volume / ask_volume


# =====================================================================
# КАНДИДАТЫ НА ВХОД И ЛОКАЛЬНЫЙ ВАЛИДАТОР
# =====================================================================

def build_take_profits(
    direction: str,
    entry: float,
    risk: float,
    targets: list[float],
    min_rr: float,
) -> tuple[float, float, float, str]:
    """Строит лестницу целей TP1 / TP2 / TP3 с нормальным RR.

    Тейки ставятся в единицах риска (R = расстояние от входа до стопа), а уровни
    поддержки/сопротивления «притягивают» цель к себе, только если стоят в
    разумной зоне. Так цели не улетают на 8R, когда рядом нет подходящего уровня.

    Распределение позиции 40/30/30, поэтому TP1 ставится на **1.5R**: 40% на TP1
    дают 0.4×1.5R = 0.6R, что покрывает риск оставшихся 60% (безубыток), а
    остальное — чистый профит:

      * TP1 — частичная фиксация 40%: 1.5R (до 2.5R, если рядом уровень);
      * TP2 — основная цель 30%: не ниже минимального RR, зазор от TP1 ≥ 30%;
      * TP3 — бегун 30%: ещё примерно половина сделки, 1.5×TP2 (обычно 4.5R).

    Возвращает (tp1, tp2, tp3, источник) — источниками помечаем, откуда взяты
    цели, чтобы это было видно в разборе.
    """
    long_side = direction == "long"
    sign = 1 if long_side else -1

    # расстояния до уровней в сторону прибыли, от ближнего к дальнему
    levels = sorted(abs(p - entry) for p in targets if (p - entry) * sign > 0)
    levels = [move for move in levels if move > 0]

    # «притягиваем» цель к уровню, только если уровень стоит в разумной зоне.
    # Иначе цель берётся по RR — так тейки не улетают на 8R, когда уровней
    # рядом нет, а остаются нормальными: 1.5R / 3R / 4.5R.
    def snap(lo: float, hi: float, default: float) -> tuple[float, bool]:
        for move in levels:
            if lo <= move <= hi:
                return move, True
        return default, False

    r = risk  # 1R — расстояние от входа до стопа

    # TP1 — частичная фиксация 40%: 1.5R, чтобы покрыть безубыток оставшихся 60%.
    tp1_move, tp1_lvl = snap(r * 1.5, r * 2.5, r * 1.5)

    # TP2 — основная цель 30%: не ниже минимального RR, зазор от TP1 ≥ 30%.
    tp2_min = max(tp1_move / 0.7, r * min_rr)
    tp2_move, tp2_lvl = snap(tp2_min, r * 4.5, max(r * 3.0, r * min_rr))
    if tp2_move < tp2_min:
        tp2_move = tp2_min
        tp2_lvl = False

    # TP3 — бегун: ещё примерно половина сделки (1.5×TP2), до 6.5R.
    tp3_min = tp2_move * 1.35
    tp3_move, tp3_lvl = snap(max(tp3_min, r * 3.5), r * 6.5, tp2_move * 1.5)
    if tp3_move < tp3_min:
        tp3_move = tp3_min
        tp3_lvl = False

    source = " · ".join((
        "TP1 по уровню" if tp1_lvl else "TP1 по RR",
        "TP2 по уровню" if tp2_lvl else "TP2 по RR",
        "TP3 по уровню" if tp3_lvl else "TP3 по RR",
    ))

    return (
        entry + tp1_move * sign,
        entry + tp2_move * sign,
        entry + tp3_move * sign,
        source,
    )


def build_candidates(
    df: pd.DataFrame,
    info: dict,
    zones: list[dict],
    supports: list[dict],
    resistances: list[dict],
    bos_events: list[dict],
    atr: float,
    bias: str,
    options: dict,
    context: dict | None = None,
) -> list[dict]:
    """Собирает кандидатов на вход и проверяет их по правилам стратегии."""
    if atr <= 0 or df.empty:
        return []

    context = context or {}
    htf_trend = context.get("htf_trend", "neutral")
    htf_label = context.get("htf_timeframe") or "старший ТФ"
    rsi = float(df["rsi_14"].iloc[-1]) if "rsi_14" in df.columns else 50.0
    macd_hist = float(df["macd_hist"].iloc[-1]) if "macd_hist" in df.columns else 0.0

    last_close = float(df["close"].iloc[-1])
    lookback = min(len(df), options["range_lookback"])
    range_low = float(df["low"].tail(lookback).min())
    range_high = float(df["high"].tail(lookback).max())
    range_mid = (range_low + range_high) / 2

    candidates: list[dict] = []
    for zone in zones:
        if not zone.get("near_level"):
            continue

        direction = "long" if zone["type"] == "bullish" else "short"
        bos = next((b for b in bos_events if b["type"] == zone["type"]), None)
        if bos is None:
            continue

        entry_mid = float(zone["mid"])
        level_price = float(zone["level_price"])
        if direction == "long":
            stop = min(zone["low"], level_price) - atr * options["stop_buffer_atr"]
            targets = sorted(
                [lvl["price"] for lvl in resistances if lvl["price"] > entry_mid + atr * 0.25]
            )
        else:
            stop = max(zone["high"], level_price) + atr * options["stop_buffer_atr"]
            targets = sorted(
                [lvl["price"] for lvl in supports if lvl["price"] < entry_mid - atr * 0.25],
                reverse=True,
            )

        risk = abs(entry_mid - stop)
        if risk <= 0 or not targets:
            continue

        tp1, tp2, tp3, targets_source = build_take_profits(
            direction, entry_mid, risk, [float(t) for t in targets],
            options["min_rr"],
        )
        reward1 = abs(tp1 - entry_mid)
        reward2 = abs(tp2 - entry_mid)
        reward3 = abs(tp3 - entry_mid)
        rr1 = reward1 / risk
        rr2 = reward2 / risk
        rr3 = reward3 / risk

        # цена должна вернуться в зону: для лонга цена сверху зоны,
        # для шорта — снизу
        if direction == "long":
            price_side_ok = last_close >= zone["low"] - atr * 0.2
        else:
            price_side_ok = last_close <= zone["high"] + atr * 0.2

        price_distance_atr = abs(last_close - entry_mid) / atr
        stop_distance_atr = risk / atr
        in_range_half = entry_mid <= range_mid if direction == "long" else entry_mid >= range_mid
        structure_ok = (
            bias == "neutral"
            or (direction == "long" and bias == "bullish")
            or (direction == "short" and bias == "bearish")
        )

        checks = []

        def add_check(name: str, ok: bool, detail: str = "") -> None:
            checks.append({"check": name, "ok": bool(ok), "detail": detail})

        add_check(
            "BOS по закрытию и свежий",
            bos["bars_since"] <= options["fresh_bars"],
            f"{bos['bars_since']} свечей назад, сила {bos['strength_atr']:.2f} ATR",
        )
        add_check(
            "FVG рядом с уровнем",
            zone["distance_atr"] <= options["max_distance_atr"],
            f"{zone['distance_atr']:.2f} ATR до уровня {fmt_price(level_price)}",
        )
        add_check(
            "FVG с правильной стороны уровня",
            zone["side_ok"],
            "уровень подтверждает направление" if zone["side_ok"] else "уровень с другой стороны",
        )
        add_check(
            "FVG не заполнен",
            zone["fill_ratio"] < 0.5,
            f"заполнен на {zone['fill_ratio'] * 100:.0f}%",
        )
        add_check(
            "RR по TP2 не ниже минимума",
            rr2 >= options["min_rr"],
            f"RR {rr2:.2f} (TP2 {fmt_price(tp2)}), минимум {options['min_rr']:.2f}",
        )
        add_check(
            "Цена не ушла от зоны",
            price_distance_atr <= options["max_entry_distance_atr"],
            f"{price_distance_atr:.2f} ATR от середины зоны",
        )
        add_check(
            "Цена на нужной стороне зоны",
            price_side_ok,
            "нужен возврат в зону" if not price_side_ok else "цена готова войти в зону",
        )
        add_check(
            "Сделка в нужной половине диапазона",
            in_range_half or not options["require_range_half"],
            f"диапазон {fmt_price(range_low)} – {fmt_price(range_high)}",
        )
        add_check(
            "Стоп не слишком близко",
            stop_distance_atr >= options["min_stop_atr"],
            f"риск {stop_distance_atr:.2f} ATR",
        )
        add_check(
            "Структура согласована",
            structure_ok,
            f"структура рынка: {bias}",
        )
        add_check(
            "Согласовано со старшим таймфреймом",
            (direction == "long" and htf_trend != "bearish")
            or (direction == "short" and htf_trend != "bullish"),
            f"{htf_label}: {TREND_LABELS.get(htf_trend, htf_trend)}",
        )
        add_check(
            "RSI не в крайней зоне",
            rsi < 60 if direction == "long" else rsi > 40,
            f"RSI {rsi:.1f} (лонг <60, шорт >40)",
        )
        # корреляция с BTC: при сильной связи альт повторяет движение биткоина,
        # поэтому сделка против тренда BTC блокируется
        btc_corr = float(context.get("btc_corr", 0.0))
        btc_trend = context.get("btc_trend", "neutral")
        if abs(btc_corr) >= BTC_CORR_THRESHOLD:
            btc_ok = (direction == "long" and btc_trend != "bearish") or (
                direction == "short" and btc_trend != "bullish"
            )
        else:
            btc_ok = True  # слабая корреляция — BTC почти не влияет на пару
        add_check(
            "Согласовано с BTC (корреляция)",
            btc_ok,
            f"корр {btc_corr:.2f}, BTC {TREND_LABELS.get(btc_trend, btc_trend)}",
        )

        passed = [c for c in checks if c["ok"]]
        critical = set(CRITICAL_CHECKS)
        if not options["only_ready_entries"]:
            # если пользователь хочет видеть и сценарии ожидания,
            # удалённость цены от зоны перестаёт быть обязательным условием
            critical.discard("Цена не ушла от зоны")
        if options.get("allow_counter_trend"):
            # по желанию можно смотреть и входы против старшего таймфрейма:
            # проверка остаётся в списке, но перестаёт быть обязательной
            critical.discard("Согласовано со старшим таймфреймом")
        critical_ok = all(c["ok"] for c in checks if c["check"] in critical)
        failed = [c["check"] for c in checks if not c["ok"]]
        ready = price_distance_atr <= options["max_entry_distance_atr"]

        candidates.append({
            "direction": direction,
            "zone_low": float(zone["low"]),
            "zone_high": float(zone["high"]),
            "entry_mid": entry_mid,
            "stop": float(stop),
            "take_profit_1": tp1,
            "take_profit_2": tp2,
            "take_profit_3": tp3,
            "targets_source": targets_source,
            "risk": float(risk),
            "rr1": float(rr1),
            "rr2": float(rr2),
            "rr3": float(rr3),
            "level_price": level_price,
            "level_touches": zone["level_touches"],
            "distance_atr": zone["distance_atr"],
            "price_distance_atr": float(price_distance_atr),
            "fill_ratio": zone["fill_ratio"],
            "bars_since_bos": bos["bars_since"],
            "htf_trend": htf_trend,
            "htf_label": htf_label,
            "rsi": rsi,
            "macd_hist": macd_hist,
            "checks": checks,
            "score": len(passed) / len(checks),
            "valid": critical_ok,
            "ready": bool(ready),
            "failed": failed,
            "zone_index": int(zone["index"]),
        })

    # убираем дубли: одна зона + одно направление = один кандидат
    best: dict[tuple, dict] = {}
    for candidate in candidates:
        key = (candidate["direction"], round(candidate["zone_low"], 6), round(candidate["zone_high"], 6))
        current = best.get(key)
        if current is None or (candidate["valid"], candidate["score"], candidate["rr1"]) > (
            current["valid"], current["score"], current["rr1"]
        ):
            best[key] = candidate

    ordered = sorted(
        best.values(),
        key=lambda c: (c["valid"], c["ready"], c["score"], c["rr1"]),
        reverse=True,
    )
    return ordered[: options["max_signals"]]


# =====================================================================
# ПРОГНОЗ НАПРАВЛЕНИЯ (СТАТИСТИКА ПО ИСТОРИИ)
# =====================================================================

def direction_forecast(
    df: pd.DataFrame,
    horizon: int = 12,
    threshold_atr: float = 0.5,
    neighbors: int = 60,
    warmup: int = 60,
) -> dict | None:
    """Оценка вероятностей «вверх / боковик / вниз» на горизонте `horizon` свечей.

    Это НЕ предсказание: программа ищет в загруженной истории свечи с похожим
    состоянием рынка (положение относительно EMA50, RSI, моментум MACD),
    смотрит, что случилось через `horizon` свечей после них, и считает доли
    исходов. Поэтому рядом всегда показывается число похожих случаев: при
    20–30 случаях проценты приблизительные, при 100+ — устойчивее.

    Данные для каждого исторического случая берутся только из прошлого —
    заглядывания вперёд нет.
    """
    n = len(df)
    if n < warmup + horizon + 20:
        return None

    close = df["close"].to_numpy(float)
    ema_slow = df["ema_50"].to_numpy(float)
    atr = df["atr_14"].to_numpy(float)
    rsi = df["rsi_14"].to_numpy(float)
    momentum = df["macd_hist"].to_numpy(float)

    atr_safe = np.where((atr > 0) & np.isfinite(atr), atr, np.nan)

    # признаки состояния рынка на каждой свече
    feature_trend = (close - ema_slow) / atr_safe
    feature_rsi = (rsi - 50.0) / 25.0
    feature_momentum = momentum / atr_safe

    # результат через horizon свечей, в единицах ATR
    future = np.full(n, np.nan)
    future[: n - horizon] = (close[horizon:] - close[: n - horizon]) / atr_safe[: n - horizon]

    usable = (
        np.isfinite(feature_trend)
        & np.isfinite(feature_rsi)
        & np.isfinite(feature_momentum)
        & np.isfinite(future)
    )

    current = n - 2  # последняя закрытая свеча
    if not usable[current]:
        candidates = np.flatnonzero(usable)
        if candidates.size == 0:
            return None
        current = int(candidates[-1])

    # исторические случаи: исход уже известен и не пересекается с текущим окном
    history = np.flatnonzero(usable)
    history = history[history <= current - horizon]
    if history.size < 20:
        return None

    features = np.column_stack([feature_trend, feature_rsi, feature_momentum])
    scale = np.nanstd(features[history], axis=0)
    scale[scale == 0] = 1.0
    distance = np.sqrt((((features[history] - features[current]) / scale) ** 2).sum(axis=1))

    picked = history[np.argsort(distance)[: min(neighbors, history.size)]]
    outcomes = future[picked]
    total = int(outcomes.size)

    up_mask = outcomes >= threshold_atr
    down_mask = outcomes <= -threshold_atr
    flat_mask = ~(up_mask | down_mask)

    probabilities = {
        "up": float(up_mask.sum() / total),
        "flat": float(flat_mask.sum() / total),
        "down": float(down_mask.sum() / total),
    }

    all_outcomes = future[history]
    baseline = {
        "up": float((all_outcomes >= threshold_atr).mean()),
        "flat": float((~((all_outcomes >= threshold_atr) | (all_outcomes <= -threshold_atr))).mean()),
        "down": float((all_outcomes <= -threshold_atr).mean()),
    }

    price = float(close[current])
    atr_now = float(atr_safe[current])

    def median_or(values: np.ndarray, fallback: float) -> float:
        return float(np.median(values)) if values.size else fallback

    up_move = median_or(outcomes[up_mask], threshold_atr)
    down_move = median_or(outcomes[down_mask], -threshold_atr)
    if flat_mask.sum() >= 4:
        flat_low_move = float(np.percentile(outcomes[flat_mask], 25))
        flat_high_move = float(np.percentile(outcomes[flat_mask], 75))
    else:
        flat_low_move, flat_high_move = -threshold_atr * 0.5, threshold_atr * 0.5

    if outcomes.size >= 4:
        typical_move = float(np.median(np.abs(outcomes)))
    else:
        typical_move = threshold_atr

    return {
        "price": price,
        "atr": atr_now,
        "horizon": horizon,
        "threshold_atr": threshold_atr,
        "samples": total,
        "history_size": int(history.size),
        "probabilities": probabilities,
        "baseline": baseline,
        "typical_move_atr": typical_move,
        "target_up": price + up_move * atr_now,
        "target_down": price + down_move * atr_now,
        "flat_low": price + flat_low_move * atr_now,
        "flat_high": price + flat_high_move * atr_now,
        "state": {
            "trend": "выше EMA50" if feature_trend[current] >= 0 else "ниже EMA50",
            "rsi": float(rsi[current]),
            "momentum": "растёт" if momentum[current] >= 0 else "падает",
        },
    }


def draw_forecast(
    fig: go.Figure,
    forecast: dict,
    x_start,
    x_end,
    annotations: list[dict],
    header: str | None = "ВАРИАНТЫ ДВИЖЕНИЯ",
    start_price: float | None = None,
    header_x=None,
) -> None:
    """Рисует веер направлений справа от свечей с процентами.

    `start_price` — цена, от которой строится веер (закрытие последней свечи
    на графике). Если она отличается от исторической цены расчёта, все ориентиры
    сдвигаются на ту же величину: форма веера сохраняется, а сам он остаётся
    привязанным к свече, а не к среднему.
    """
    price = forecast["price"]
    delta = 0.0
    if start_price is not None and np.isfinite(start_price):
        delta = float(start_price) - price
        price = float(start_price)

    target_up = forecast["target_up"] + delta
    target_down = forecast["target_down"] + delta
    flat_low = forecast["flat_low"] + delta
    flat_high = forecast["flat_high"] + delta
    probabilities = forecast["probabilities"]

    # боковик — заштрихованная полоса
    fig.add_trace(
        go.Scatter(
            x=[x_start, x_end, x_end, x_start],
            y=[price, flat_high, flat_low, price],
            fill="toself",
            fillcolor="rgba(158,158,158,0.20)",
            line=dict(color="rgba(158,158,158,0.5)", width=1),
            mode="lines",
            name="Боковик",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[x_start, x_end],
            y=[price, target_up],
            mode="lines",
            line=dict(color=COLORS["bull"], width=2, dash="dash"),
            name="Вверх",
            hovertemplate="Вариант вверх<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[x_start, x_end],
            y=[price, target_down],
            mode="lines",
            line=dict(color=COLORS["bear"], width=2, dash="dash"),
            name="Вниз",
            hovertemplate="Вариант вниз<extra></extra>",
        )
    )

    annotations.append(dict(
        xref="x", yref="paper", x=header_x if header_x is not None else x_start, y=1.0,
        xanchor="left", yanchor="bottom",
        text=header or "", showarrow=False,
        font=dict(size=10, color=COLORS["muted"]),
    ))

    labels = (
        ("up", target_up, COLORS["bull"], "▲ вверх"),
        ("flat", (flat_high + flat_low) / 2, COLORS["muted"], "▶ боковик"),
        ("down", target_down, COLORS["bear"], "▼ вниз"),
    )
    for key, value, color, title in labels:
        annotations.append(dict(
            xref="x",
            yref="y",
            x=x_end,
            y=value,
            xanchor="right",
            yanchor="middle",
            text=f"{title} {probabilities[key] * 100:.0f}%",
            showarrow=False,
            bgcolor="rgba(14,17,23,0.75)",
            font=dict(size=11, color=color),
        ))


def render_forecast(forecast: dict | None, timeframe: str) -> None:
    """Панель с вариантами направления и вероятностями."""
    st.subheader("🧭 Куда вероятнее движение")
    if not forecast:
        st.info(
            "Для оценки нужна история подлиннее: загрузите больше свечей "
            "(ползунок «Количество свечей») или выберите другой таймфрейм."
        )
        return

    hours = TIMEFRAME_MINUTES.get(timeframe, 30) * forecast["horizon"] / 60
    rows = [
        {
            "Вариант": "▲ Вверх",
            "Вероятность": f"{forecast['probabilities']['up'] * 100:.0f}%",
            "Ориентир": fmt_price(forecast["target_up"]),
            "Обычный ход": f"{forecast['typical_move_atr']:.2f} ATR",
        },
        {
            "Вариант": "▶ Боковик",
            "Вероятность": f"{forecast['probabilities']['flat'] * 100:.0f}%",
            "Ориентир": f"{fmt_price(forecast['flat_low'])} – {fmt_price(forecast['flat_high'])}",
            "Обычный ход": f"{forecast['typical_move_atr']:.2f} ATR",
        },
        {
            "Вариант": "▼ Вниз",
            "Вероятность": f"{forecast['probabilities']['down'] * 100:.0f}%",
            "Ориентир": fmt_price(forecast["target_down"]),
            "Обычный ход": f"{forecast['typical_move_atr']:.2f} ATR",
        },
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(
        f"Оценка по {forecast['samples']} похожим ситуациям из {forecast['history_size']} "
        f"исторических (горизонт {forecast['horizon']} свечей ≈ {hours:.1f} ч, "
        f"движение считается значимым от {forecast['threshold_atr']:.2f} ATR). "
        f"Сейчас: {forecast['state']['trend']}, RSI {forecast['state']['rsi']:.0f}, "
        f"моментум {forecast['state']['momentum']}. "
        f"Для сравнения, без учёта состояния рынка было бы "
        f"{forecast['baseline']['up'] * 100:.0f}% / {forecast['baseline']['flat'] * 100:.0f}% / "
        f"{forecast['baseline']['down'] * 100:.0f}%. "
        "Это статистическая оценка по прошлому, а не гарантия движения."
    )


# =====================================================================
# ИИ-АНАЛИЗ КАНДИДАТОВ
# =====================================================================

AI_SYSTEM_PROMPT = (
    "Ты аналитик фьючерсного рынка. Тебе дают состояние рынка и кандидатов на "
    "вход, найденных программой по стратегии: слом структуры (BOS) по закрытию "
    "свечи, имбаланс (FVG) рядом с уровнем поддержки или сопротивления, вход "
    "только по возврату цены в зону, стоп за уровнем, риск/прибыль не ниже 1:2, "
    "согласованность со старшим таймфреймом.\n"
    "Проверь каждого кандидата и ответь СТРОГО одним JSON без пояснений:\n"
    '{"verdicts":[{"index":1,"valid":true,"confidence":0.7,'
    '"comment":"коротко, почему да или нет",'
    '"correction":"что поправить во входе, стопе или цели, если нужно"}]}\n'
    "index — номер кандидата из списка. Если сценарий противоречит стратегии, "
    "поставь valid=false и объясни причину в comment. Не придумывай цены, "
    "которых нет в данных."
)


def ai_api_key() -> str | None:
    """Ключ нейросети из .env или переменных окружения."""
    for name in AI_KEY_NAMES:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()
    return None


def _ai_candidate(candidate: dict, index: int, pair_default: str, tf_default: str) -> dict:
    """Один кандидат в компактном виде для нейросети."""
    return {
        "index": index + 1,
        "pair": candidate.get("pair", pair_default),
        "timeframe": candidate.get("timeframe", tf_default),
        "direction": candidate["direction"],
        "entry_zone": [round(candidate["zone_low"], 8), round(candidate["zone_high"], 8)],
        "stop": round(candidate["stop"], 8),
        "take_profit_1": round(candidate["take_profit_1"], 8),
        "take_profit_2": round(candidate["take_profit_2"], 8),
        "take_profit_3": round(candidate.get("take_profit_3") or 0.0, 8),
        "risk_reward_tp1": round(candidate["rr1"], 2),
        "risk_reward_tp2": round(candidate["rr2"], 2),
        "risk_reward_tp3": round(candidate.get("rr3", 0.0), 2),
        "level_price": round(candidate["level_price"], 8),
        "level_touches": candidate["level_touches"],
        "fvg_filled_percent": round(candidate["fill_ratio"] * 100, 1),
        "fvg_distance_to_level_atr": round(candidate["distance_atr"], 2),
        "bos_candles_ago": candidate["bars_since_bos"],
        "price_distance_atr": round(candidate["price_distance_atr"], 2),
        "local_validator": "подходит" if candidate["valid"] else "не подходит",
        "local_problems": candidate["failed"],
    }


def build_scan_ai_payload(options: dict, candidates: list[dict]) -> dict:
    """Список кандидатов со всех пар для нейросети (режим «все пары»).

    В отличие от обычного payload здесь нет состояния одного графика (свечи,
    уровни, RSI) — их просто нет для мультивалютного скана. Главное — что
    каждый кандидат несёт свою пару, и модель проверяет ВСЕ найденные сценарии,
    а не только те, что на открытой паре.
    """
    return {
        "pair": "все пары (сканирование)",
        "timeframe": options["timeframe"],
        "scan_mode": True,
        "candidates": [
            _ai_candidate(c, i, options["pair"], options["timeframe"])
            for i, c in enumerate(candidates)
        ],
    }


def build_ai_payload(
    options: dict,
    df: pd.DataFrame,
    info: dict,
    context: dict,
    forecast: dict | None,
    candidates: list[dict],
    levels: dict,
) -> dict:
    """Компактное описание рынка и кандидатов для нейросети."""
    candles = df.tail(40)[["timestamp", "open", "high", "low", "close"]].copy()
    candles["timestamp"] = candles["timestamp"].dt.strftime("%Y-%m-%d %H:%M")

    payload = {
        "pair": options["pair"],
        "exchange": options.get("exchange_name"),
        "timeframe": options["timeframe"],
        "price": round(float(info["last"]), 8),
        "atr": round(float(df["atr_14"].iloc[-1]), 8),
        "change_percent": round(float(info.get("percentage") or 0.0), 2),
        "rsi": round(float(df["rsi_14"].iloc[-1]), 1),
        "macd_histogram": round(float(df["macd_hist"].iloc[-1]), 8),
        "structure": context.get("bias"),
        "higher_timeframe": {
            "timeframe": context.get("htf_timeframe"),
            "trend": context.get("htf_trend"),
        },
        "levels": {
            "supports": [round(float(item["price"]), 8) for item in levels.get("supports", [])],
            "resistances": [round(float(item["price"]), 8) for item in levels.get("resistances", [])],
        },
        "candidates": [
            _ai_candidate(c, index, options["pair"], options["timeframe"])
            for index, c in enumerate(candidates)
        ],
        "recent_candles": candles.to_dict("records"),
    }
    if forecast:
        payload["direction_forecast"] = {
            "horizon_candles": forecast["horizon"],
            "probabilities_percent": {
                key: round(value * 100) for key, value in forecast["probabilities"].items()
            },
            "similar_cases": forecast["samples"],
        }
    return payload


def ask_ai(payload: dict, model: str) -> tuple[bool, str]:
    """Отправляет данные модели и возвращает её ответ."""
    key = ai_api_key()
    if not key:
        return False, (
            "Ключ нейросети не найден. Положите рядом с app.py файл .env или любой "
            "*.env со строкой DEEPSEEK_API_KEY=ваш_ключ (образец — .env.example)."
        )

    url = AI_BASE_URL.rstrip("/") + "/chat/completions"
    body = {
        "model": (model or DEFAULT_AI_MODEL).strip(),
        "messages": [
            {"role": "system", "content": AI_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        "temperature": 0.2,
    }
    try:
        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=body,
            timeout=AI_TIMEOUT,
        )
    except Exception as error:  # noqa: BLE001 - показываем причину пользователю
        return False, f"Не удалось связаться с {url}: {type(error).__name__}: {error}"

    if response.status_code != 200:
        return False, f"Нейросеть вернула ошибку {response.status_code}: {response.text[:400]}"

    try:
        content = response.json()["choices"][0]["message"]["content"]
    except Exception as error:  # noqa: BLE001
        return False, f"Непонятный ответ нейросети: {error}"
    return True, content


def parse_ai_verdicts(content: str) -> list[dict] | None:
    """Достаёт список вердиктов из ответа модели."""
    match = re.search(r"\{.*\}", content, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    verdicts = data.get("verdicts")
    return verdicts if isinstance(verdicts, list) else None


def render_ai_block(options: dict, payload: dict | None) -> None:
    """Кнопка запроса к нейросети и разбор её ответа."""
    st.subheader("🤖 Проверка сценариев нейросетью")

    if ai_api_key() is None:
        if LOADED_ENV_FILES:
            st.warning(
                "Файлы с ключами прочитаны («" + "», «".join(LOADED_ENV_FILES) + "»), "
                "но строки с ключом в них нет. Нужна строка вида "
                "`DEEPSEEK_API_KEY=sk-...` (без пробелов вокруг значения)."
            )
            return
        st.info(
            "Ключ не найден, поэтому работает только локальный валидатор. "
            "Положите рядом с `app.py` файл с ключом — `.env` или любой `*.env` "
            "(образец: `.env.example`) — и добавьте строку "
            "`DEEPSEEK_API_KEY=ваш_ключ`. После этого кнопка ниже отправит "
            "кандидатов модели и покажет её вердикт."
        )
        return

    if not payload or not payload.get("candidates"):
        st.caption("Пока нет кандидатов — отправлять нечего.")
        return

    if st.button("Отправить кандидатов нейросети", width="stretch"):
        with st.spinner("Модель проверяет сценарии..."):
            ok, content = ask_ai(payload, options.get("ai_model", DEFAULT_AI_MODEL))
        st.session_state["ai_answer"] = {
            "ok": ok,
            "content": content,
            "pair": options["pair"],
            "timeframe": options["timeframe"],
        }

    answer = st.session_state.get("ai_answer")
    if not answer:
        st.caption(
            "Нажмите кнопку — модель проверит сценарии и вернёт вердикт по каждому. "
            "Запрос уходит только по нажатию, автоматически ничего не отправляется."
        )
        return

    st.caption(f"Последний запрос: {answer['pair']} · {answer['timeframe']}")
    if not answer["ok"]:
        st.error(answer["content"])
        return

    verdicts = parse_ai_verdicts(answer["content"])
    if verdicts is None:
        st.warning("Модель ответила не в формате JSON, показываю текст как есть:")
        st.code(answer["content"][:2000])
        return

    rows = []
    for verdict in verdicts:
        confidence = verdict.get("confidence")
        rows.append({
            "№": verdict.get("index", "—"),
            "Вердикт": "✅ подходит" if verdict.get("valid") else "❌ отклонён",
            "Уверенность": "—" if confidence is None else f"{float(confidence) * 100:.0f}%",
            "Комментарий": verdict.get("comment", ""),
            "Что поправить": verdict.get("correction") or "—",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# =====================================================================
# ГРАФИК
# =====================================================================

def session_windows(df: pd.DataFrame, timezone: str, max_days: int = 10) -> list[dict]:
    """Границы торговых сессий, переведённые в часовой пояс графика.

    Рисуются только последние `max_days` дней: на дневном таймфрейме сессии
    всё равно перекрывают свечу целиком, а лишние фигуры замедляют график.
    """
    display = safe_zone(timezone)
    if display is None or df.empty:
        return []

    first = df["timestamp"].iloc[0].tz_convert(display)
    last = df["timestamp"].iloc[-1].tz_convert(display)
    start = max(first, last - pd.Timedelta(days=max_days)).normalize()
    # сессии рисуем только до последней свечи: иначе справа появляется
    # лишние сутки пустого места
    end = last

    windows = []
    for label, zone_name, opens, closes, color in SESSIONS:
        zone = safe_zone(zone_name)
        if zone is None:
            continue
        day = start
        while day <= end:
            begin = datetime.combine(day.date(), opens, tzinfo=zone).astimezone(display)
            finish = datetime.combine(day.date(), closes, tzinfo=zone).astimezone(display)
            windows.append({
                "label": label,
                "color": color,
                "start": begin,
                "end": finish,
            })
            day += pd.Timedelta(days=1)
    windows.sort(key=lambda w: w["start"])
    return windows


def hline_shape(value: float, color: str, dash: str = "dash", width: int = 1,
                yref: str = "y") -> dict:
    """Горизонтальная линия через всю область графика."""
    return dict(
        type="line",
        xref="x domain",
        yref=yref,
        x0=0,
        x1=1,
        y0=value,
        y1=value,
        line=dict(color=color, dash=dash, width=width),
        layer="below",
    )


def level_label(level: dict, side_ru: str) -> str:
    """Подпись уровня: цена, число касаний и средняя сила объединённых зон."""
    text = f"{side_ru} {fmt_price(level['price'])} · {level['touches']} касаний"
    zones = int(level.get("zones", 1))
    if zones > 1:
        text += f" ({zones} зоны, сила {level['touches'] / zones:.1f})"
    return text


def level_zone_shapes(level: dict, color: str, fill: str) -> list[dict]:
    """Уровень рисуем зоной: полоса от нижней границы скопления до верхней.

    Плюс тонкая линия по средней цене — она и считается ценой уровня.
    """
    return [
        dict(
            type="rect",
            xref="x domain",
            yref="y",
            x0=0,
            x1=1,
            y0=level["low"],
            y1=level["high"],
            fillcolor=fill,
            line_width=0,
            layer="below",
        ),
        hline_shape(level["price"], color, dash="dot", width=1),
    ]


def hline_annotation(value: float, text: str, color: str, position: str = "top left",
                     size: int = 10, yref: str = "y") -> dict:
    """Подпись к горизонтальной линии."""
    left = position.endswith("left")
    above = position.startswith("top")
    return dict(
        xref="paper",
        x=0 if left else 1,
        xanchor="left" if left else "right",
        yref=yref,
        y=value,
        yanchor="bottom" if above else "top",
        text=text,
        showarrow=False,
        font=dict(size=size, color=color),
    )


def liquidity_levels(
    bid_buckets: list[dict],
    ask_buckets: list[dict],
    top: int = 3,
    min_ratio: float = 1.8,
) -> list[dict]:
    """Уровни, где собрано больше всего ордеров.

    Берём самые крупные корзины стакана по каждому направлению и добавляем
    «пики» — корзины, которые заметно больше соседних.
    """
    result: list[dict] = []
    for side, levels in (("bid", bid_buckets), ("ask", ask_buckets)):
        if len(levels) < 3:
            continue
        ordered = sorted(levels, key=lambda item: item["price"])
        volumes = [item["volume"] for item in ordered]
        average = float(np.mean(volumes)) if volumes else 0.0

        chosen: dict[float, dict] = {}
        for item in sorted(ordered, key=lambda x: x["volume"], reverse=True)[:top]:
            chosen[item["price"]] = {
                "side": side,
                "price": float(item["price"]),
                "volume": float(item["volume"]),
                "ratio": float(item["volume"] / average) if average else 0.0,
                "kind": "крупнейшее скопление",
            }

        for index, item in enumerate(ordered):
            neighbours = volumes[max(0, index - 2):index] + volumes[index + 1:index + 3]
            neighbour_average = float(np.mean(neighbours)) if neighbours else 0.0
            if neighbour_average <= 0:
                continue
            ratio = item["volume"] / neighbour_average
            if ratio < min_ratio:
                continue
            current = chosen.get(item["price"])
            if current is None or ratio > current["ratio"]:
                chosen[item["price"]] = {
                    "side": side,
                    "price": float(item["price"]),
                    "volume": float(item["volume"]),
                    "ratio": float(ratio),
                    "kind": "пик относительно соседей",
                }

        result.extend(chosen.values())

    result.sort(key=lambda item: item["volume"], reverse=True)
    return result


def order_book_overlay(
    bid_buckets: list[dict],
    ask_buckets: list[dict],
    bucket: float,
    x_start,
    x_end,
    shapes: list[dict],
    annotations: list[dict],
    atr: float = 0.0,
) -> None:
    """Стакан: горизонтальные полосы справа от свечей, длина = объём заявок.

    Полосы стоят на своих реальных ценах и заданы в координатах графика
    (время по X, цена по Y), поэтому при сдвиге и масштабировании двигаются
    вместе с графиком, а при обновлении пересчитываются. Выравнивание — по
    правому краю, подписей у полос нет: объём виден по длине, крупнейшие
    скопления по каждой стороне выделены ярче.
    """
    levels = [(level, "bid") for level in bid_buckets] + [
        (level, "ask") for level in ask_buckets
    ]
    if not levels:
        return

    volumes = [level["volume"] for level, _ in levels]
    max_volume = max(volumes) if volumes else 1.0
    if max_volume <= 0:
        return

    # самые крупные скопления по каждой стороне подсвечиваем
    biggest = set()
    for side in ("bid", "ask"):
        side_levels = [(i, item) for i, (item, s) in enumerate(levels) if s == side]
        if side_levels:
            biggest.add(max(side_levels, key=lambda pair: pair[1]["volume"])[0])

    # стакан должен оставаться компактным: полосы узкие и с небольшим зазором
    half = max(bucket * 0.45, atr * 0.02) if atr > 0 else bucket * 0.45
    width = x_end - x_start

    for index, (level, side) in enumerate(levels):
        length = width * (level["volume"] / max_volume)
        length = max(length, width * 0.08)  # маленькие объёмы тоже должны быть видны

        bid_side = side == "bid"
        if index in biggest:
            fill = "rgba(0,230,118,0.85)" if bid_side else "rgba(255,82,82,0.85)"
            line = dict(color="white", width=1)
        else:
            fill = "rgba(0,230,118,0.40)" if bid_side else "rgba(255,82,82,0.40)"
            line = dict(color="rgba(255,255,255,0.30)", width=0.5)

        shapes.append(dict(
            type="rect",
            xref="x",
            yref="y",
            x0=x_end - length,
            x1=x_end,
            y0=level["price"] - half,
            y1=level["price"] + half,
            fillcolor=fill,
            line=line,
        ))

    annotations.append(dict(
        xref="x", yref="paper", x=x_start, y=1.0,
        xanchor="left", yanchor="bottom",
        text="ГРАФИК ЛИКВИДНОСТИ", showarrow=False,
        font=dict(size=10, color=COLORS["muted"]),
    ))

def plan_zones(
    x_start,
    x_end,
    entry_low: float,
    entry_high: float,
    stop: float,
    tp1: float,
    tp2: float,
    long_side: bool,
    shapes: list[dict],
    tp3: float | None = None,
) -> None:
    """Зоны и уровни сделки: вход, риск до стопа, прибыль до TP1, линии целей.

    Один общий код для плана сделки на графике и для сделки из журнала —
    раньше эти два места рисовались отдельно и расходились.
    """
    shapes.append(dict(
        type="rect", xref="x", yref="y",
        x0=x_start, x1=x_end, y0=entry_low, y1=entry_high,
        fillcolor="rgba(33,150,243,0.30)",
        line=dict(color="#2196f3", width=1),
        layer="below",
    ))

    risk_low, risk_high = sorted((stop, entry_low if long_side else entry_high))
    shapes.append(dict(
        type="rect", xref="x", yref="y",
        x0=x_start, x1=x_end, y0=risk_low, y1=risk_high,
        fillcolor="rgba(239,83,80,0.22)", line_width=0, layer="below",
    ))

    reward_low, reward_high = sorted((tp1, entry_high if long_side else entry_low))
    shapes.append(dict(
        type="rect", xref="x", yref="y",
        x0=x_start, x1=x_end, y0=reward_low, y1=reward_high,
        fillcolor="rgba(38,166,154,0.22)", line_width=0, layer="below",
    ))

    levels = [(stop, COLORS["bear"], "dash", 2), (tp1, COLORS["bull"], "dash", 2)]
    if abs(tp2 - tp1) > 1e-12:
        levels.append((tp2, "#80cbc4", "dot", 1))
    if tp3 is not None and abs(tp3 - tp2) > 1e-12:
        levels.append((tp3, "#4db6ac", "dot", 1))
    for value, color, dash, width in levels:
        shapes.append(dict(
            type="line", xref="x", yref="y",
            x0=x_start, x1=x_end, y0=value, y1=value,
            line=dict(color=color, width=width, dash=dash),
            layer="below",
        ))


def draw_trade_plan(
    candidates: list[dict],
    blocks: list[tuple],
    shapes: list[dict],
    annotations: list[dict],
    headers: list[str | None] | None = None,
) -> None:
    """Рисует сделки целиком: вход, стоп, TP1, TP2 и подписи с RR.

    Каждому сценарию выделяется свой блок справа от свечей, поэтому видно,
    как сделка должна отработать: где входить, где стоп и где цели.
    """
    if not candidates or not blocks:
        return

    many = len(candidates) > 1
    for number, (candidate, (x_start, x_end)) in enumerate(zip(candidates, blocks), 1):
        long_side = candidate["direction"] == "long"
        entry_low = float(candidate["zone_low"])
        entry_high = float(candidate["zone_high"])
        entry_mid = float(candidate["entry_mid"])
        stop = float(candidate["stop"])
        tp1 = float(candidate["take_profit_1"])
        tp2 = float(candidate["take_profit_2"])
        tp3 = float(candidate.get("take_profit_3") or tp2)
        same_target = abs(tp2 - tp1) < 1e-12

        plan_zones(x_start, x_end, entry_low, entry_high, stop, tp1, tp2,
                   long_side, shapes, tp3=tp3)

        direction_ru = "Лонг" if long_side else "Шорт"
        prefix = f"{number}. " if many else ""
        header = None if headers is None else headers[number - 1]
        if header is None:
            header = f"СДЕЛКА {prefix}({direction_ru}, RR {candidate['rr1']:.1f})"
        if header:
            annotations.append(dict(
                xref="x", yref="paper", x=x_start, y=1.0,
                xanchor="left", yanchor="bottom",
                text=header,
                showarrow=False,
                font=dict(size=10, color="#2196f3"),
            ))

        # подписи ставим у правого края блока сделки: слева приходит линия подхода
        labels = [
            (entry_mid, f"вход {fmt_price(entry_low)} – {fmt_price(entry_high)}",
             "#2196f3", "bottom"),
            (stop, f"стоп {fmt_price(stop)}", COLORS["bear"], "top"),
            (tp1, f"TP1 {fmt_price(tp1)} · RR {candidate['rr1']:.1f}",
             COLORS["bull"], "bottom"),
        ]
        if not same_target:
            labels.append((tp2, f"TP2 {fmt_price(tp2)} · RR {candidate['rr2']:.1f}",
                           "#80cbc4", "top"))
        if abs(tp3 - tp2) > 1e-12:
            labels.append((
                tp3,
                f"TP3 {fmt_price(tp3)} · RR {candidate.get('rr3', 0.0):.1f}",
                "#4db6ac", "top",
            ))
        for value, text, color, anchor in labels:
            annotations.append(dict(
                xref="x", yref="y", x=x_end, y=value,
                xanchor="right", yanchor=anchor,
                text=text, showarrow=False,
                bgcolor="rgba(14,17,23,0.75)",
                font=dict(size=10, color=color),
            ))


def draw_approach(
    direction: str,
    start_price: float,
    entry_price: float,
    x_start,
    x_end,
    shapes: list[dict],
    annotations: list[dict],
) -> None:
    """Продолжение линии веера до точки входа.

    Берём ту линию веера, которая совпадает с направлением сделки, и продолжаем
    её до уровня входа: получается участок «подход к входу».
    """
    color = COLORS["bull"] if direction == "long" else COLORS["bear"]
    shapes.append(dict(
        type="line", xref="x", yref="y",
        x0=x_start, y0=start_price, x1=x_end, y1=entry_price,
        line=dict(color=color, width=2), layer="below",
    ))
    annotations.append(dict(
        xref="x", yref="paper", x=x_start, y=1.0,
        xanchor="left", yanchor="bottom",
        text="ПОДХОД К ВХОДУ", showarrow=False,
        font=dict(size=10, color=COLORS["muted"]),
    ))
    annotations.append(dict(
        xref="x", yref="y",
        x=x_start + (x_end - x_start) * 0.5,
        y=(start_price + entry_price) / 2,
        xanchor="center", yanchor="middle",
        text=f"к входу {fmt_price(entry_price)}", showarrow=False,
        bgcolor="rgba(14,17,23,0.75)",
        font=dict(size=9, color=color),
    ))


def draw_journal_trade(
    trade: dict,
    span_end,
    shapes: list[dict],
    annotations: list[dict],
) -> None:
    """Показывает на графике сделку из журнала: зону входа, стоп и цели.

    Рисуется там, где сделка была на самом деле — по времени её добавления,
    поэтому видно, как цена шла к стопу и целям.
    """
    try:
        start = datetime.fromisoformat(trade["opened_at"])
    except (TypeError, ValueError):
        return

    end = span_end if span_end is not None and span_end > start else start + timedelta(hours=6)
    entry_low = float(trade.get("entry_low", trade["entry_mid"]))
    entry_high = float(trade.get("entry_high", trade["entry_mid"]))
    long_side = trade["direction"] == "long"
    stop = float(trade["stop"])
    tp1 = float(trade["tp1"])
    tp2 = float(trade["tp2"])
    tp3 = float(trade.get("tp3") or 0.0) or None

    # зоны и уровни — тем же кодом, что и план сделки на графике
    plan_zones(start, end, entry_low, entry_high, stop, tp1, tp2, long_side,
               shapes, tp3=tp3)

    for price, color, title in (
        (stop, COLORS["bear"], "стоп"),
        (tp1, COLORS["bull"], "TP1"),
        (tp2, "#80cbc4", "TP2"),
        (tp3, "#4db6ac", "TP3"),
    ):
        if price is None:
            continue
        annotations.append(dict(
            xref="x", yref="y", x=start, y=price,
            xanchor="left", yanchor="bottom",
            text=f"{title} {fmt_price(price)}", showarrow=False,
            bgcolor="rgba(14,17,23,0.8)", font=dict(size=9, color=color),
        ))

    annotations.append(dict(
        xref="x", yref="paper", x=start, y=0.965,
        xanchor="left", yanchor="bottom",
        text=f"СДЕЛКА ИЗ ЖУРНАЛА · итог: {trade.get('status', TRADE_WAIT)}",
        showarrow=False,
        font=dict(size=10, color="#2196f3"),
    ))


@st.cache_data(ttl=15, show_spinner=False)
def create_chart(
    df: pd.DataFrame,
    info: dict,
    title: str,
    supports: list[dict],
    resistances: list[dict],
    zones: list[dict],
    bos_events: list[dict],
    sessions: list[dict],
    book: dict,
    options: dict,
    uirevision: str,
    forecast: dict | None = None,
) -> go.Figure:
    """Собирает свечной график со всей разметкой.

    Важно: все фигуры складываются в список и назначаются одним присваиванием.
    Если добавлять их по одной (`add_shape`, `add_hline`, `add_vrect`), Plotly
    каждый раз перебирает уже добавленные фигуры — на 300 фигурах это больше
    минуты вместо долей секунды.
    """
    fig = go.Figure()
    shapes: list[dict] = []
    annotations: list[dict] = []

    has_indicators = bool(options.get("show_indicators")) and {
        "rsi_14", "macd", "macd_signal", "macd_hist"
    }.issubset(df.columns)

    # сетка всегда создаётся через make_subplots: иначе Plotly не принимает
    # обращение к строкам (row/col) при обновлении осей
    if has_indicators:
        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=[0.62, 0.19, 0.19],
        )
    else:
        fig = make_subplots(rows=1, cols=1)

    fig.add_trace(
        go.Candlestick(
            x=df["timestamp"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="Свечи",
            increasing_line_color=COLORS["bull"],
            decreasing_line_color=COLORS["bear"],
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["timestamp"], y=df["ema_20"], mode="lines", name="EMA 20",
            line=dict(color=COLORS["ema_fast"], width=1),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"], y=df["ema_50"], mode="lines", name="EMA 50",
            line=dict(color=COLORS["ema_slow"], width=1),
        )
    )

    last_time = df["timestamp"].iloc[-1]
    step = pd.Timedelta(seconds=900)
    if len(df) > 1:
        step = df["timestamp"].iloc[-1] - df["timestamp"].iloc[-2]

    # ---- правая часть: веер, подход к входу, сделка, а стакан — самым правым ----
    cursor = last_time

    def next_block(width_candles: float, gap: float = 0.6) -> tuple:
        """Выделяет следующий блок справа от свечей."""
        nonlocal cursor
        start = cursor + step * gap
        end = start + step * width_candles
        cursor = end
        return start, end

    plans = options.get("trade_plans", []) if options.get("show_trade_plan") else []
    has_forecast = bool(options.get("show_forecast") and forecast)
    has_book = bool(options.get("show_book") and book.get("bid_buckets"))

    forecast_block = next_block(options.get("forecast_candles", 12.0)) if has_forecast else None

    # веер строится от последней свечи на графике: ориентиры расчёта сдвигаем
    # на разницу между её закрытием и исторической ценой расчёта
    fan_start_price = float(info.get("last") or df["close"].iloc[-1])
    fan_delta = fan_start_price - float(forecast["price"]) if forecast else 0.0

    # линия подхода продолжает линию веера того направления, которое совпадает
    # со сделкой, и доводит её до уровня входа
    approach_block = None
    approach_start_price = None
    if plans and forecast_block is not None:
        approach_block = next_block(options.get("approach_candles", 8.0))
        first = plans[0]
        approach_target = (
            forecast["target_up"] if first["direction"] == "long" else forecast["target_down"]
        )
        approach_start_price = approach_target + fan_delta

    # сделка начинается ровно там, где закончился подход
    plan_blocks: list[tuple] = []
    for index, _ in enumerate(plans):
        if index == 0 and approach_block is not None:
            start = approach_block[1]
            end = start + step * options.get("trade_candles", 14.0)
            cursor = end
            plan_blocks.append((start, end))
        else:
            plan_blocks.append(next_block(options.get("trade_candles", 14.0)))

    # стакан — дальше всех блоков справа, узкий и компактный
    book_block = next_block(6.0) if has_book else None

    plan_headers: list[str | None] = [None] * len(plans)
    picked = options.get("picked_candidate")
    if picked and plans:
        direction_ru = "Лонг" if picked["direction"] == "long" else "Шорт"
        plan_headers[0] = f"ВЫБРАННЫЙ СЦЕНАРИЙ ({direction_ru}, RR {picked['rr1']:.1f})"
    forecast_header = "ВАРИАНТЫ ДВИЖЕНИЯ"

    # --- торговые сессии ---
    if options["show_sessions"]:
        labeled: set[str] = set()
        for session in sessions:
            shapes.append(dict(
                type="rect",
                xref="x",
                yref="y domain",
                x0=session["start"],
                x1=session["end"],
                y0=0,
                y1=1,
                fillcolor=session["color"],
                opacity=0.07,
                line_width=0,
                layer="below",
            ))
            if session["label"] not in labeled:
                labeled.add(session["label"])
                annotations.append(dict(
                    xref="x",
                    yref="y domain",
                    x=session["start"],
                    y=1,
                    xanchor="left",
                    yanchor="top",
                    text=session["label"],
                    showarrow=False,
                    font=dict(size=9, color=session["color"]),
                ))

    # --- зоны FVG ---
    # крупные имбалансы видно всегда; те, что стоят у уровня, подсвечены ярче
    if options["show_fvg"]:
        atr_zone = float(df["atr_14"].iloc[-1]) if "atr_14" in df.columns else 0.0
        if not np.isfinite(atr_zone):
            atr_zone = 0.0
        min_height = float(options.get("fvg_min_height_atr", 0.5)) * atr_zone

        # чтобы график не тормозил, рисуем самые значимые зоны: сначала у уровней,
        # потом самые крупные
        visible_zones = [z for z in zones if z.get("near_level")]
        if min_height > 0:
            others = [z for z in zones if not z.get("near_level") and z["height"] >= min_height]
            others.sort(key=lambda z: z["height"], reverse=True)
            visible_zones += others
        visible_zones = sorted(visible_zones, key=lambda z: z["start"])
        limit = int(options.get("fvg_max_drawn", 14))
        if len(visible_zones) > limit:
            attached_first = [z for z in visible_zones if z.get("near_level")]
            rest = sorted(
                (z for z in visible_zones if not z.get("near_level")),
                key=lambda z: z["height"], reverse=True,
            )
            visible_zones = sorted(
                (attached_first + rest)[:limit], key=lambda z: z["start"]
            )

        for zone in visible_zones:
            attached = bool(zone.get("near_level"))
            bullish = zone["type"] == "bullish"
            if attached:
                fill = "rgba(0,230,118,0.20)" if bullish else "rgba(255,82,82,0.20)"
                color = COLORS["bull"] if bullish else COLORS["bear"]
            else:
                fill = "rgba(120,144,156,0.10)"
                color = "rgba(120,144,156,0.55)"

            shapes.append(dict(
                type="rect",
                xref="x",
                yref="y",
                x0=zone["start"],
                x1=last_time,
                y0=zone["low"],
                y1=zone["high"],
                fillcolor=fill,
                line=dict(color=color, width=1, dash="dot" if not attached else "solid"),
                layer="below",
            ))

            big = atr_zone and zone["height"] >= atr_zone * 2
            if attached or big or zone.get("htf"):
                annotations.append(dict(
                    xref="x", yref="y", x=zone["start"], y=zone["high"],
                    xanchor="left", yanchor="bottom",
                    text=(fvg_label(zone, atr_zone) if attached or zone.get("htf")
                          else f"{fvg_label(zone, atr_zone)} · до уровня "
                               f"{zone['distance_atr']:.1f} ATR"),
                    showarrow=False,
                    bgcolor="rgba(14,17,23,0.7)",
                    font=dict(size=9, color=color if (attached or zone.get("htf"))
                              else "rgba(158,158,158,0.95)"),
                ))

    # --- фракталы ---
    # --- фракталы на графике не рисуем: они путались с планом сделки,
    #     но расчёт фракталов остаётся — на нём держатся уровни и структура ---

    # --- уровни поддержки и сопротивления (подписи слева, справа место
    #     нужно для стакана и плана сделки) ---
    if options["show_levels"]:
        for levels, title, color, fill, position in (
            (supports, "Поддержка", COLORS["support"], "rgba(0,230,118,0.13)", "bottom left"),
            (resistances, "Сопротивление", COLORS["resistance"],
             "rgba(255,82,82,0.13)", "top left"),
        ):
            for level in levels:
                shapes.extend(level_zone_shapes(level, color, fill))
                annotations.append(hline_annotation(
                    level["price"], level_label(level, title), color, position
                ))

    # --- слом структуры ---
    if options["show_bos"]:
        for event in bos_events:
            bullish = event["type"] == "bullish"
            color = COLORS["bull"] if bullish else COLORS["bear"]
            shapes.append(dict(
                type="line",
                xref="x",
                yref="y",
                x0=event["swing_timestamp"],
                x1=event["break_timestamp"],
                y0=event["level"],
                y1=event["level"],
                line=dict(color=color, width=2, dash="dot"),
            ))
            annotations.append(dict(
                xref="x",
                yref="y",
                x=event["break_timestamp"],
                y=event["level"],
                text=("BOS ↑" if bullish else "BOS ↓") + f" {fmt_price(event['level'])}",
                showarrow=True,
                arrowhead=0,
                ax=0,
                ay=-25 if bullish else 25,
                axref="pixel",
                ayref="pixel",
                font=dict(size=10, color=color),
            ))

    # --- текущая цена ---
    shapes.append(hline_shape(info["last"], "#ffffff", dash="dot"))
    annotations.append(hline_annotation(
        info["last"], fmt_price(info["last"]), "#ffffff", "top left"
    ))

    # --- стакан: полосы, привязанные к графику по цене и времени ---
    if book_block:
        atr_value = float(df["atr_14"].iloc[-1]) if "atr_14" in df.columns else 0.0
        if not np.isfinite(atr_value):
            atr_value = 0.0
        order_book_overlay(
            book.get("bid_buckets", []),
            book.get("ask_buckets", []),
            book.get("bucket", 0.0),
            book_block[0],
            book_block[1],
            shapes,
            annotations,
            atr=atr_value,
        )

    # --- веер направлений с вероятностями ---
    if forecast_block:
        draw_forecast(
            fig,
            forecast,
            last_time,
            forecast_block[1],
            annotations,
            header=forecast_header,
            start_price=fan_start_price,
            header_x=forecast_block[0],
        )

    # --- продолжение линии веера до точки входа ---
    if approach_block and plans and approach_start_price is not None:
        draw_approach(
            plans[0]["direction"],
            approach_start_price,
            float(plans[0]["entry_mid"]),
            approach_block[0],
            approach_block[1],
            shapes,
            annotations,
        )

    # --- сама сделка с рисунком риск/прибыль ---
    if plan_blocks:
        draw_trade_plan(plans, plan_blocks, shapes, annotations, headers=plan_headers)

    # --- выбранная сделка из журнала (показывается там, где была) ---
    journal_trade = options.get("journal_trade")
    if journal_trade:
        draw_journal_trade(
            journal_trade, options.get("journal_trade_end"), shapes, annotations
        )

    # --- RSI и MACD в отдельных панелях ---
    if has_indicators:
        first_time = df["timestamp"].iloc[0]
        line_span = [first_time, last_time]

        fig.add_trace(
            go.Scatter(
                x=df["timestamp"], y=df["rsi_14"], mode="lines", name="RSI 14",
                line=dict(color="#ba68c8", width=1),
            ),
            row=2, col=1,
        )
        for level, color in ((70, COLORS["resistance"]), (30, COLORS["support"])):
            fig.add_trace(
                go.Scatter(
                    x=line_span, y=[level, level], mode="lines", showlegend=False,
                    hoverinfo="skip", line=dict(color=color, dash="dot", width=1),
                ),
                row=2, col=1,
            )

        histogram_colors = [
            COLORS["bull"] if value >= 0 else COLORS["bear"] for value in df["macd_hist"]
        ]
        fig.add_trace(
            go.Bar(
                x=df["timestamp"], y=df["macd_hist"], name="Гистограмма MACD",
                marker_color=histogram_colors, opacity=0.6,
            ),
            row=3, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"], y=df["macd"], mode="lines", name="MACD",
                line=dict(color=COLORS["ema_fast"], width=1),
            ),
            row=3, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"], y=df["macd_signal"], mode="lines", name="Сигнальная",
                line=dict(color=COLORS["ema_slow"], width=1),
            ),
            row=3, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=line_span, y=[0, 0], mode="lines", showlegend=False,
                hoverinfo="skip", line=dict(color=COLORS["muted"], dash="dot", width=1),
            ),
            row=3, col=1,
        )

    fig.update_layout(
        title=title,
        template="plotly_dark",
        # высота уменьшена: на широком экране график выглядел слишком растянутым
        height=720 if has_indicators else 610,
        # uirevision сохраняет масштаб и положение при обновлении графика,
        # но сбрасывает их при смене пары или таймфрейма
        uirevision=uirevision,
        hovermode="x",  # легче для браузера, чем «x unified»: меньше лагов при движении
        dragmode="pan",
        transition=dict(duration=0),  # без анимации при каждом обновлении
        margin=dict(l=20, r=20, t=60, b=20),
        legend=dict(orientation="h", y=1.02, x=0),
        shapes=shapes,
        annotations=annotations,
    )
    if has_indicators:
        fig.update_xaxes(rangeslider_visible=False, row=1, col=1)
        fig.update_xaxes(title_text="Время", row=3, col=1)
        fig.update_yaxes(title_text="Цена", row=1, col=1)
        fig.update_yaxes(title_text="RSI", range=[0, 100], tickvals=[30, 50, 70],
                         row=2, col=1)
        fig.update_yaxes(title_text="MACD", row=3, col=1)
    else:
        fig.update_xaxes(rangeslider_visible=False, title_text="Время", row=1, col=1)
        fig.update_yaxes(title_text="Цена", row=1, col=1)

    # вертикальный масштаб: свечи плюс то, что нужно для сделки (план, веер,
    # выбранная сделка из журнала). Далёкие зоны FVG растянуть график не могут —
    # они просто обрезаются по краям, иначе свечи сжимаются в полоску.
    y_low = float(df["low"].min())
    y_high = float(df["high"].max())
    extras: list[float] = []
    for candidate, _ in zip(plans, plan_blocks):
        extras += [float(candidate["stop"]), float(candidate["take_profit_2"])]
        extras += [float(candidate["take_profit_1"]), float(candidate["entry_mid"])]
        if candidate.get("take_profit_3"):
            extras.append(float(candidate["take_profit_3"]))
    if journal_trade:
        extras += [float(journal_trade["stop"]), float(journal_trade["tp2"])]
        extras += [float(journal_trade["tp1"]), float(journal_trade["entry_mid"])]
        if journal_trade.get("tp3"):
            extras.append(float(journal_trade["tp3"]))
    if forecast:
        extras += [forecast["target_up"], forecast["target_down"]]
        extras += [forecast["flat_low"], forecast["flat_high"]]
    if extras:
        span = y_high - y_low
        limit = span * 0.6  # не больше 60% добавки в каждую сторону
        y_low = min(y_low, max(min(extras), y_low - limit))
        y_high = max(y_high, min(max(extras), y_high + limit))
    padding = (y_high - y_low) * 0.05
    fig.update_yaxes(
        range=[y_low - padding, y_high + padding],
        tickformat=price_tick_format((y_low + y_high) / 2),
        row=1, col=1,
    )

    # справа оставляем место под блоки стакана, плана сделки и вероятностей
    span = last_time - df["timestamp"].iloc[0]
    right_edge = max(cursor + step, last_time + span * 0.06)
    fig.update_xaxes(range=[df["timestamp"].iloc[0], right_edge], row=1, col=1)
    return fig


# =====================================================================
# ЖУРНАЛ СДЕЛОК И ВИНРЕЙТ
# =====================================================================

JOURNAL_FILE = Path(__file__).resolve().parent / "trades.json"
TRADE_DIR = Path(__file__).resolve().parent / "trade_situation"

TRADE_WAIT = "ждём вход"
TRADE_ACTIVE = "в работе"
TRADE_TP1 = "1 тейк"
TRADE_TP2 = "2 тейка"
TRADE_TP3 = "3 тейка"
TRADE_SL = "стоп"
TRADE_BE = "БУ"
# «1 тейк» и «2 тейка» уже считаются результатом, но сделка может дойти дальше
# (до TP2/TP3) или вернуться в безубыток, поэтому пересчёт продолжается.
FINISHED_STATUSES = (TRADE_TP3, TRADE_SL, TRADE_BE)
RESULT_ORDER = (TRADE_TP1, TRADE_TP2, TRADE_TP3, TRADE_SL, TRADE_BE)


def _backfill_rr(trade: dict) -> dict:
    """Досчитывает недостающие rr1/rr2/rr3 из цен, если их нет в файле.

    Старые сделки могли сохраниться без rr2/rr3 (раньше они не записывались).
    Считаем по входу, стопу и целям, чтобы калькулятор прибыли работал верно.
    """
    try:
        entry = float(trade.get("entry_mid", 0) or 0)
        stop = float(trade.get("stop", 0) or 0)
        risk = abs(entry - stop)
    except (TypeError, ValueError):
        return trade
    if risk <= 0:
        return trade

    def rr_for(key: str, tp_key: str) -> None:
        if trade.get(key) is None:
            tp = float(trade.get(tp_key, entry) or entry)
            trade[key] = abs(tp - entry) / risk

    rr_for("rr1", "tp1")
    rr_for("rr2", "tp2")
    rr_for("rr3", "tp3")
    return trade


def load_journal() -> list[dict]:
    """Читает журнал сделок из файла рядом с приложением."""
    if not JOURNAL_FILE.is_file():
        return []
    try:
        data = json.loads(JOURNAL_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [_backfill_rr(item) for item in data if isinstance(item, dict)]


def save_journal(trades: list[dict]) -> None:
    """Сохраняет журнал сделок."""
    try:
        JOURNAL_FILE.write_text(
            json.dumps(trades, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:
        st.warning("Не удалось сохранить журнал сделок: файл занят или недоступен.")


def trade_signature(trade: dict) -> str:
    """Подпись сделки, чтобы не добавлять одну и ту же дважды."""
    return "|".join((
        str(trade.get("symbol")),
        str(trade.get("timeframe")),
        str(trade.get("direction")),
        f"{float(trade.get('entry_mid', 0)):.6f}",
        f"{float(trade.get('stop', 0)):.6f}",
        f"{float(trade.get('tp1', 0)):.6f}",
    ))


def add_marked_trades(candidates: list[dict], options: dict) -> int:
    """Добавляет отмеченные сценарии в журнал. Возвращает число новых.

    На вход идут сами кандидаты (у них есть и пара, и таймфрейм), поэтому
    работает и для графика, и для сканера всех пар.
    """
    trades = load_journal()
    known = {trade_signature(trade) for trade in trades}
    added = 0

    for candidate in candidates:
        try:
            symbol = candidate.get("symbol") or options["symbol"]
            pair = candidate.get("pair") or next(
                (name for name, value in PAIRS.items() if value == symbol), symbol
            )
            trade = {
                "symbol": symbol,
                "pair": pair,
                "exchange_id": options["exchange_id"],
                "timeframe": candidate.get("timeframe") or options["timeframe"],
                "direction": candidate["direction"],
                "entry_mid": float(candidate["entry_mid"]),
                "entry_low": float(candidate["zone_low"]),
                "entry_high": float(candidate["zone_high"]),
                "stop": float(candidate["stop"]),
                "tp1": float(candidate["take_profit_1"]),
                "tp2": float(candidate["take_profit_2"]),
                "tp3": float(candidate.get("take_profit_3") or 0.0),
                "rr1": float(candidate["rr1"]),
                "rr2": float(candidate["rr2"]),
                "rr3": float(candidate.get("rr3", 0.0)),
                "opened_at": datetime.now(ZoneInfo(options["timezone"])).isoformat(),
                "timezone": options["timezone"],
                "status": TRADE_WAIT,
                "manual_result": "",
            }
        except (KeyError, TypeError, ValueError):
            continue

        signature = trade_signature(trade)
        if signature in known:
            continue
        known.add(signature)
        trades.append(trade)
        added += 1

    if added:
        save_journal(trades)
    return added


def fetch_candles_chunked(
    exchange_id: str,
    symbol: str,
    timeframe: str,
    since_ms: int,
    timezone: str,
) -> pd.DataFrame:
    """Свечи от указанного момента до сейчас, кусками по 1000 штук.

    Биржа отдаёт не больше 1000 свечей за запрос, поэтому после долгой паузы
    (сайт был закрыт) история докачивается несколькими запросами — иначе часть
    пути сделки потерялась бы и итог посчитался бы неверно.
    """
    exchange = get_exchange(exchange_id)
    now_ms = int(datetime.now(ZoneInfo(timezone)).timestamp() * 1000)

    frames: list[pd.DataFrame] = []
    cursor = since_ms
    for _ in range(8):  # не больше восьми запросов на одну сделку
        try:
            rows = exchange.fetch_ohlcv(
                symbol=symbol, timeframe=timeframe, since=cursor, limit=1000
            )
        except Exception:  # noqa: BLE001 - при сбое сети пропускаем пересчёт
            break
        if not rows:
            break

        frames.append(pd.DataFrame(
            rows, columns=["timestamp", "open", "high", "low", "close", "volume"]
        ))
        last_ms = int(rows[-1][0])
        if len(rows) < 1000 or last_ms >= now_ms:
            break
        cursor = last_ms + 1  # докачиваем следующий кусок

    if not frames:
        return pd.DataFrame()

    frame = pd.concat(frames, ignore_index=True)
    frame = frame.drop_duplicates(subset="timestamp").sort_values("timestamp")
    frame["timestamp"] = pd.to_datetime(
        frame["timestamp"], unit="ms", utc=True
    ).dt.tz_convert(timezone)
    return frame[["timestamp", "open", "high", "low", "close"]].reset_index(drop=True)


@st.cache_data(ttl=30, show_spinner=False)
def candles_since(
    exchange_id: str,
    symbol: str,
    timeframe: str,
    since_iso: str,
    timezone: str,
) -> pd.DataFrame:
    """Свечи с момента добавления сделки — для проверки стопа и целей."""
    try:
        since = datetime.fromisoformat(since_iso)
    except (TypeError, ValueError):
        return pd.DataFrame()
    return fetch_candles_chunked(
        exchange_id, symbol, timeframe, int(since.timestamp() * 1000), timezone
    )


@st.cache_data(ttl=120, show_spinner=False)
def trade_candles(
    exchange_id: str,
    symbol: str,
    timeframe: str,
    start_iso: str,
    timezone: str,
    before_candles: int = 100,
) -> pd.DataFrame:
    """Свечи для показа сделки: `before_candles` свечей до входа и весь её путь."""
    try:
        start = datetime.fromisoformat(start_iso)
    except (TypeError, ValueError):
        return pd.DataFrame()

    minutes = TIMEFRAME_MINUTES.get(timeframe, 30)
    back = timedelta(minutes=minutes * before_candles)
    return fetch_candles_chunked(
        exchange_id, symbol, timeframe,
        int((start - back).timestamp() * 1000), timezone,
    )


def render_trade_image(
    trade: dict,
    frame: pd.DataFrame,
    width: int = 1100,
    height: int = 520,
    before_candles: int = 100,
) -> bytes:
    """Рисует снимок сделки в PNG: свечи, зоны входа, стоп и цели.

    На картинке видно `before_candles` свечей до входа и весь путь сделки —
    так же, как это выглядело на графике.
    """
    if frame.empty:
        return b""

    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("segoeui.ttf", 14)
        font_bold = ImageFont.truetype("segoeuib.ttf", 16)
        font_small = ImageFont.truetype("segoeui.ttf", 12)
    except OSError:  # noqa: BLE001 - если шрифта нет, берём встроенный
        font = font_bold = font_small = ImageFont.load_default()

    background = (14, 17, 23)
    grid = (35, 42, 54)
    text_color = (230, 237, 243)
    muted = (158, 158, 158)
    bull = (38, 166, 154)
    bear = (239, 83, 80)

    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image, "RGBA")

    left, right, top, bottom = 16, width - 96, 52, height - 26

    entry = float(trade["entry_mid"])
    entry_low = float(trade.get("entry_low", entry))
    entry_high = float(trade.get("entry_high", entry))
    stop = float(trade["stop"])
    tp1 = float(trade["tp1"])
    tp2 = float(trade["tp2"])
    long_side = trade["direction"] == "long"

    prices = [low for low in frame["low"]] + [high for high in frame["high"]]
    price_low = min(min(prices), min(entry_low, stop, tp1, tp2))
    price_high = max(max(prices), max(entry_high, stop, tp1, tp2))
    margin = (price_high - price_low) * 0.06 or 1.0
    price_low -= margin
    price_high += margin

    count = len(frame)
    step = (right - left) / max(count, 1)

    def x_of(index: int) -> float:
        return left + step * (index + 0.5)

    def y_of(price: float) -> float:
        return top + (price_high - price) / (price_high - price_low) * (bottom - top)

    # сетка и подписи цены
    for fraction in range(6):
        price = price_low + (price_high - price_low) * fraction / 5
        y = y_of(price)
        draw.line([(left, y), (right, y)], fill=grid, width=1)
        draw.text((right + 8, y - 7), fmt_price(price), fill=muted, font=font_small)

    # уровень входа в сделку (вертикальная линия)
    opened = frame["timestamp"].iloc[0]
    entry_index = 0
    try:
        opened_at = datetime.fromisoformat(trade["opened_at"])
        for index, moment in enumerate(frame["timestamp"]):
            if moment >= opened_at:
                entry_index = index
                break
            entry_index = index
    except (TypeError, ValueError):
        entry_index = min(len(frame) - 1, before_candles)

    x_entry = x_of(entry_index)
    draw.line([(x_entry, top), (x_entry, bottom)], fill=(255, 255, 255, 120), width=1)

    # зона входа
    zone_top, zone_bottom = y_of(entry_high), y_of(entry_low)
    draw.rectangle([left, zone_top, right, zone_bottom], fill=(33, 150, 243, 60),
                   outline=(33, 150, 243, 160))

    # зона риска и зона прибыли
    risk_top, risk_bottom = sorted((y_of(stop), y_of(entry_low if long_side else entry_high)))
    draw.rectangle([left, risk_top, right, risk_bottom], fill=(239, 83, 80, 45))
    reward_top, reward_bottom = sorted(
        (y_of(tp1), y_of(entry_high if long_side else entry_low))
    )
    draw.rectangle([left, reward_top, right, reward_bottom], fill=(38, 166, 154, 45))

    # свечи
    body_half = max(step * 0.35, 1.0)
    for index, row in enumerate(frame.itertuples()):
        x = x_of(index)
        color = bull if float(row.close) >= float(row.open) else bear
        draw.line([(x, y_of(row.high)), (x, y_of(row.low))], fill=color, width=1)
        top_body = y_of(max(float(row.open), float(row.close)))
        bottom_body = y_of(min(float(row.open), float(row.close)))
        draw.rectangle(
            [x - body_half, top_body, x + body_half, max(bottom_body, top_body + 1)],
            fill=color,
        )

    # уровни стопа и целей
    levels = (
        (stop, bear, "стоп"),
        (tp1, bull, "TP1"),
        (tp2, (128, 203, 196), "TP2"),
    )
    extra_tp3 = trade.get("tp3")
    if extra_tp3:
        levels = levels + ((float(extra_tp3), (77, 182, 172), "TP3"),)
    for price, color, title in levels:
        y = y_of(price)
        dash = 10
        position = left
        while position < right:
            draw.line([(position, y), (min(position + dash, right), y)], fill=color, width=2)
            position += dash * 2
        # подпись слева, чтобы не наезжать на шкалу цен
        caption = f"{title} {fmt_price(price)}"
        box = draw.textbbox((left + 8, y - 7), caption, font=font_small)
        draw.rectangle([box[0] - 4, box[1] - 2, box[2] + 4, box[3] + 2],
                       fill=(14, 17, 23, 215))
        draw.text((left + 8, y - 7), caption, fill=color, font=font_small)

    # заголовок и итог
    direction_ru = "Лонг" if long_side else "Шорт"
    result = trade.get("status", TRADE_WAIT)
    title = (f"{trade.get('pair')} · {trade.get('timeframe')} · {direction_ru} · "
             f"вход {fmt_price(entry)}")
    moment = str(trade.get("opened_at", ""))[:16].replace("T", " ")
    draw.text((left, 14), title, fill=text_color, font=font_bold)
    draw.text((left, 33), f"добавлена {moment} · {before_candles} свечей до входа",
              fill=muted, font=font_small)

    result_color = bull if result in (TRADE_TP1, TRADE_TP2, TRADE_TP3) else (
        bear if result == TRADE_SL else (200, 200, 200))
    result_text = f"ИТОГ: {result.upper()}"
    box = draw.textbbox((0, 0), result_text, font=font_bold)
    draw.text((right - (box[2] - box[0]), 14), result_text, fill=result_color, font=font_bold)

    # время первой и последней свечи
    draw.text((left, height - 20),
              frame["timestamp"].iloc[0].strftime("%d.%m %H:%M"), fill=muted, font=font_small)
    last_label = frame["timestamp"].iloc[-1].strftime("%d.%m %H:%M")
    draw.text((right - 58, height - 20), last_label, fill=muted, font=font_small)

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@st.cache_data(ttl=60, show_spinner=False)
def trade_snapshot_bytes(trade: dict, before_candles: int = 100) -> bytes:
    """PNG с ходом сделки: 100 свечей до входа и весь путь после него."""
    frame = trade_candles(
        trade.get("exchange_id", "bybit"),
        trade["symbol"],
        trade["timeframe"],
        trade["opened_at"],
        trade.get("timezone", "UTC"),
        before_candles,
    )
    if frame.empty:
        return b""
    return render_trade_image(trade, frame, before_candles=before_candles)


def trade_file_name(trade: dict) -> str:
    """Имя файла снимка: пара, таймфрейм, направление, время и итог."""
    pair = str(trade.get("pair", "pair")).replace("/", "-")
    moment = str(trade.get("opened_at", ""))[:16].replace("T", "_").replace(":", "-")
    result = str(trade.get("status", "")).replace(" ", "_")
    return f"{pair}_{trade.get('timeframe')}_{trade.get('direction')}_{moment}_{result}.png"


def save_trade_snapshot(trade: dict) -> str | None:
    """Сохраняет снимок завершённой сделки в папку trade_situation."""
    image = trade_snapshot_bytes(trade)
    if not image:
        return None

    try:
        TRADE_DIR.mkdir(exist_ok=True)
        name = trade_file_name(trade)
        (TRADE_DIR / name).write_bytes(image)
    except OSError:
        return None

    previous = trade.get("snapshot")
    if previous and previous != name:
        try:  # убираем старый снимок, если итог изменился (например 1 тейк -> 2 тейка)
            (TRADE_DIR / previous).unlink(missing_ok=True)
        except OSError:
            pass
    return name


def evaluate_trade(trade: dict) -> dict:
    """Пересчитывает статус сделки по свечам — целиком, от самого начала.

    Статус не «накапливается», а каждый раз считается заново по свечам после
    добавления сделки. Поэтому случайная ошибка прошлого расчёта не застревает
    навсегда, а порядок событий восстанавливается верно:

      * пока цена не была в зоне входа — «ждём вход»;
      * свеча, в которой цена вошла в зону, только открывает сделку: её размах
        не засчитывается как достижение цели (внутри свечи порядок неизвестен);
      * до TP1: стоп → «стоп», TP1 → «1 тейк»;
      * после TP1 (стоп в безубытке): TP2 → «2 тейка», возврат к входу → «БУ»;
      * после TP2: TP3 → «3 тейка», возврат к входу → «БУ».
    """
    if trade.get("manual_result"):
        trade["status"] = trade["manual_result"]
        return trade
    if trade.get("status") in FINISHED_STATUSES:
        return trade

    frame = candles_since(
        trade.get("exchange_id", "bybit"),
        trade["symbol"],
        trade["timeframe"],
        trade["opened_at"],
        trade.get("timezone", "UTC"),
    )
    if frame.empty:
        return trade

    long_side = trade["direction"] == "long"
    entry = float(trade["entry_mid"])
    entry_low = float(trade.get("entry_low", entry))
    entry_high = float(trade.get("entry_high", entry))
    stop = float(trade["stop"])
    tp1 = float(trade["tp1"])
    tp2 = float(trade["tp2"])
    tp3 = float(trade.get("tp3") or tp2)

    status = TRADE_WAIT
    entered = False
    phase = 0  # 0 — до TP1, 1 — после TP1, 2 — после TP2

    for row in frame.itertuples():
        high, low = float(row.high), float(row.low)

        if not entered:
            touched = low <= entry_high if long_side else high >= entry_low
            if touched:
                entered = True
                status = TRADE_ACTIVE
            continue  # свеча входа только открывает сделку

        # Приоритет в свече: стоп (только до TP1) → цели по порядку → безубыток.
        # Одна свеча может пройти несколько целей подряд, если её размах это
        # покрывает (например, дотянуться сразу до TP2 и TP3).
        if phase == 0:
            hit_stop = low <= stop if long_side else high >= stop
            if hit_stop:
                status = TRADE_SL
                break
            hit_tp1 = high >= tp1 if long_side else low <= tp1
            if hit_tp1:
                phase = 1
                status = TRADE_TP1

        if phase == 1:
            hit_tp2 = high >= tp2 if long_side else low <= tp2
            if hit_tp2:
                phase = 2
                status = TRADE_TP2
            else:
                returned = low <= entry if long_side else high >= entry
                if returned:
                    status = TRADE_BE
                    break

        if phase == 2:
            hit_tp3 = high >= tp3 if long_side else low <= tp3
            if hit_tp3:
                status = TRADE_TP3
                break
            # после TP2 два тейка уже взяты: возврат к входу не «отменяет» их,
            # поэтому остаёмся на «2 тейка» и ждём TP3 дальше

    trade["status"] = status
    return trade


def expire_waiting_trades(trades: list[dict], options: dict) -> tuple[list[dict], list[str]]:
    """Убирает «ждём вход» сделки, от которых цена ушла далеко в обратную сторону.

    Трогает ТОЛЬКО сделки в ожидании входа. «В работе» и дальше (тейки, стоп,
    БУ) не трогаем — за ними продолжает следить трекер.

    Логика «ушла от сценария»:
      * лонг — зона входа ниже цены, ждём возврата вниз; если цена поднялась
        ВЫШЕ зоны дальше порога (в ATR) — сценарий мёртв, удаляем;
      * шорт — наоборот: если цена упала НИЖЕ зоны дальше порога — удаляем.

    Возвращает (оставшиеся сделки, список удалённых для отчёта).
    """
    if not options.get("expire_waiting", True):
        return trades, []

    threshold = float(options.get("expire_distance_atr", 3.0))
    kept: list[dict] = []
    removed: list[str] = []

    for trade in trades:
        if trade.get("status") != TRADE_WAIT:
            kept.append(trade)
            continue

        try:
            frame = load_ohlcv(
                trade.get("exchange_id", "bybit"),
                trade["symbol"],
                trade["timeframe"],
                60,
                trade.get("timezone", "UTC"),
            )
            if frame.empty:
                kept.append(trade)
                continue
            price = float(frame["close"].iloc[-1])
            atr = float(frame["atr_14"].iloc[-1])
        except Exception:  # noqa: BLE001 - нет свечей → не трогаем сделку
            kept.append(trade)
            continue

        if atr <= 0:
            kept.append(trade)
            continue

        entry_high = float(trade.get("entry_high", trade["entry_mid"]))
        entry_low = float(trade.get("entry_low", trade["entry_mid"]))

        if trade["direction"] == "long":
            away_atr = (price - entry_high) / atr  # цена ушла выше зоны
        else:
            away_atr = (entry_low - price) / atr  # цена ушла ниже зоны

        if away_atr > threshold:
            removed.append(
                f"{trade.get('pair')} {trade.get('timeframe')} "
                f"{'Лонг' if trade['direction'] == 'long' else 'Шорт'}"
            )
            continue  # удаляем
        kept.append(trade)

    return kept, removed


def refresh_journal(trades: list[dict], options: dict | None = None) -> list[dict]:
    """Обновляет статусы незавершённых сделок, убирает зависшие «ждём вход»
    и сохраняет журнал.

    Когда сделка закрывается (появился итог), сразу сохраняем снимок её
    движения в папку trade_situation.
    """
    changed = False
    for trade in trades:
        if trade.get("manual_result") or trade.get("status") in FINISHED_STATUSES:
            continue
        before = trade.get("status")
        evaluate_trade(trade)
        after = trade.get("status")
        if after != before:
            changed = True
            if after in RESULT_ORDER:
                snapshot = save_trade_snapshot(trade)
                if snapshot:
                    trade["snapshot"] = snapshot
            elif trade.get("snapshot"):
                # расчёт уточнился (например ложный «1 тейк» ушёл) — убираем снимок
                try:
                    (TRADE_DIR / trade["snapshot"]).unlink(missing_ok=True)
                except OSError:
                    pass
                trade["snapshot"] = ""
    if changed:
        save_journal(trades)

    # авто-уборка зависших «ждём вход» (цена ушла далеко от сценария)
    trades, removed = expire_waiting_trades(trades, options or {})
    if removed:
        save_journal(trades)
        st.toast(
            f"Убрано зависших сделок (цена ушла от входа): {len(removed)}",
            icon="🧹",
        )
    return trades


def journal_stats(trades: list[dict]) -> dict:
    """Итоги по всем сделкам журнала."""
    counts = {status: 0 for status in RESULT_ORDER}
    waiting = 0
    for trade in trades:
        status = trade.get("status", TRADE_WAIT)
        if status in counts:
            counts[status] += 1
        else:
            waiting += 1
    wins = counts[TRADE_TP1] + counts[TRADE_TP2] + counts[TRADE_TP3]
    losses = counts[TRADE_SL]
    # «Всего закрытых» — все сделки с итогом. Винрейт считаем только по
    # выигрышам и стопам: БУ (безубыток) в винрейт не входит.
    finished = wins + losses + counts[TRADE_BE]
    rated = wins + losses
    return {
        "total": len(trades),
        "finished": finished,
        "waiting": waiting,
        "tp1": counts[TRADE_TP1],
        "tp2": counts[TRADE_TP2],
        "tp3": counts[TRADE_TP3],
        "sl": counts[TRADE_SL],
        "be": counts[TRADE_BE],
        "winrate": (wins / rated * 100) if rated else 0.0,
    }


def trade_title(trade: dict) -> str:
    """Короткое и устойчивое название сделки для списков выбора.

    Итог сюда не входит: он меняется по ходу сделки, а название должно
    оставаться тем же, чтобы выбор в сайдбаре не сбрасывался.
    """
    direction = "Лонг" if trade.get("direction") == "long" else "Шорт"
    moment = str(trade.get("opened_at", ""))[:16].replace("T", " ")
    return (f"{trade.get('pair')} {trade.get('timeframe')} {direction} · {moment}")


def find_journal_trade(trades: list[dict], title: str) -> dict | None:
    """Находит сделку по её названию из списка."""
    for trade in trades:
        if trade_title(trade) == title:
            return trade
    return None


def journal_moves(trades: list[dict]) -> dict:
    """Считает суммарное процентное движение цены по закрытым сделкам.

    Прибыль считается с учётом распределения позиции **40/30/30**:

      * «стоп» — −движение до стопа (вся позиция);
      * «1 тейк»/«БУ» — +40% движения до TP1 (остальное в безубытке);
      * «2 тейка» — +40% до TP1 + 30% до TP2;
      * «3 тейка» — +40% до TP1 + 30% до TP2 + 30% до TP3.
    """
    total_pct = 0.0
    win_pct = 0.0
    loss_pct = 0.0
    for trade in trades:
        result = trade.get("manual_result") or trade.get("status", TRADE_WAIT)
        try:
            entry = float(trade.get("entry_mid", 0) or 0)
        except (TypeError, ValueError):
            continue
        if entry <= 0:
            continue

        def move_to(key: str) -> float:
            try:
                price = float(trade.get(key, entry) or entry)
            except (TypeError, ValueError):
                return 0.0
            return abs(price - entry) / entry

        if result == TRADE_TP1 or result == TRADE_BE:
            # 40% зафиксировано на TP1, остальные 60% — в безубытке
            pct = 0.40 * move_to("tp1")
            total_pct += pct
            win_pct += pct
        elif result == TRADE_TP2:
            pct = 0.40 * move_to("tp1") + 0.30 * move_to("tp2")
            total_pct += pct
            win_pct += pct
        elif result == TRADE_TP3:
            pct = (
                0.40 * move_to("tp1")
                + 0.30 * move_to("tp2")
                + 0.30 * move_to("tp3")
            )
            total_pct += pct
            win_pct += pct
        elif result == TRADE_SL:
            pct = move_to("stop")
            total_pct -= pct
            loss_pct += pct
    return {"total_pct": total_pct, "win_pct": win_pct, "loss_pct": loss_pct}


def render_winrate_summary(trades: list[dict]) -> None:
    """Горизонтальный блок винрейта и калькулятора прибыли."""
    stats = journal_stats(trades)
    moves = journal_moves(trades)

    st.markdown("**📈 Винрейт**")
    cols = st.columns(8)
    cols[0].metric("Винрейт", f"{stats['winrate']:.0f}%")
    cols[1].metric("Закрытых", stats["finished"])
    cols[2].metric("1 тейк", stats["tp1"])
    cols[3].metric("2 тейка", stats["tp2"])
    cols[4].metric("3 тейка", stats["tp3"])
    cols[5].metric("Стоп", stats["sl"])
    cols[6].metric("БУ", stats["be"])
    cols[7].metric("В работе", stats["waiting"])
    st.caption("БУ (безубыток) в винрейт не входит.")

    # калькулятор прибыли (компактно, горизонтально)
    position = st.number_input(
        "Сумма позиции, $",
        value=1000.0,
        min_value=0.0,
        step=100.0,
        key="pnl_position",
        help=(
            "Сколько денег в позиции (объём сделки). Прибыль считается от "
            "процента движения цены до тейка или стопа: сумма × % движения."
        ),
    )
    profit = moves["total_pct"] * position
    pc = st.columns(3)
    pc[0].metric(
        "Прибыль по закрытым",
        fmt_money(profit),
        delta=f"{moves['total_pct'] * 100:+.2f}%",
        delta_color="normal",
    )
    pc[1].metric("Выигрыш", f"+{moves['win_pct'] * 100:.2f}%")
    pc[2].metric("Убыток", f"−{moves['loss_pct'] * 100:.2f}%")


def render_journal(trades: list[dict], options: dict) -> None:
    """Подробный журнал сделок."""
    with st.expander("📈 Журнал сделок: что отмечено и как закрылось", expanded=False):
        if not trades:
            st.caption(
                "Пока пусто. Отметьте галочку «В винрейт» у подходящего сценария — "
                "сделка попадёт сюда, и программа сама будет следить за стопом и целями."
            )
            return

        rows = []
        ordered = list(reversed(trades))
        for trade in ordered:
            rows.append({
                "Пара": trade.get("pair"),
                "ТФ": trade.get("timeframe"),
                "Направление": "Лонг" if trade["direction"] == "long" else "Шорт",
                "Вход": round(float(trade["entry_mid"]), 6),
                "Стоп": round(float(trade["stop"]), 6),
                "TP1": round(float(trade["tp1"]), 6),
                "TP2": round(float(trade["tp2"]), 6),
                "TP3": round(float(trade.get("tp3") or 0), 6),
                "RR": trade.get("rr1"),
                "Добавлена": str(trade.get("opened_at", ""))[:16].replace("T", " "),
                "Итог": trade.get("status", TRADE_WAIT),
                "Снимок": trade.get("snapshot") or "—",
            })

        # таблица (только просмотр)
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        # выбор сделки для просмотра — выпадающий список, как «Какой сценарий разобрать»
        titles = ["— не показывать"] + [trade_title(t) for t in ordered]
        st.selectbox("Показать сделку", titles, key="journal_view", index=0)

        # --- мини-график выбранной сделки ---
        selected = find_journal_trade(trades, st.session_state.get("journal_view", "— не показывать"))
        if selected:
            st.markdown(f"**Ход сделки:** {trade_title(selected)}")
            try:
                image = trade_snapshot_bytes(selected)
            except Exception:  # noqa: BLE001 - сбой сети/отрисовки не должен ронять сайт
                image = b""
            if image:
                st.image(image, caption=(
                    f"{selected.get('pair')} · {selected.get('timeframe')} · "
                    "100 свечей до входа и весь путь сделки"
                ), width="stretch")
                if selected.get("snapshot"):
                    st.caption(f"Сохранённый снимок: {TRADE_DIR.name}\\{selected['snapshot']}")
            else:
                st.caption("Не удалось загрузить свечи для этой сделки.")
        else:
            st.caption(
                "Нажмите на строку в журнале или выберите сделку в сайдбаре "
                "(раздел «📈 Винрейт») — она отрисуется на графике и покажется здесь."
            )

        # --- редактор выбранной сделки (та, что открыта на графике) ---
        if selected:
            with st.expander(
                "✏️ Редактировать эту сделку (вход, стоп, тейки, итог)", expanded=False
            ):
                target = selected
                key_suffix = str(target.get("opened_at", "0")).replace(
                    ":", "").replace(".", "").replace("-", "").replace("+", "")

                def trade_value(key, default=0.0):
                    try:
                        return float(target.get(key, default))
                    except (TypeError, ValueError):
                        return float(default)

                entry_now = trade_value("entry_mid")
                stop_now = trade_value("stop")
                tp1_now = trade_value("tp1")
                tp2_now = trade_value("tp2")
                tp3_now = trade_value("tp3", tp2_now)

                col1, col2 = st.columns(2)
                with col1:
                    new_entry = st.number_input(
                        "Вход", value=entry_now, key=f"edit_entry_{key_suffix}",
                        format=price_format(entry_now), step=price_step(entry_now),
                    )
                    new_tp1 = st.number_input(
                        "TP1", value=tp1_now, key=f"edit_tp1_{key_suffix}",
                        format=price_format(tp1_now), step=price_step(tp1_now),
                    )
                    new_tp3 = st.number_input(
                        "TP3", value=tp3_now, key=f"edit_tp3_{key_suffix}",
                        format=price_format(tp3_now), step=price_step(tp3_now),
                    )
                with col2:
                    new_stop = st.number_input(
                        "Стоп", value=stop_now, key=f"edit_stop_{key_suffix}",
                        format=price_format(stop_now), step=price_step(stop_now),
                    )
                    new_tp2 = st.number_input(
                        "TP2", value=tp2_now, key=f"edit_tp2_{key_suffix}",
                        format=price_format(tp2_now), step=price_step(tp2_now),
                    )

                result_options = ["авто (по свечам)"] + list(RESULT_ORDER)
                manual = target.get("manual_result") or ""
                default_result = manual if manual in RESULT_ORDER else "авто (по свечам)"
                new_result = st.selectbox(
                    "Итог", result_options, key=f"edit_result_{key_suffix}",
                    index=result_options.index(default_result),
                )

                action = st.columns(2)
                if action[0].button("💾 Сохранить изменения", width="stretch",
                                    key=f"edit_save_{key_suffix}"):
                    delta = new_entry - entry_now
                    target["entry_mid"] = new_entry
                    # зона входа едет вместе с ценой
                    if "entry_low" in target:
                        target["entry_low"] = float(target.get("entry_low", entry_now)) + delta
                    if "entry_high" in target:
                        target["entry_high"] = float(target.get("entry_high", entry_now)) + delta
                    target["stop"] = new_stop
                    target["tp1"] = new_tp1
                    target["tp2"] = new_tp2
                    target["tp3"] = new_tp3

                    risk = abs(new_entry - new_stop)
                    if risk > 0:
                        target["rr1"] = abs(new_tp1 - new_entry) / risk
                        target["rr2"] = abs(new_tp2 - new_entry) / risk
                        target["rr3"] = abs(new_tp3 - new_entry) / risk

                    if new_result.startswith("авто"):
                        target["manual_result"] = ""
                        target["status"] = TRADE_WAIT
                    else:
                        target["manual_result"] = new_result
                        target["status"] = new_result
                        snapshot = save_trade_snapshot(target)
                        if snapshot:
                            target["snapshot"] = snapshot
                    save_journal(trades)
                    st.rerun()

                if action[1].button("🗑 Удалить сделку", width="stretch",
                                    key=f"edit_del_{key_suffix}"):
                    trades.remove(target)
                    save_journal(trades)
                    st.session_state["journal_view"] = "— не показывать"
                    st.rerun()
        else:
            st.caption("Нажмите на сделку в журнале выше — под ней появится её редактор.")

        confirm = st.checkbox("подтверждаю очистку журнала",
                              key="journal_clear_confirm")
        if st.button("🗑 Очистить журнал", disabled=not confirm, width="stretch"):
            save_journal([])
            st.session_state["journal_view"] = "— не показывать"
            st.rerun()


# =====================================================================
# ИНТЕРФЕЙС
# =====================================================================

def render_sidebar() -> dict:
    """Все настройки в одном месте.

    Каждый раздел — сворачивающийся блок: нажмите на название, чтобы
    развернуть только нужные настройки и не прокручивать всю панель.
    """
    with st.sidebar:
        st.markdown("### ⚙️ Настройки")

        with st.expander("📊 Рынок", expanded=True):
            exchange_name = st.selectbox(
                "Биржа",
                list(EXCHANGES.keys()),
                index=0,
                help="Bybit отдаёт более глубокий стакан. Если биржа недоступна — переключитесь.",
            )
            pair = st.selectbox("Торговая пара", list(PAIRS.keys()), index=0,
                                key="pair_choice")
            timeframe = st.selectbox("Таймфрейм", TIMEFRAMES, index=2,
                                     key="timeframe_choice")
            candles = st.slider("Количество свечей", 100, 1000, 300, step=50)
            timezone = st.selectbox("Часовой пояс графика", TIMEZONES, index=0)

        with st.expander("🕳 FVG и уровни"):
            max_distance_atr = st.slider("FVG не дальше уровня, ATR", 0.1, 5.0, 1.5, step=0.1)
            fvg_min_height_atr = st.slider(
                "Мельчайшие имбалансы не рисовать, ATR",
                0.0, 3.0, 0.5, step=0.1,
                help=(
                    "Крупные имбалансы рисуются всегда, даже если они не у уровня. "
                    "Этот ползунок скрывает слишком мелкие зоны, чтобы график не пестрел."
                ),
            )
            merge_htf_fvg = st.checkbox(
                "Объединять имбалансы со старшим таймфреймом",
                True,
                help=(
                    "Пересекающиеся имбалансы склеиваются в одну зону, и если зона "
                    "совпадает с имбалансом старшего таймфрейма — она помечается "
                    "как зона старшего ТФ (такие сильнее)."
                ),
            )

        with st.expander("🧭 Прогноз направления"):
            show_forecast = st.checkbox("Показывать варианты движения на графике", True)
            forecast_horizon = st.slider("Горизонт прогноза, свечей", 3, 50, 12)
            forecast_threshold = st.slider("Считать движением, ATR", 0.2, 2.0, 0.5, step=0.1)
            st.caption("Длина участков на графике, свечей")
            forecast_candles = st.slider("Веер направлений", 4, 40, 12)
            approach_candles = st.slider("Подход к входу", 2, 40, 8)
            trade_candles = st.slider("Сама сделка", 4, 60, 14)

        with st.expander("🎨 Отображение"):
            show_levels = st.checkbox("Уровни", True)
            show_fvg = st.checkbox("Зоны FVG", True)
            show_bos = st.checkbox("Слом структуры (BOS)", True)
            show_trade_plan = st.checkbox("План сделки на графике", True)
            draw_all_plans = st.checkbox("Рисовать все подходящие сценарии", False)
            show_sessions = st.checkbox(
                "Торговые сессии (полосы Азия/Лондон/Нью-Йорк)", False
            )
            show_book = st.checkbox("Стакан и ликвидность на графике", False)
            show_indicators = st.checkbox("Панели RSI и MACD", False)
            show_rejected = st.checkbox("Показывать отклонённые сценарии", False)
            wheel_zoom = st.checkbox("Зум колесом мыши", True)
            st.caption(
                "Галочки отвечают только за показ на графике. Стакан, RSI, MACD и "
                "сессии всё равно считаются и участвуют в анализе."
            )

        st.divider()
        auto_refresh = st.checkbox(
            f"Автообновление каждые {REFRESH_SECONDS} сек",
            True,
            key="auto_refresh",
            help=(
                "Выключите, если мешает: график не будет перерисовываться сам, "
                "двигать и приближать его станет заметно плавнее. "
                "Данные можно обновить кнопкой ниже."
            ),
        )
        if st.button("Обновить сейчас", width="stretch"):
            st.cache_data.clear()
            st.rerun()
        if not auto_refresh:
            st.caption("Автообновление выключено")
        if ai_api_key():
            st.caption("🔑 Ключ нейросети найден: «" + "», «".join(LOADED_ENV_FILES) + "»")
        elif LOADED_ENV_FILES:
            st.caption("⚠ Файл с ключом прочитан, но строки с ключом в нём нет")
        else:
            st.caption("Ключ нейросети не подключён")

    return {
        "exchange_name": exchange_name,
        "exchange_id": EXCHANGES[exchange_name],
        "symbol": PAIRS[pair],
        "pair": pair,
        "timeframe": timeframe,
        "candles": candles,
        "timezone": timezone,
        # параметры захардкожены: соответствующие секции убраны из сайдбара
        "left": 5,
        "right": 5,
        "fresh_bars": 40,
        "max_levels": 3,
        "level_merge_atr": 1.0,
        "scan_mode": st.session_state.get("scan_mode", "на этом графике"),
        "only_near": True,
        "near_distance_atr": 2.0,
        "max_distance_atr": max_distance_atr,
        "fvg_min_height_atr": fvg_min_height_atr,
        "merge_htf_fvg": merge_htf_fvg,
        "show_forecast": show_forecast,
        "forecast_horizon": forecast_horizon,
        "forecast_threshold": forecast_threshold,
        "forecast_candles": float(forecast_candles),
        "approach_candles": float(approach_candles),
        "trade_candles": float(trade_candles),
        "stop_buffer_atr": 2.0,
        "min_rr": 2.0,
        "min_stop_atr": 1.0,
        "max_entry_distance_atr": 3.0,
        "only_ready_entries": False,
        "allow_counter_trend": False,
        "require_range_half": True,
        "show_levels": show_levels,
        "show_fvg": show_fvg,
        "show_bos": show_bos,
        "show_trade_plan": show_trade_plan,
        "draw_all_plans": draw_all_plans,
        "show_sessions": show_sessions,
        "show_book": show_book,
        "show_indicators": show_indicators,
        "show_rejected": show_rejected,
        "wheel_zoom": wheel_zoom,
        "ai_enabled": False,
        "ai_model": os.getenv("AI_MODEL", DEFAULT_AI_MODEL),
        "show_journal": True,
        "expire_waiting": True,
        "expire_distance_atr": 3.0,
        "auto_refresh": auto_refresh,
        "journal_view": st.session_state.get("journal_view", "— не показывать"),
        "range_lookback": 120,
        "max_signals": 6,
    }


def render_signals(
    candidates: list[dict],
    show_rejected: bool,
    show_pair: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Таблица кандидатов и разбор проверок.

    Под таблицей у каждого сценария — галочка «в винрейт» и кнопка «показать»
    (она выводит сценарий на график).

    Возвращает две вещи: отмеченные в винрейт и выбранный кнопкой сценарий.
    """
    if not candidates:
        st.info(
            "Подходящих сценариев нет. Это нормально: программа ждёт связку "
            "«уровень + свежий BOS + незакрытый FVG + RR не ниже минимума»."
        )
        return [], []

    visible = candidates if show_rejected else [c for c in candidates if c["valid"]]
    if not visible:
        st.info(
            "Кандидаты есть, но ни один не прошёл обязательные проверки. "
            "Причины видно, если включить «Показывать отклонённые сценарии»."
        )
        return [], []

    rows = []
    for candidate in visible:
        checks_passed = sum(1 for c in candidate["checks"] if c["ok"])
        row = {
            "Направление": "Лонг 📈" if candidate["direction"] == "long" else "Шорт 📉",
            "Статус": "🟢 можно входить" if candidate["ready"] else "🟡 ждём возврата в зону",
            "Зона входа от": round(float(candidate["zone_low"]), 6),
            "Зона входа до": round(float(candidate["zone_high"]), 6),
            "Вход": round(float(candidate["entry_mid"]), 6),
            "Стоп": round(float(candidate["stop"]), 6),
            "TP1": round(float(candidate["take_profit_1"]), 6),
            "TP2": round(float(candidate["take_profit_2"]), 6),
            "TP3": round(float(candidate.get("take_profit_3") or 0), 6),
            "RR": round(float(candidate["rr1"]), 2),
            "До зоны, ATR": round(float(candidate["price_distance_atr"]), 2),
            "Уровень": f"{fmt_price(candidate['level_price'])} ×{candidate['level_touches']}",
            "Проверка": f"{'✅' if candidate['valid'] else '⚠️'} {checks_passed}/{len(candidate['checks'])}",
            "Итог": "подходит" if candidate["valid"] else "не подходит: " + ", ".join(candidate["failed"][:3]),
        }
        if show_pair:
            row = {"Пара": candidate.get("pair", "—"), **row}
        rows.append(row)

    frame = pd.DataFrame(rows)
    st.dataframe(frame, width="stretch", hide_index=True)

    # --- управление: галочка «в винрейт» + кнопка «показать» ---
    st.caption("📈 В винрейт — галочка · 👁 Показать — кнопка")
    marked: list[dict] = []
    picked: list[dict] = []
    for number, candidate in enumerate(visible, 1):
        direction = "Лонг" if candidate["direction"] == "long" else "Шорт"
        base = (
            f"{candidate.get('symbol')}_{candidate.get('timeframe')}_"
            f"{candidate['direction']}_{float(candidate['entry_mid']):.8f}"
        )
        add_col, show_col = st.columns([1, 4])
        add = add_col.checkbox(f"📈 {number}", key=f"win_{base}")
        label = (
            f"👁 Показать: {direction} · вход {fmt_price(candidate['entry_mid'])} "
            f"· RR {candidate['rr1']:.1f}"
        )
        if show_col.button(label, key=f"show_{base}", width="stretch"):
            picked.append(candidate)
        if add:
            marked.append(candidate)

    with st.expander("Разбор кандидата (локальный валидатор)"):
        labels = [
            f"{i + 1}. {'Long' if c['direction'] == 'long' else 'Short'} "
            f"{fmt_price(c['zone_low'])} – {fmt_price(c['zone_high'])}"
            for i, c in enumerate(visible)
        ]
        chosen = st.selectbox("Какой сценарий разобрать", labels, index=0)
        candidate = visible[labels.index(chosen)]

        st.markdown(
            f"**Статус:** {'🟢 можно входить' if candidate['ready'] else '🟡 ждём возврата в зону'}  \n"
            f"**Вход:** {fmt_price(candidate['zone_low'])} – {fmt_price(candidate['zone_high'])} "
            f"(центр {fmt_price(candidate['entry_mid'])})  \n"
            f"**Стоп:** {fmt_price(candidate['stop'])} — риск {fmt_price(candidate['risk'])}  \n"
            f"**TP1:** {fmt_price(candidate['take_profit_1'])} (RR {candidate['rr1']:.2f})  \n"
            f"**TP2:** {fmt_price(candidate['take_profit_2'])} (RR {candidate['rr2']:.2f})  \n"
            f"**TP3:** {fmt_price(candidate.get('take_profit_3') or 0)} "
            f"(RR {candidate.get('rr3', 0):.2f})  \n"
            f"**Откуда цели:** {candidate.get('targets_source', '—')}  \n"
            f"**Уровень:** {fmt_price(candidate['level_price'])} "
            f"(касаний {candidate['level_touches']}, расстояние {candidate['distance_atr']:.2f} ATR)  \n"
            f"**BOS:** {candidate['bars_since_bos']} свечей назад  \n"
            f"**Цена от зоны:** {candidate['price_distance_atr']:.2f} ATR  \n"
            f"**FVG заполнен на:** {candidate['fill_ratio'] * 100:.0f}%  \n"
            f"**RSI:** {candidate['rsi']:.1f}  \n"
            f"**Старший ТФ ({candidate['htf_label'] or '—'}):** "
            f"{TREND_LABELS.get(candidate['htf_trend'], candidate['htf_trend'])}"
        )
        st.dataframe(
            pd.DataFrame([
                {"Проверка": c["check"], "Результат": "✅" if c["ok"] else "❌", "Детали": c["detail"]}
                for c in candidate["checks"]
            ]),
            width="stretch",
            hide_index=True,
        )

    return marked, picked


def render_diagnostics(data: dict) -> None:
    """Панель диагностики: видно, что нашла программа."""
    rows = [
        ("Свечей загружено", data["candles"]),
        ("Фракталов-максимумов", data["fractals_high"]),
        ("Фракталов-минимумов", data["fractals_low"]),
        ("Структура рынка", {"bullish": "бычья", "bearish": "медвежья"}.get(data["bias"], "боковик")),
        ("Уровней поддержки / сопротивления", f"{data['supports']} / {data['resistances']}"),
        ("FVG всего активных", data["fvg_all"]),
        ("FVG рядом с уровнем", data["fvg_near"]),
        ("Событий BOS", data["bos"]),
        ("Кандидатов на вход", data["candidates"]),
        ("Из них прошли проверки", data["valid_candidates"]),
        ("Лонгов / шортов найдено", f"{data.get('longs', 0)} / {data.get('shorts', 0)}"),
        ("Прошли всё, кроме старшего ТФ", data.get("htf_only_blocked", 0)),
        ("Частая причина отказа", data.get("top_reason", "—")),
        ("ATR (14)", fmt_price(data["atr"])),
        ("RSI (14)", f"{data['rsi']:.1f}"),
        ("MACD (гистограмма)", fmt_price(data["macd_hist"])),
        ("Старший таймфрейм",
         f"{data['htf']['timeframe']}: {TREND_LABELS.get(data['htf']['trend'], '—')}"
         if data.get("htf") else "не используется"),
        ("Прогноз: вверх / боковик / вниз",
         "—" if not data.get("forecast") else
         " / ".join(f"{data['forecast']['probabilities'][key] * 100:.0f}%"
                    for key in ("up", "flat", "down"))),
        ("Похожих ситуаций для прогноза",
         "—" if not data.get("forecast") else data["forecast"]["samples"]),
        ("Уровней стакана (bid/ask)", f"{data['bids']} / {data['asks']}"),
        ("Уровней скопления ордеров", data["liquidity"]),
        ("Перевес стакана (bid/ask)",
         "—" if data["imbalance"] is None else f"{data['imbalance']:.2f}"),
    ]
    st.dataframe(
        pd.DataFrame([{"Показатель": name, "Значение": str(value)} for name, value in rows]),
        width="stretch",
        hide_index=True,
    )


def analyse_market(options: dict, symbol: str, timeframe: str) -> dict:
    """Полный разбор одной пары на одном таймфрейме (результат кэшируется).

    Одна и та же функция используется и для открытого графика, и для сканера
    всех пар — чтобы результаты нигде не расходились. Кэш на 10 секунд: при
    смене настроек сайт не пересчитывает всё заново.
    """
    return _analyse_market_cached(
        symbol,
        timeframe,
        options["exchange_id"],
        options["timezone"],
        options["candles"],
        options["left"],
        options["right"],
        options["fresh_bars"],
        options["max_levels"],
        float(options.get("level_merge_atr", 0.5)),
        options["max_distance_atr"],
        options["stop_buffer_atr"],
        options["min_rr"],
        options["min_stop_atr"],
        options["max_entry_distance_atr"],
        bool(options["only_ready_entries"]),
        bool(options.get("allow_counter_trend", False)),
        bool(options["require_range_half"]),
        options["range_lookback"],
        options["max_signals"],
        bool(options.get("show_forecast")),
        options["forecast_horizon"],
        options["forecast_threshold"],
        bool(options.get("merge_htf_fvg", True)),
    )


@st.cache_data(ttl=10, show_spinner=False)
def _analyse_market_cached(
    symbol: str,
    timeframe: str,
    exchange_id: str,
    timezone: str,
    candles: int,
    left: int,
    right: int,
    fresh_bars: int,
    max_levels: int,
    level_merge_atr: float,
    max_distance_atr: float,
    stop_buffer_atr: float,
    min_rr: float,
    min_stop_atr: float,
    max_entry_distance_atr: float,
    only_ready_entries: bool,
    allow_counter_trend: bool,
    require_range_half: bool,
    range_lookback: int,
    max_signals: int,
    show_forecast: bool,
    forecast_horizon: int,
    forecast_threshold: float,
    merge_htf_fvg: bool,
) -> dict:
    """Сам расчёт. Аргументы перечислены явно, чтобы кэш работал корректно."""
    options = {
        "exchange_id": exchange_id, "timezone": timezone, "candles": candles,
        "left": left, "right": right, "fresh_bars": fresh_bars,
        "max_levels": max_levels, "level_merge_atr": level_merge_atr,
        "max_distance_atr": max_distance_atr, "stop_buffer_atr": stop_buffer_atr,
        "min_rr": min_rr, "min_stop_atr": min_stop_atr,
        "max_entry_distance_atr": max_entry_distance_atr,
        "only_ready_entries": only_ready_entries,
        "allow_counter_trend": allow_counter_trend,
        "require_range_half": require_range_half,
        "range_lookback": range_lookback, "max_signals": max_signals,
        "show_forecast": show_forecast, "forecast_horizon": forecast_horizon,
        "forecast_threshold": forecast_threshold, "merge_htf_fvg": merge_htf_fvg,
    }
    df, info = load_market_data(
        exchange_id=options["exchange_id"],
        symbol=symbol,
        timeframe=timeframe,
        limit=options["candles"],
        timezone=options["timezone"],
    )

    atr = float(df["atr_14"].iloc[-1])
    price = float(df["close"].iloc[-1])
    if not np.isfinite(atr) or atr <= 0:
        atr = price * 0.005

    fractals = find_fractals(df, left=options["left"], right=options["right"])
    bias = structure_bias(fractals)

    # уровни: близкие скопления склеиваются, цена уровня — среднее по ним
    tolerance = max(atr * options.get("level_merge_atr", 0.5), price * 0.0008)
    supports, resistances = cluster_levels(
        fractals, tolerance=tolerance, last_price=price, max_levels=options["max_levels"]
    )

    zones = find_fvg(df)
    htf_zones: list[dict] = []
    if options.get("merge_htf_fvg", True):
        higher = HIGHER_TIMEFRAME.get(timeframe)
        if higher:
            try:
                htf_frame = load_ohlcv(
                    options["exchange_id"], symbol, higher, 200, options["timezone"]
                )
                htf_zones = find_fvg(htf_frame)
                for zone in htf_zones:
                    zone["timeframe"] = higher
            except Exception:  # noqa: BLE001 - без старшего ТФ тоже работаем
                htf_zones = []
    if htf_zones:
        zones = merge_fvg_zones(zones, htf_zones, atr)
    zones_with_levels = attach_levels(
        zones, supports, resistances, atr, options["max_distance_atr"]
    )
    near_level_zones = [z for z in zones_with_levels if z["near_level"]]
    bos_events = find_bos(df, fractals, atr, options["fresh_bars"])

    htf = higher_timeframe_view(
        options["exchange_id"], symbol, timeframe, options["timezone"]
    )
    context = {
        "htf_trend": (htf or {}).get("trend", "neutral"),
        "htf_timeframe": (htf or {}).get("timeframe", ""),
        "bias": bias,
        "price": info["last"],
        "atr": atr,
    }

    # корреляция с BTC — «компас» рынка: альты в основном ходят за биткоином.
    # Знаем и коэффициент корреляции, и тренд BTC, чтобы отсекать сделки,
    # которые идут против движения всего рынка.
    btc_corr = 0.0
    btc_trend = "neutral"
    btc_symbol = PAIRS.get("BTC/USDT")
    if btc_symbol and symbol != btc_symbol:
        try:
            btc_df, _ = load_market_data(
                options["exchange_id"], btc_symbol, timeframe,
                options["candles"], options["timezone"],
            )
            alt_ret = df["close"].astype(float).pct_change()
            btc_ret = btc_df["close"].astype(float).pct_change()
            corr = alt_ret.rolling(50).corr(btc_ret)
            if not corr.empty and np.isfinite(corr.iloc[-1]):
                btc_corr = float(corr.iloc[-1])
            btc_trend = (
                "bullish"
                if float(btc_df["ema_20"].iloc[-1]) > float(btc_df["ema_50"].iloc[-1])
                else "bearish"
            )
        except Exception:  # noqa: BLE001 - без BTC тоже работаем
            pass
    context["btc_corr"] = btc_corr
    context["btc_trend"] = btc_trend

    candidates = build_candidates(
        df, info, near_level_zones, supports, resistances, bos_events,
        atr, bias, options, context,
    )
    for candidate in candidates:
        candidate["symbol"] = symbol
        candidate["timeframe"] = timeframe

    forecast = None
    if options.get("show_forecast"):
        forecast = direction_forecast(
            df,
            horizon=options["forecast_horizon"],
            threshold_atr=options["forecast_threshold"],
        )

    return {
        "df": df, "info": info, "atr": atr, "price": price, "fractals": fractals,
        "bias": bias, "supports": supports, "resistances": resistances,
        "zones": zones, "zones_with_levels": zones_with_levels,
        "near_level_zones": near_level_zones, "bos_events": bos_events,
        "htf": htf, "context": context, "candidates": candidates, "forecast": forecast,
    }


def scan_pairs(options: dict) -> list[dict]:
    """Проходит по всем парам на текущем таймфрейме и собирает кандидатов.

    Данные берутся из того же кэша, что и график, поэтому повторное нажатие
    кнопки не дёргает биржу заново.
    """
    found: list[dict] = []
    for pair, symbol in PAIRS.items():
        try:
            data = analyse_market(options, symbol, options["timeframe"])
        except Exception:  # noqa: BLE001 - одна проблемная пара не ломает скан
            continue
        for candidate in data["candidates"]:
            candidate["pair"] = pair
            found.extend([candidate])

    for candidate in found:
        candidate["pair_label"] = candidate.get("pair", "")
    found.sort(key=lambda c: (not c["valid"], c["price_distance_atr"]))
    return found


def show_market_body(options: dict) -> None:
    """Основной блок: данные, анализ, график."""

    try:
        data = analyse_market(options, options["symbol"], options["timeframe"])
        df = data["df"]
        info = data["info"]
        atr = data["atr"]
        fractals = data["fractals"]
        bias = data["bias"]
        supports = data["supports"]
        resistances = data["resistances"]
        zones = data["zones"]
        zones_with_levels = data["zones_with_levels"]
        near_level_zones = data["near_level_zones"]
        bos_events = data["bos_events"]
        htf = data["htf"]
        context = data["context"]
        candidates = data["candidates"]
        forecast = data["forecast"]
        valid = [c for c in candidates if c["valid"]]

        # --- стакан: считаем всегда (нужен перевес и ликвидность),
        #     а рисуем только если включена галочка ---
        bids: list[dict] = []
        asks: list[dict] = []
        liquidity: list[dict] = []
        book = {"bid_buckets": [], "ask_buckets": [], "liquidity": [],
                "bucket": 0.0, "atr": atr}
        imbalance = None
        bids, asks = fetch_order_book_data(options["exchange_id"], options["symbol"])
        if bids or asks:
            all_prices = [level["price"] for level in bids] + [level["price"] for level in asks]
            span = max(all_prices) - min(all_prices)
            # корзины считаем от собственного разброса стакана: видимые уровни
            # лежат очень плотно вокруг цены
            bucket = max(span / 20, float(df["close"].iloc[-1]) * 1e-6)
            bid_buckets = aggregate_book(bids, bucket)
            ask_buckets = aggregate_book(asks, bucket)
            liquidity = liquidity_levels(bid_buckets, ask_buckets)
            imbalance = book_imbalance(bids, asks, info["last"], atr * 2)
            book = {"bid_buckets": bid_buckets, "ask_buckets": ask_buckets,
                    "liquidity": liquidity, "bucket": bucket, "atr": atr}

        # --- метрики ---
        rsi = float(df["rsi_14"].iloc[-1])
        macd_hist = float(df["macd_hist"].iloc[-1])
        st.caption(
            f"{options['exchange_name']} · {options['pair']} · {options['timeframe']} · "
            f"обновление каждые {REFRESH_SECONDS} сек"
        )
        columns = st.columns(6)
        columns[0].metric(
            "Цена", fmt_price(info["last"]), fmt_pct(info["percentage"]),
            help="Последняя сделка с биржи и изменение за сутки.",
        )
        columns[1].metric(
            "Кандидатов", f"{len(valid)} из {len(candidates)}",
            help="Сколько сценариев прошло обязательные проверки из общего числа найденных.",
        )
        columns[2].metric("EMA 20", fmt_price(float(df["ema_20"].iloc[-1])),
                          help="Скользящая средняя за 20 свечей.")
        columns[3].metric("EMA 50", fmt_price(float(df["ema_50"].iloc[-1])),
                          help="Скользящая средняя за 50 свечей.")
        columns[4].metric("ATR (14)", fmt_price(atr),
                          help="Средний размах свечи — в этих единицах считаются стоп и фильтры.")
        columns[5].metric("Структура", TREND_LABELS.get(bias, bias),
                          help="Тренд по последним фракталам: HH/HL — бычья, LH/LL — медвежья.")

        extra = st.columns(4)
        if rsi >= 70:
            rsi_state = "перекупленность"
        elif rsi <= 30:
            rsi_state = "перепроданность"
        else:
            rsi_state = "нейтрально"
        extra[0].metric("RSI (14)", f"{rsi:.1f}", rsi_state, delta_color="off",
                        help="Сила движения: выше 70 — перекупленность, ниже 30 — перепроданность.")
        extra[1].metric(
            "MACD (гистограмма)",
            fmt_price(macd_hist),
            "выше сигнальной" if macd_hist >= 0 else "ниже сигнальной",
            delta_color="off",
            help="Разница между линией MACD и сигнальной: показывает ускорение движения.",
        )
        extra[2].metric(
            f"Старший ТФ ({context['htf_timeframe'] or '—'})",
            TREND_LABELS.get(context["htf_trend"], context["htf_trend"]),
            f"структура: {TREND_LABELS.get((htf or {}).get('bias', 'neutral'), '—')}",
            delta_color="off",
            help="Направление на старшем таймфрейме: вход против него отклоняется.",
        )
        extra[3].metric(
            "Перевес стакана",
            "—" if imbalance is None else f"{imbalance:.2f}",
            "покупатели" if (imbalance or 1) > 1 else "продавцы",
            delta_color="off",
            help="Объём заявок на покупку к объёму на продажу рядом с ценой.",
        )

        # --- график ---
        pair_label = options["pair"]
        title = (
            f"{pair_label} Futures | {options['timeframe']} | "
            f"обновление каждые {REFRESH_SECONDS} сек"
        )
        # на дневном таймфрейме сессии перекрывают свечу целиком — не рисуем
        show_sessions = options["show_sessions"] and options["timeframe"] != "1d"
        sessions = session_windows(df, options["timezone"]) if show_sessions else []
        chart_options = dict(options)
        chart_options["show_sessions"] = show_sessions
        # какие сценарии рисовать на графике: лучший или все подходящие
        plans_to_draw = valid if options["draw_all_plans"] else valid[:1]

        # выбранный кликом кандидат показываем даже если он не лучший
        picked_candidate = st.session_state.get("selected_candidate")
        if picked_candidate:
            same_market = (
                (picked_candidate.get("symbol") or options["symbol"]) == options["symbol"]
                and (picked_candidate.get("timeframe") or options["timeframe"])
                == options["timeframe"]
            )
            if same_market:
                plans_to_draw = [picked_candidate]
            else:
                picked_candidate = None
        chart_options["picked_candidate"] = picked_candidate
        chart_options["trade_plans"] = plans_to_draw

        # выбранная в сайдбаре сделка из журнала: покажем её на графике там, где была
        journal = refresh_journal(load_journal(), options)
        selected_trade = find_journal_trade(journal, st.session_state.get("journal_view", "— не показывать"))
        if selected_trade:
            window = trade_candles(
                selected_trade.get("exchange_id", options["exchange_id"]),
                selected_trade["symbol"],
                selected_trade["timeframe"],
                selected_trade["opened_at"],
                selected_trade.get("timezone", options["timezone"]),
            )
            chart_options["journal_trade"] = selected_trade
            chart_options["journal_trade_end"] = (
                window["timestamp"].iloc[-1] if not window.empty else None
            )
        figure = create_chart(
            df=df,
            info=info,
            title=title,            supports=supports,
            resistances=resistances,
            zones=zones_with_levels,
            bos_events=bos_events,
            sessions=sessions,
            book=book,
            options=chart_options,
            uirevision=f"{options['symbol']}|{options['timeframe']}|2",
            forecast=forecast,
        )
        config = dict(CHART_CONFIG)
        config["scrollZoom"] = options["wheel_zoom"]
        st.plotly_chart(figure, key="main_chart", config=config)

        # --- прогноз направления ---
        render_forecast(forecast, options["timeframe"])

        # --- кандидаты ---
        st.subheader("🎯 Кандидаты на вход")
        scan_mode = st.selectbox(
            "Где искать сделки",
            ["на этом графике", "все пары (по кнопке)"],
            key="scan_mode",
            help=(
                "«Все пары» — разовый проход по всем парам на текущем таймфрейме "
                "по кнопке, чтобы не нагружать биржу на каждом обновлении."
            ),
        )
        scan_all = scan_mode.startswith("все пары")

        if scan_all:
            st.caption(
                "Режим «все пары»: список строится разово по кнопке, чтобы не "
                f"нагружать биржу. Таймфрейм — {options['timeframe']}."
            )
            button_column, note_column = st.columns([1, 3])
            if button_column.button("🔍 Просканировать все пары", width="stretch"):
                with st.spinner("Прохожу по всем парам..."):
                    st.session_state["scan_result"] = scan_pairs(options)
                    st.session_state["scan_moment"] = datetime.now(
                        ZoneInfo(options["timezone"])
                    ).strftime("%H:%M:%S")
            source = st.session_state.get("scan_result")
            if source is None:
                note_column.info(
                    "Нажмите кнопку — программа проверит все пары на текущем "
                    "таймфрейме и покажет найденные сделки."
                )
                source = []
            else:
                note_column.caption(
                    f"Всего сценариев: {len(source)} · "
                    f"обновлено в {st.session_state.get('scan_moment', '—')}"
                )
            source = list(source)
        else:
            st.caption(
                "Обязательные условия: свежий BOS по закрытию, FVG рядом с уровнем "
                "и с правильной стороны, незаполненный FVG, RR не ниже минимума и "
                "согласованность со старшим таймфреймом."
            )
            source = list(candidates)

        # ближайшие сделки: зона входа не дальше выбранного расстояния
        shown = source
        hidden_far = 0
        if options.get("only_near"):
            limit = float(options.get("near_distance_atr", 2.0))
            shown = [c for c in source if c["price_distance_atr"] <= limit]
            hidden_far = len(source) - len(shown)

        marked, picked = render_signals(
            shown, options["show_rejected"], show_pair=scan_all
        )
        if hidden_far:
            st.caption(
                f"Скрыто сценариев дальше {options['near_distance_atr']:.1f} ATR "
                f"от цены: {hidden_far}. Увеличьте «Зона не дальше, ATR» или "
                "снимите галочку «Только сделки рядом с ценой», чтобы их увидеть."
            )
        longs_found = sum(1 for c in shown if c["direction"] == "long")
        shorts_found = len(shown) - longs_found
        if shown and not longs_found and context["htf_trend"] == "bearish":
            st.caption(
                "Лонгов сейчас нет: рынок падает, и бычьи FVG чаще оказываются ниже "
                "пробитых поддержек, а не над ними. Это нормально — в такой ситуации "
                "рабочие сценарии идут в шорт."
            )
        elif shown and not shorts_found and context["htf_trend"] == "bullish":
            st.caption(
                "Шортов сейчас нет: рынок растёт, и медвежьи FVG чаще оказываются выше "
                "пробитых сопротивлений. Рабочие сценарии в такой ситуации — в лонг."
            )
        if marked:
            added = add_marked_trades(marked, options)
            if added:
                st.toast(f"В журнал добавлено сделок: {added}", icon="📈")

        # клик по кандидату — переключаем график на его пару и таймфрейм
        if picked and not marked:
            chosen = picked[0]
            chosen_symbol = chosen.get("symbol") or options["symbol"]
            chosen_timeframe = chosen.get("timeframe") or options["timeframe"]
            pair_name = next(
                (name for name, value in PAIRS.items() if value == chosen_symbol), None
            )
            need_app_rerun = False
            if pair_name and st.session_state.get("pair_choice") != pair_name:
                st.session_state["pair_choice"] = pair_name
                need_app_rerun = True
            if st.session_state.get("timeframe_choice") != chosen_timeframe:
                st.session_state["timeframe_choice"] = chosen_timeframe
                need_app_rerun = True

            st.session_state["selected_candidate"] = chosen
            st.session_state["selected_candidate_key"] = (
                f"{chosen_symbol}|{chosen_timeframe}|{chosen['direction']}"
                f"|{round(float(chosen['entry_mid']), 6)}"
            )
            if need_app_rerun:
                st.rerun(scope="app")  # нужен полный перезапуск: меняем сайдбар
            else:
                st.toast(
                    f"Показан сценарий: {'Лонг' if chosen['direction'] == 'long' else 'Шорт'} "
                    f"{fmt_price(chosen['entry_mid'])}",
                    icon="🎯",
                )

        # --- проверка сценариев нейросетью (кнопка под кандидатами) ---
        if scan_all:
            # в режиме «все пары» шлём ВСЕ найденные сценарии, а не только
            # сценарии открытой пары — каждая строка несёт свою пару
            ai_payload = build_scan_ai_payload(options, shown)
        else:
            ai_payload = build_ai_payload(
                options,
                df,
                info,
                context,
                forecast,
                [c for c in candidates if c["valid"]] or candidates,
                {"supports": supports, "resistances": resistances},
            )
        render_ai_block(options, ai_payload)

        # --- винрейт и журнал ---
        journal = refresh_journal(load_journal(), options)
        render_winrate_summary(journal)
        if options.get("show_journal", True):
            render_journal(journal, options)

        # --- диагностика ---
        with st.expander("🔍 Диагностика: что нашла программа"):
            render_diagnostics({
                "candles": len(df),
                "fractals_high": sum(1 for f in fractals if f["kind"] == "high"),
                "fractals_low": sum(1 for f in fractals if f["kind"] == "low"),
                "bias": bias,
                "supports": len(supports),
                "resistances": len(resistances),
                "fvg_all": len(zones),
                "fvg_near": len(near_level_zones),
                "bos": len(bos_events),
                "candidates": len(candidates),
                "valid_candidates": len(valid),
                "longs": sum(1 for c in candidates if c["direction"] == "long"),
                "shorts": sum(1 for c in candidates if c["direction"] == "short"),
                "htf_only_blocked": sum(
                    1 for c in candidates
                    if not c["valid"]
                    and set(c["failed"]) == {"Согласовано со старшим таймфреймом"}
                ),
                "top_reason": (
                    (lambda counter: f"{counter.most_common(1)[0][0]} ({counter.most_common(1)[0][1]} раз)"
                     if counter else "—")(
                        Counter(
                            name for c in candidates if not c["valid"] for name in c["failed"]
                        )
                    )
                ),
                "atr": atr,
                "rsi": rsi,
                "macd_hist": macd_hist,
                "htf": htf,
                "forecast": forecast,
                "bids": len(bids),
                "asks": len(asks),
                "liquidity": len(liquidity),
                "imbalance": imbalance,
            })

        with st.expander("🕯 Последние свечи"):
            tail = df[
                ["timestamp", "open", "high", "low", "close", "volume", "ema_20", "ema_50", "atr_14"]
            ].tail(10).copy()
            numeric = ["open", "high", "low", "close", "volume", "ema_20", "ema_50", "atr_14"]
            tail[numeric] = tail[numeric].round(6)
            st.dataframe(tail, width="stretch", hide_index=True)

        st.caption(f"Последнее обновление: {df['timestamp'].iloc[-1]}")

    except Exception as error:  # noqa: BLE001 - показываем пользователю причину
        st.error("Не удалось получить данные или построить анализ.")
        with st.expander("Подробности ошибки", expanded=True):
            st.exception(error)


@st.fragment(run_every=REFRESH_SECONDS)
def show_market_auto(options: dict) -> None:
    """Тот же экран, но с автообновлением по таймеру."""
    show_market_body(options)


@st.fragment()
def show_market_manual(options: dict) -> None:
    """Экран без автообновления: график не перерисовывается сам.

    Так двигать и приближать его заметно плавнее — браузер не перестраивает
    фигуру каждые несколько секунд.
    """
    show_market_body(options)


def show_market(options: dict) -> None:
    """Выбирает режим обновления: с таймером или по кнопке."""
    if options.get("auto_refresh", True):
        show_market_auto(options)
    else:
        show_market_manual(options)


def main() -> None:
    st.set_page_config(
        page_title="Crypto Futures Analyzer",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("📊 Crypto Futures Analyzer")
    st.caption(
        "Анализ фьючерсного рынка без автоматической торговли: уровни, структура, "
        "имбалансы, стакан, вероятные направления и проверенные кандидаты на вход."
    )
    options = render_sidebar()
    show_market(options)
    st.divider()
    st.caption(
        "Программа показывает расчётные сценарии и не является торговым "
        "советом. Все расстояния считаются в ATR — единице волатильности."
    )


main()
