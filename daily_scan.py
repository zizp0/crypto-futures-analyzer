"""Ежедневный авто-скан: анализатор -> проверка нейросетью -> сделки в журнал.

Запускается планировщиком Windows раз в сутки (см. daily_scan.cmd и задание
"CryptoAnalyzerDailyScan"). Делает то же, что и ручной режим на сайте:

  1. сканирует все пары анализатором (как кнопка «Просканировать все пары»);
  2. берёт только сценарии, прошедшие локальный валидатор и находящиеся
     рядом с ценой (не дальше 2 ATR — как галочка «Только сделки рядом
     с ценой» на сайте);
  3. отправляет их той же нейросети и с тем же промптом, что и кнопка
     «Проверить сценарии нейросетью» на сайте;
  4. добавляет в журнал (винрейт) только те, которые ИИ одобрил
     с уверенностью не ниже 50%;
  5. пишет подробный отчёт в daily_scan.log и daily_scan_reports/.

Таймфреймы и лимиты можно менять переменными окружения:
  DAILY_SCAN_TIMEFRAMES — список через запятую (по умолчанию 15m,30m,1h);
  DAILY_SCAN_MAX_NEW    — сколько сделок максимум добавить за прогон (6);
  DAILY_SCAN_MIN_CONF   — минимальная уверенность ИИ (0.5).
"""

from __future__ import annotations

import json
import logging
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

# тише предупреждения Streamlit при работе без веб-сервера
os.environ.setdefault("STREAMLIT_LOGGER_LEVEL", "error")

import app  # noqa: E402

# Streamlit без веб-сервера сыплет предупреждениями — они не нужны в логе
logging.getLogger("streamlit").setLevel(logging.ERROR)

TIMEZONE = "Europe/Moscow"
LOG_FILE = BASE / "daily_scan.log"
REPORTS_DIR = BASE / "daily_scan_reports"

NEAR_ATR = 2.0          # как «Зона не дальше, ATR» на сайте
MAX_CANDIDATES = 8      # сколько сценариев максимум отдаём ИИ за один таймфрейм
DEFAULT_LIMIT = 6       # сколько сделок максимум добавляем за прогон
MIN_CONFIDENCE = 0.5    # ниже этой уверенности ИИ сделку не берём

TIMEFRAMES = tuple(
    part.strip()
    for part in os.getenv("DAILY_SCAN_TIMEFRAMES", "15m,30m,1h").split(",")
    if part.strip()
)
MAX_NEW = int(os.getenv("DAILY_SCAN_MAX_NEW", str(DEFAULT_LIMIT)))
MIN_CONF = float(os.getenv("DAILY_SCAN_MIN_CONF", str(MIN_CONFIDENCE)))

# основные биржи: если Bybit недоступен, пробуем Binance
EXCHANGES = (("Bybit", "bybit"), ("Binance", "binanceusdm"))


# ---------------------------------------------------------------------
# ЛОГИ
# ---------------------------------------------------------------------

def _fix_streams() -> None:
    """Кодировка вывода: русский текст не должен ронять скан (cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def log(message: str) -> None:
    """Пишет строку в daily_scan.log (utf-8) и в консоль, если она есть."""
    line = f"[{datetime.now(ZoneInfo(TIMEZONE)).strftime('%Y-%m-%d %H:%M')}] {message}"
    try:
        with LOG_FILE.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        pass
    if sys.stdout is not None:
        try:
            print(line, flush=True)
        except (UnicodeEncodeError, OSError, ValueError):
            pass


# ---------------------------------------------------------------------
# НАСТРОЙКИ И СКАН
# ---------------------------------------------------------------------

def make_options(exchange_name: str, exchange_id: str, timeframe: str) -> dict:
    """Параметры анализа — те же, что выставляет сайт при «все пары»."""
    return {
        "exchange_name": exchange_name,
        "exchange_id": exchange_id,
        "symbol": app.PAIRS["BTC/USDT"],
        "pair": "BTC/USDT",
        "timeframe": timeframe,
        "candles": 300,
        "timezone": TIMEZONE,
        "left": 5,
        "right": 5,
        "fresh_bars": 40,
        "max_levels": 3,
        "level_merge_atr": 1.0,
        "scan_mode": "все пары (по кнопке)",
        "only_near": True,
        "near_distance_atr": NEAR_ATR,
        "max_distance_atr": 1.5,
        "fvg_min_height_atr": 0.5,
        "merge_htf_fvg": True,
        "show_forecast": True,
        "forecast_horizon": 12,
        "forecast_threshold": 0.5,
        "forecast_candles": 12.0,
        "approach_candles": 8.0,
        "trade_candles": 14.0,
        "stop_buffer_atr": 2.0,
        "min_rr": 2.0,
        "min_stop_atr": 1.0,
        "max_entry_distance_atr": 3.0,
        "only_ready_entries": False,
        "allow_counter_trend": False,
        "require_range_half": True,
        "show_levels": True,
        "show_fvg": True,
        "show_bos": True,
        "show_trade_plan": True,
        "draw_all_plans": False,
        "show_sessions": False,
        "show_book": False,
        "show_indicators": False,
        "show_rejected": False,
        "wheel_zoom": True,
        "ai_enabled": True,
        "ai_model": os.getenv("AI_MODEL", app.DEFAULT_AI_MODEL),
        "show_journal": True,
        "expire_waiting": True,
        "expire_distance_atr": 3.0,
        "auto_refresh": True,
        "journal_view": "— не показывать",
        "range_lookback": 120,
        "max_signals": 6,
    }


def scan_timeframe(timeframe: str) -> tuple[list[dict], dict, dict]:
    """Скан всех пар на одном таймфрейме.

    Возвращает (сценарии рядом с ценой, статистика для отчёта, options).
    Если Bybit не отдал вообще ничего, пробуем Binance.
    """
    stats: dict = {"timeframe": timeframe}
    options = make_options(*EXCHANGES[0], timeframe)

    for exchange_name, exchange_id in EXCHANGES:
        options = make_options(exchange_name, exchange_id, timeframe)
        try:
            found = app.scan_pairs(options)
        except Exception as error:  # noqa: BLE001 - одна биржа не должна ронять скан
            log(f"  {timeframe} · {exchange_name}: ошибка скана "
                f"{type(error).__name__}: {error}")
            continue

        valid = [c for c in found if c.get("valid")]
        shown = [
            c for c in valid
            if float(c.get("price_distance_atr", 999)) <= NEAR_ATR
        ]
        shown.sort(key=lambda c: float(c.get("price_distance_atr", 999)))
        shown = shown[:MAX_CANDIDATES]

        stats.update({
            "exchange": exchange_name,
            "exchange_id": exchange_id,
            "found": len(found),
            "valid": len(valid),
            "near": len(shown),
        })

        if found:
            return shown, stats, options

        log(f"  {timeframe} · {exchange_name}: ни одной пары не отдалось — "
            f"пробую следующую биржу")

    return [], stats, options


# ---------------------------------------------------------------------
# ПРОВЕРКА НЕЙРОСЕТЬЮ
# ---------------------------------------------------------------------

def ai_review(options: dict, shown: list[dict]) -> tuple[list[dict], dict]:
    """Отдаёт сценарии нейросети — тем же промптом, что и кнопка на сайте.

    Возвращает (одобренные ИИ сценарии, статистика для отчёта).
    """
    model = options.get("ai_model", app.DEFAULT_AI_MODEL)
    payload = app.build_scan_ai_payload(options, shown)
    stats: dict = {"asked": len(shown), "model": model}

    ok, content = app.ask_ai(payload, model)
    if not ok:
        stats["error"] = content[:300]
        log(f"  ИИ ошибка: {content[:200]}")
        return [], stats

    verdicts = app.parse_ai_verdicts(content)
    if verdicts is None:
        stats["error"] = "ответ не JSON"
        log("  ИИ ответил не JSON — сценарии не добавляю (без проверки нельзя)")
        return [], stats

    approved: list[dict] = []
    checks: list[dict] = []
    for verdict in verdicts:
        try:
            index = int(verdict.get("index", 0))
        except (TypeError, ValueError):
            index = 0
        candidate = shown[index - 1] if 1 <= index <= len(shown) else None

        confidence = verdict.get("confidence")
        try:
            confidence = float(confidence) if confidence is not None else None
        except (TypeError, ValueError):
            confidence = None

        is_valid = bool(verdict.get("valid"))
        comment = str(verdict.get("comment") or "")
        correction = str(verdict.get("correction") or "")

        if candidate is not None:
            checks.append({
                "index": index,
                "pair": candidate.get("pair"),
                "direction": candidate["direction"],
                "valid": is_valid,
                "confidence": confidence,
                "comment": comment,
            })

        if candidate is None:
            continue
        if not is_valid:
            log(f"  ИИ отклонил: {candidate.get('pair')} {candidate['direction']} "
                f"({_pct(confidence)}) — {comment[:120]}")
            continue
        if confidence is not None and confidence < MIN_CONF:
            log(f"  ИИ одобрил, но уверенность низкая: {candidate.get('pair')} "
                f"{candidate['direction']} ({_pct(confidence)}) — пропускаю")
            continue

        approved.append({
            "candidate": candidate,
            "confidence": confidence,
            "comment": comment,
            "correction": correction,
        })

    stats["verdicts"] = checks
    return approved, stats


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.0f}%"


def same_day_keys(trades: list[dict], moment: datetime) -> set[tuple]:
    """Пары «(пара, таймфрейм)», по которым сделка уже добавлена сегодня.

    Защита от повторного прогона в тот же день (например, ручной запуск и
    планировщик): иначе немного изменившиеся цены дали бы почти-дубли, а
    развернувшийся за пару минут рынок — ещё и противоположные сделки по
    одной паре и таймфрейму.
    """
    today = moment.date().isoformat()
    keys: set[tuple] = set()
    for trade in trades:
        opened = str(trade.get("opened_at") or "")
        if opened[:10] == today:
            keys.add((
                trade.get("pair"),
                trade.get("timeframe"),
            ))
    return keys


# ---------------------------------------------------------------------
# ОСНОВНОЙ СЦЕНАРИЙ
# ---------------------------------------------------------------------

def main() -> int:
    _fix_streams()
    started = datetime.now(ZoneInfo(TIMEZONE))
    log("=== старт ежедневного скана ===")
    log(f"таймфреймы: {', '.join(TIMEFRAMES)} · лимит новых сделок: {MAX_NEW} · "
        f"мин. уверенность ИИ: {MIN_CONF:.2f}")

    if not app.ai_api_key():
        log("нет ключа ИИ — пропускаю: добавлять непроверенные сделки не буду")
        return 2

    journal_before = app.load_journal()
    before_signatures = {app.trade_signature(t) for t in journal_before}
    blocked_today = same_day_keys(journal_before, started)
    log(f"в журнале сейчас сделок: {len(journal_before)}")

    all_approved: list[dict] = []
    report: dict = {
        "started_at": started.isoformat(),
        "timeframes": {},
        "journal_before": len(journal_before),
    }

    for timeframe in TIMEFRAMES:
        log(f"скан всех пар ({timeframe})...")
        shown, stats, options = scan_timeframe(timeframe)
        report["timeframes"][timeframe] = stats
        log(f"  найдено {stats.get('found', 0)}, валидных {stats.get('valid', 0)}, "
            f"рядом с ценой {stats.get('near', 0)}"
            + (f" ({stats['exchange']})" if stats.get("exchange") else ""))

        if not shown:
            continue

        log(f"  проверка ИИ: {len(shown)} сценариев...")
        approved, ai_stats = ai_review(options, shown)
        stats["ai"] = ai_stats
        for item in approved:
            candidate = item["candidate"]
            candidate["timeframe"] = timeframe  # add_marked_trades берёт ТФ кандидата
            item["timeframe"] = timeframe
            key = (candidate.get("pair"), timeframe)
            if key in blocked_today:
                log(f"  уже есть сделка за сегодня: {candidate.get('pair')} "
                    f"{timeframe} — пропускаю дубль")
                continue
            log(f"  ИИ одобрил: {candidate.get('pair')} {candidate['direction']} "
                f"({_pct(item['confidence'])}) — {item['comment'][:120]}")
            all_approved.append(item)

    report["approved"] = [
        {
            "pair": item["candidate"].get("pair"),
            "timeframe": item["timeframe"],
            "direction": item["candidate"]["direction"],
            "entry": round(float(item["candidate"]["entry_mid"]), 8),
            "stop": round(float(item["candidate"]["stop"]), 8),
            "tp1": round(float(item["candidate"]["take_profit_1"]), 8),
            "rr1": round(float(item["candidate"]["rr1"]), 2),
            "confidence": item["confidence"],
            "comment": item["comment"],
        }
        for item in all_approved
    ]

    if not all_approved:
        log("ИИ не одобрил ни одной сделки — журнал не менял")
        _write_report(report, started)
        log("=== скан завершён: добавлено 0 ===")
        return 0

    if len(all_approved) > MAX_NEW:
        log(f"одобрено {len(all_approved)}, но добавляю не больше {MAX_NEW} "
            f"(остальные {len(all_approved) - MAX_NEW} пропущены)")
        all_approved = all_approved[:MAX_NEW]

    candidates = [item["candidate"] for item in all_approved]
    options = make_options(*EXCHANGES[0], TIMEFRAMES[-1])
    added = app.add_marked_trades(candidates, options)

    journal_after = app.load_journal()
    new_trades = [
        trade for trade in journal_after
        if app.trade_signature(trade) not in before_signatures
    ]
    report["added_count"] = added
    report["journal_after"] = len(journal_after)
    report["added"] = [
        {
            "pair": trade.get("pair"),
            "timeframe": trade.get("timeframe"),
            "direction": trade.get("direction"),
            "entry": trade.get("entry_mid"),
            "stop": trade.get("stop"),
            "tp1": trade.get("tp1"),
            "rr1": trade.get("rr1"),
        }
        for trade in new_trades
    ]

    for trade in new_trades:
        log(f"добавлено в журнал: {trade.get('pair')} {trade.get('timeframe')} "
            f"{trade.get('direction')} · вход {trade.get('entry_mid')} · "
            f"стоп {trade.get('stop')} · TP1 {trade.get('tp1')} · RR {trade.get('rr1')}")

    _write_report(report, started)
    log(f"=== скан завершён: одобрено ИИ {len(all_approved)}, "
        f"добавлено в журнал {added}, всего сделок {len(journal_after)} ===")
    return 0


def _write_report(report: dict, started: datetime) -> None:
    """Сохраняет подробный отчёт прогона (удобно проверять, что сделал ИИ)."""
    try:
        REPORTS_DIR.mkdir(exist_ok=True)
        report["finished_at"] = datetime.now(ZoneInfo(TIMEZONE)).isoformat()
        report["duration_sec"] = round(
            (datetime.now(ZoneInfo(TIMEZONE)) - started).total_seconds()
        )
        path = REPORTS_DIR / f"scan_{started.strftime('%Y-%m-%d_%H-%M')}.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    except OSError as error:
        log(f"не удалось сохранить отчёт: {type(error).__name__}: {error}")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001 - при pythonw traceback иначе потеряется
        try:
            with LOG_FILE.open("a", encoding="utf-8") as handle:
                handle.write("[ошибка] " + traceback.format_exc() + "\n")
        except OSError:
            pass
        raise SystemExit(1)
