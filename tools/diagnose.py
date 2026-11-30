"""Диагностика без сайта: что находит анализатор на живых данных.

Полезно, когда кажется, что «программа ничего не видит»: здесь видно, сколько
нашлось фракталов, уровней, зон FVG, событий BOS и кандидатов, и по какой
причине кандидат отклонён.

Запуск:
    .venv\\Scripts\\python.exe tools\\diagnose.py                      (BTC/USDT 30m)
    .venv\\Scripts\\python.exe tools\\diagnose.py ETH/USDT 1h 500
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app  # noqa: E402

DEFAULTS = {
    "exchange_name": "Bybit",
    "exchange_id": "bybit",
    "timeframe": "30m",
    "candles": 300,
    "timezone": "Europe/Moscow",
    "left": 2,
    "right": 2,
    "fresh_bars": 40,
    "max_levels": 3,
    "level_merge_atr": 0.5,
    "max_distance_atr": 1.5,
    "stop_buffer_atr": 0.6,
    "min_rr": 2.0,
    "min_stop_atr": 0.4,
    "max_entry_distance_atr": 3.0,
    "only_ready_entries": False,
    "require_range_half": True,
    "show_forecast": False,
    "forecast_horizon": 12,
    "forecast_threshold": 0.5,
    "range_lookback": 120,
    "max_signals": 6,
}


def main() -> int:
    pair = sys.argv[1] if len(sys.argv) > 1 else "BTC/USDT"
    timeframe = sys.argv[2] if len(sys.argv) > 2 else DEFAULTS["timeframe"]
    candles = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULTS["candles"]

    if pair not in app.PAIRS:
        print(f"Неизвестная пара {pair}. Доступны: {', '.join(app.PAIRS)}")
        return 2

    options = dict(DEFAULTS)
    options.update({
        "symbol": app.PAIRS[pair],
        "pair": pair,
        "timeframe": timeframe,
        "candles": candles,
        "show_book": True,
        "show_sessions": True,
    })

    # весь разбор — той же функцией, что и на сайте, чтобы результаты совпадали
    data = app.analyse_market(options, options["symbol"], timeframe)
    df = data["df"]
    info = data["info"]
    atr = data["atr"]
    price = data["price"]
    fractals = data["fractals"]
    bias = data["bias"]
    supports = data["supports"]
    resistances = data["resistances"]
    zones = data["zones"]
    attached = data["zones_with_levels"]
    near = data["near_level_zones"]
    bos = data["bos_events"]
    htf = data["htf"]
    candidates = data["candidates"]

    print(f"{pair} {timeframe}: свечей {len(df)}, цена {app.fmt_price(price)}, "
          f"ATR {app.fmt_price(atr)}")
    bias_ru = {"bullish": "бычья", "bearish": "медвежья"}.get(bias, "боковик")
    print(f"Фракталы: максимумов {sum(1 for f in fractals if f['kind'] == 'high')}, "
          f"минимумов {sum(1 for f in fractals if f['kind'] == 'low')}, структура: {bias_ru}")
    if htf:
        print(f"Старший таймфрейм {htf['timeframe']}: "
              f"{app.TREND_LABELS.get(htf['trend'], htf['trend'])}, "
              f"структура {htf['bias']}")
    print(f"RSI (14): {float(df['rsi_14'].iloc[-1]):.1f}, "
          f"MACD-гистограмма: {app.fmt_price(float(df['macd_hist'].iloc[-1]))}")
    print("Поддержка:     " + (", ".join(f"{app.fmt_price(l['price'])}×{l['touches']}" for l in supports) or "нет"))
    print("Сопротивление: " + (", ".join(f"{app.fmt_price(l['price'])}×{l['touches']}" for l in resistances) or "нет"))

    print(f"\nАктивных FVG: {len(zones)}, из них рядом с уровнем: {len(near)}")
    for zone in attached:
        mark = "← рядом с уровнем" if zone["near_level"] else ""
        print(f"  {zone['type']:8} {app.fmt_price(zone['low'])} – {app.fmt_price(zone['high'])}"
              f"  возраст {zone['age']:>3} св., заполнен {zone['fill_ratio'] * 100:5.1f}%"
              f"  до уровня {zone['distance_atr']:.2f} ATR  {mark}")

    print(f"\nСобытия BOS: {len(bos)}")
    for event in bos:
        print(f"  {event['type']:8} уровень {app.fmt_price(event['level'])}, "
              f"{event['bars_since']} свечей назад, сила {event['strength_atr']:.2f} ATR")

    print(f"\nКандидаты: {len(candidates)}")
    for candidate in candidates:
        print(f"  {candidate['direction']:5} вход {app.fmt_price(candidate['zone_low'])} – "
              f"{app.fmt_price(candidate['zone_high'])}, стоп {app.fmt_price(candidate['stop'])}, "
              f"TP1 {candidate['rr1']:.2f}R · TP2 {candidate['rr2']:.2f}R · "
              f"TP3 {candidate.get('rr3', 0):.2f}R, "
              f"итог: {'подходит' if candidate['valid'] else 'не подходит'}")
        for check in candidate["checks"]:
            if not check["ok"]:
                mark = "✗" if check["check"] in app.CRITICAL_CHECKS else "•"
                print(f"        {mark} {check['check']}: {check['detail']}")

    bids, asks = app.fetch_order_book_data(options["exchange_id"], options["symbol"], limit=1000)
    print(f"\nСтакан: bid {len(bids)}, ask {len(asks)}")

    forecast = app.direction_forecast(
        df, horizon=options["forecast_horizon"], threshold_atr=options["forecast_threshold"]
    )
    if forecast:
        probabilities = forecast["probabilities"]
        baseline = forecast["baseline"]
        print(f"\nПрогноз направления (горизонт {forecast['horizon']} свечей):")
        print(f"  вверх {probabilities['up'] * 100:.0f}% | боковик {probabilities['flat'] * 100:.0f}% | "
              f"вниз {probabilities['down'] * 100:.0f}%  "
              f"(по {forecast['samples']} похожим случаям из {forecast['history_size']})")
        print(f"  без учёта состояния рынка было бы: {baseline['up'] * 100:.0f}% / "
              f"{baseline['flat'] * 100:.0f}% / {baseline['down'] * 100:.0f}%")
        print(f"  ориентиры: вверх {app.fmt_price(forecast['target_up'])}, "
              f"вниз {app.fmt_price(forecast['target_down'])}, "
              f"боковик {app.fmt_price(forecast['flat_low'])} – {app.fmt_price(forecast['flat_high'])}")
    else:
        print("\nПрогноз направления: мало истории (увеличьте число свечей)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
