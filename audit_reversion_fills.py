#!/usr/bin/env python3
"""
针对触发事件 CSV 做“1 分钟 BBO 闪烁 vs Derive 真实成交打穿”穿透审计：
1. 核对 t0-1m, t0, t0+1m 的 Derive 盘口宽度，标记骤扩后立刻缩回的撤单真空 (FLICKER)
2. 关联 /root/data/opt_trades (exchange='derive')，检查 [t0-1m, t0+5m] 内是否有真实成交打穿我方 Maker 挂单价
"""
from __future__ import annotations

import argparse
import csv
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import duckdb


def init_duckdb(mem_limit: str, threads: int) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{mem_limit}';")
    con.execute(f"SET threads = {threads};")
    con.execute("SET preserve_insertion_order = false;")
    return con


def main():
    p = argparse.ArgumentParser(description="Audit triggered IV reversion events against real Derive trades & spread flickers")
    p.add_argument("--events-csv", type=Path, required=True, help="check_iv_reversion_windows.py 导出的事件 CSV 路径")
    p.add_argument("--data-dir", type=Path, default=Path("/root/data"), help="数据根目录 (含 rollup_1m 与 opt_trades)")
    p.add_argument("--fill-window-mins", type=int, default=5, help="挂单后等待真实成交打穿的检验窗口 (分钟，默认 5)")
    p.add_argument("--mem-limit", default="1GB")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()

    events_path = args.events_csv.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve()
    if not events_path.exists():
        raise SystemExit(f"找不到事件 CSV: {events_path}")

    with events_path.open("r", encoding="utf-8") as f:
        events = list(csv.DictReader(f))
    if not events:
        raise SystemExit("事件 CSV 为空")

    rollup_files = sorted(str(p) for p in (data_dir / "rollup_1m").glob("dt=*/hr=*.parquet"))
    trade_files = sorted(str(p) for p in (data_dir / "opt_trades").glob("exchange=derive/underlying=*/dt=*/hr=*/*.parquet"))

    con = init_duckdb(args.mem_limit, args.threads)

    print(f"[AUDIT] events={len(events)} | rollup_files={len(rollup_files)} | derive_trade_files={len(trade_files)}\n")
    header = (
        f"{'UTC_TIME':<16} {'SESS':<12} {'UND':<4} {'EXP':<6} {'T':<1} {'STRIKE':>7} {'SIDE':<8} "
        f"{'DIS_V':>6} {'HL_m':>5} {'SPD0$':>6} {'SPD-1$':>6} {'SPD+1$':>6} "
        f"{'FLICKER?':<8} {'TRD_N':>5} {'TOUCH?':<6} {'MT30$':>8}"
    )
    print(header)
    print("-" * len(header))

    flicker_cnt = 0
    touched_cnt = 0
    any_trade_cnt = 0
    touched_mt_pnls: List[float] = []
    non_flicker_mt_pnls: List[float] = []

    for ev in events:
        ts_min = int(ev["ts_min"])
        t0_dt = datetime.fromtimestamp(ts_min * 60, tz=timezone.utc)
        t0_str = t0_dt.strftime("%Y-%m-%d %H:%M:%S+00")
        und = ev["underlying"]
        exp_ts = f"{ev['expiry']} 08:00:00+00"
        ot = ev["type"]
        strike = float(ev["strike"])
        side = ev["side"]
        mt30 = float(ev["mt_net_30m"]) if ev.get("mt_net_30m") not in ("", "nan", None) else math.nan

        bbo_map: Dict[int, tuple] = {}
        if rollup_files:
            rows = con.execute(f"""
                SELECT
                    CAST(FLOOR(EXTRACT(EPOCH FROM ts_1m) / 60.0) AS BIGINT) - {ts_min} AS rel_m,
                    best_bid, best_ask
                FROM read_parquet({rollup_files})
                WHERE exchange = 'derive'
                  AND underlying = '{und}'
                  AND expiry_ts = TIMESTAMPTZ '{exp_ts}'
                  AND option_type = '{ot}'
                  AND strike = {strike}
                  AND ts_1m BETWEEN (TIMESTAMPTZ '{t0_str}' - INTERVAL '1 minute')
                                AND (TIMESTAMPTZ '{t0_str}' + INTERVAL '1 minute');
            """).fetchall()
            for rel_m, b, a in rows:
                if b is not None and a is not None and b > 0 and a > b:
                    bbo_map[int(rel_m)] = (float(b), float(a))

        b0, a0 = bbo_map.get(0, (math.nan, math.nan))
        bm1, am1 = bbo_map.get(-1, (math.nan, math.nan))
        bp1, ap1 = bbo_map.get(1, (math.nan, math.nan))
        spd0 = a0 - b0 if math.isfinite(b0) else math.nan
        spdm1 = am1 - bm1 if math.isfinite(bm1) else math.nan
        spdp1 = ap1 - bp1 if math.isfinite(bp1) else math.nan

        # 触发瞬间盘口较前 1 分钟骤扩 >= 1.5x，且下一分钟立刻缩回 <= 0.75x => 典型单边撤单闪烁
        is_flicker = (
            math.isfinite(spd0) and math.isfinite(spdm1) and math.isfinite(spdp1)
            and spdm1 > 0 and spd0 >= 1.5 * spdm1 and spdp1 <= 0.75 * spd0
        )
        if is_flicker:
            flicker_cnt += 1
        elif math.isfinite(mt30):
            non_flicker_mt_pnls.append(mt30)

        trd_cnt = 0
        touched = False
        if trade_files and math.isfinite(b0):
            trd_rows = con.execute(f"""
                SELECT price, size, side
                FROM read_parquet({trade_files})
                WHERE underlying = '{und}'
                  AND expiry_ts = TIMESTAMPTZ '{exp_ts}'
                  AND option_type = '{ot}'
                  AND strike = {strike}
                  AND recv_ts BETWEEN (TIMESTAMPTZ '{t0_str}' - INTERVAL '1 minute')
                                  AND (TIMESTAMPTZ '{t0_str}' + INTERVAL '{args.fill_window_mins} minutes');
            """).fetchall()
            trd_cnt = len(trd_rows)
            for px, _sz, _sd in trd_rows:
                if px is None:
                    continue
                px_f = float(px)
                if (side == "BUY_VOL" and px_f <= b0 + 1e-6) or (side == "SELL_VOL" and px_f >= a0 - 1e-6):
                    touched = True
                    break

        if trd_cnt > 0:
            any_trade_cnt += 1
        if touched:
            touched_cnt += 1
            if math.isfinite(mt30):
                touched_mt_pnls.append(mt30)

        fmt = lambda v: f"{v:6.1f}" if math.isfinite(v) else "   n/a"
        hl_s = ev["half_life_m"] if ev.get("half_life_m") not in ("", "nan") else "n/a"
        print(
            f"{t0_dt.strftime('%m-%d %H:%M UTC'):<16} {ev['session']:<12} {und:<4} {ev['expiry'][5:]:<6} "
            f"{ot:<1} {strike:>7.0f} {side:<8} {float(ev['entry_disloc_v']):>6.2f} {hl_s:>5} "
            f"{fmt(spd0)} {fmt(spdm1)} {fmt(spdp1)} "
            f"{'YES' if is_flicker else 'no':<8} {trd_cnt:>5} {'YES' if touched else 'no':<6} "
            f"{(f'{mt30:8.2f}' if math.isfinite(mt30) else '     n/a')}"
        )

    n = len(events)
    print("\n=== AUDIT SUMMARY ===")
    print(f"Total events               : {n}")
    print(f"1-min BBO Flicker suspects : {flicker_cnt}/{n} ({flicker_cnt/n*100:.1f}%%)")
    print(f"Any Derive trade in window : {any_trade_cnt}/{n} ({any_trade_cnt/n*100:.1f}%%)")
    print(f"Price TOUCHED Maker level  : {touched_cnt}/{n} ({touched_cnt/n*100:.1f}%%)")
    if non_flicker_mt_pnls:
        s = sorted(non_flicker_mt_pnls)
        print(f"Non-flicker MT30$ (n={len(s)}) : median=${s[len(s)//2]:.2f}, mean=${sum(s)/len(s):.2f}")
    if touched_mt_pnls:
        s = sorted(touched_mt_pnls)
        print(f"Trade-touched MT30$ (n={len(s)}): median=${s[len(s)//2]:.2f}, mean=${sum(s)/len(s):.2f}")


if __name__ == "__main__":
    main()