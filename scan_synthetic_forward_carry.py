#!/usr/bin/env python3
"""
路线 A 实测验证脚本：单所 2 腿合成远期 (Synthetic Forward) vs 永续资金费率盈亏平衡扫描器
基于 /root/data/rollup_1m (USDC 线性池: derive & coinbase_usdc)，低内存 DuckDB + 纯 NumPy 向量化。

核心原理 (Put-Call Parity, 线性 USDC 合约):
1. 做多合成远期 (+ATM Call_ask - ATM Put_bid) + 做空永续 (吃正资金费率):
   - 锁死远期买入价 F_long = K + C_ask - P_bid + 2腿期权手续费
   - 持有至到期盈亏平衡永续费率 L_BE_TT = ((F_long - Index)/Index + 交割与永续摩擦) * (365/DTE)
     (越低越好；若为负值，代表 0 资金费率下建仓即倒赚基差)
2. 做空合成远期 (-ATM Call_bid + ATM Put_ask) + 做多永续 (吃负资金费率或卖高溢价基差):
   - 持有至到期净基差年化 S_NET = ((F_short - Index)/Index - 交割与永续摩擦) * (365/DTE)
     (越高越好；叠加负资金费率时双向吃息)
"""
from __future__ import annotations

import argparse
import csv
import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import numpy as np

DEFAULT_UNDERLYINGS = ["BTC", "ETH", "HYPE", "SOL"]


def init_duckdb(mem_limit: str, threads: int, temp_dir: str) -> duckdb.DuckDBPyConnection:
    Path(temp_dir).mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{mem_limit}';")
    con.execute(f"SET threads = {threads};")
    con.execute("SET preserve_insertion_order = false;")
    con.execute(f"SET temp_directory = '{temp_dir}';")
    return con


def list_rollup_files(rollup_dir: Path, dt_glob: str) -> List[str]:
    files = sorted(str(p) for p in rollup_dir.glob(f"dt={dt_glob}/hr=*.parquet"))
    if not files:
        files = sorted(str(p) for p in rollup_dir.glob("*.parquet"))
    return files


def opt_fee_vec(index_px: np.ndarray, opt_px: np.ndarray, rate: float, cap_pct: float = 0.125) -> np.ndarray:
    return np.minimum(rate * index_px, cap_pct * np.maximum(opt_px, 0.0))


def compute_syn_forward_metrics(
    arrs: Dict[str, np.ndarray],
    exchange: str,
    underlying: str,
    expiry_day: str,
    opt_taker_rate: float,
    opt_maker_rate: float,
    fee_cap: float,
    perp_rt_bps: float,
    settle_fee_bps: float,
    early_exit_days: float,
    min_samples: int,
) -> Dict[str, Any] | None:
    if len(arrs["strike"]) < min_samples:
        return None

    K = arrs["strike"].astype(np.float64, copy=False)
    idx = arrs["idx"].astype(np.float64, copy=False)
    dte = arrs["dte_days"].astype(np.float64, copy=False)

    c_bid = arrs["c_bid"].astype(np.float64, copy=False)
    c_ask = arrs["c_ask"].astype(np.float64, copy=False)
    p_bid = arrs["p_bid"].astype(np.float64, copy=False)
    p_ask = arrs["p_ask"].astype(np.float64, copy=False)
    c_bid_sz = arrs["c_bid_sz"].astype(np.float64, copy=False)
    c_ask_sz = arrs["c_ask_sz"].astype(np.float64, copy=False)
    p_bid_sz = arrs["p_bid_sz"].astype(np.float64, copy=False)
    p_ask_sz = arrs["p_ask_sz"].astype(np.float64, copy=False)

    # 1. 中间价隐含远期基差 (无摩擦基准)
    f_mid = K + 0.5 * (c_bid + c_ask) - 0.5 * (p_bid + p_ask)
    mid_basis_bps = (f_mid - idx) / idx * 10_000.0
    mid_basis_apr = (f_mid - idx) / idx * (365.0 / dte) * 100.0

    # 2. 2 腿合成远期真实盘口半价差成本 (bps of Index)
    two_leg_half_spd_bps = 0.5 * ((c_ask - c_bid) + (p_ask - p_bid)) / idx * 10_000.0

    # 3. 做多合成远期 (+C_ask - P_bid) 含期权手续费与交割/永续摩擦
    fee_long_tt = opt_fee_vec(idx, c_ask, opt_taker_rate, fee_cap) + opt_fee_vec(idx, p_bid, opt_taker_rate, fee_cap)
    f_long_tt = K + c_ask - p_bid + fee_long_tt
    long_hold_tot_bps = ((f_long_tt - idx) / idx) * 10_000.0 + settle_fee_bps + perp_rt_bps
    long_be_fund_apr_tt = (long_hold_tot_bps / 100.0) * (365.0 / dte)

    # 1腿 Maker + 1腿 Taker 建仓优化 (较宽一腿走 Maker 省半点差与费率差)
    wider_half_spd = 0.5 * np.maximum(c_ask - c_bid, p_ask - p_bid)
    fee_long_mt = opt_fee_vec(idx, c_ask, opt_maker_rate, fee_cap) + opt_fee_vec(idx, p_bid, opt_taker_rate, fee_cap)
    f_long_mt = (K + c_ask - p_bid - wider_half_spd) + fee_long_mt
    long_hold_mt_bps = ((f_long_mt - idx) / idx) * 10_000.0 + settle_fee_bps + perp_rt_bps
    long_be_fund_apr_mt = (long_hold_mt_bps / 100.0) * (365.0 / dte)

    # 4. 做空合成远期 (-C_bid + P_ask) 持有至到期净基差年化
    fee_short_tt = opt_fee_vec(idx, c_bid, opt_taker_rate, fee_cap) + opt_fee_vec(idx, p_ask, opt_taker_rate, fee_cap)
    f_short_tt = K + c_bid - p_ask - fee_short_tt
    short_hold_net_bps = ((f_short_tt - idx) / idx) * 10_000.0 - settle_fee_bps - perp_rt_bps
    short_net_basis_apr_tt = (short_hold_net_bps / 100.0) * (365.0 / dte)

    # 5. 纯交易摩擦年化墙 (不含基差本身)：持有至到期 vs 提前 N 天平仓
    opt_tt_entry_bps = two_leg_half_spd_bps + (fee_long_tt / idx) * 10_000.0
    hold_fric_apr = ((opt_tt_entry_bps + settle_fee_bps + perp_rt_bps) / 100.0) * (365.0 / dte)
    early_fric_apr = ((2.0 * opt_tt_entry_bps + perp_rt_bps) / 100.0) * (365.0 / early_exit_days)

    # 6. 可执行瓶颈深度 (USD 名义)
    long_bbo_usd = np.minimum(c_ask_sz, p_bid_sz) * idx
    short_bbo_usd = np.minimum(c_bid_sz, p_ask_sz) * idx

    sane = (
        np.isfinite(mid_basis_apr) & np.isfinite(long_be_fund_apr_tt)
        & (np.abs(mid_basis_apr) < 500.0) & (two_leg_half_spd_bps < 500.0)
    )
    if int(np.sum(sane)) < min_samples:
        return None

    return {
        "exchange": exchange,
        "underlying": underlying,
        "expiry": expiry_day,
        "dte": round(float(np.median(dte[sane])), 1),
        "mins": int(np.sum(sane)),
        "mid_bas_bp": round(float(np.median(mid_basis_bps[sane])), 1),
        "mid_apr%": round(float(np.median(mid_basis_apr[sane])), 1),
        "spd2_bp": round(float(np.median(two_leg_half_spd_bps[sane])), 1),
        "fric_h_apr": round(float(np.median(hold_fric_apr[sane])), 1),
        "fric_5d_apr": round(float(np.median(early_fric_apr[sane])), 1),
        "lng_be_tt%": round(float(np.median(long_be_fund_apr_tt[sane])), 1),
        "lng_be_mt%": round(float(np.median(long_be_fund_apr_mt[sane])), 1),
        "lng_p10%": round(float(np.percentile(long_be_fund_apr_tt[sane], 10)), 1),
        "sht_net_tt%": round(float(np.median(short_net_basis_apr_tt[sane])), 1),
        "sht_p90%": round(float(np.percentile(short_net_basis_apr_tt[sane], 90)), 1),
        "bbo_usd50": round(float(np.median(np.minimum(long_bbo_usd[sane], short_bbo_usd[sane]))), 0),
    }


def print_table(title: str, rows: List[Dict[str, Any]], cols: List[Tuple[str, str, int]]):
    print(f"\n=== {title} ({len(rows)} rows) ===")
    if not rows:
        print("  (No matching records)")
        return
    header = " ".join(f"{lbl:>{w}}" for _, lbl, w in cols)
    print(header)
    print("-" * len(header))
    for r in rows:
        line = " ".join(
            f"{str(r.get(k, '')):{'>' if isinstance(r.get(k), (int, float)) else '<'}{w}}"
            for k, _, w in cols
        )
        print(line)


def save_csv(path: Path, rows: List[Dict[str, Any]]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[SAVED] {path} ({len(rows)} rows)")


def main():
    p = argparse.ArgumentParser(
        description="Scan Single-Venue 2-Leg Synthetic Forward Basis & Funding Break-Even APR on rollup_1m"
    )
    p.add_argument("--rollup-dir", type=Path, default=Path("/root/data/rollup_1m"))
    p.add_argument("--dt-glob", default="*", help="日期分区通配符，例如 2026-12-11 或 *")
    p.add_argument("--since", default="2026-12-11 04:00:00+00", help="起始 UTC 时间")
    p.add_argument("--underlyings", nargs="+", default=DEFAULT_UNDERLYINGS)
    p.add_argument("--exchanges", nargs="+", default=["derive", "coinbase_usdc"])
    p.add_argument("--min-dte", type=float, default=3.0, help="最小剩余天数 (默认 3.0，剔除末日轮)")
    p.add_argument("--max-dte", type=float, default=65.0, help="最大剩余天数 (默认 65.0，聚焦高周转期限)")
    p.add_argument("--min-samples", type=int, default=60, help="最少有效分钟样本数 (默认 60)")
    p.add_argument("--opt-taker-bps", type=float, default=3.0, help="期权 Taker 费率 (bps，默认 3.0 = 0.03%%)")
    p.add_argument("--opt-maker-bps", type=float, default=1.0, help="期权 Maker 费率 (bps，默认 1.0 = 0.01%%)")
    p.add_argument("--fee-cap", type=float, default=0.125, help="单腿期权权利金手续费封顶 (默认 12.5%%)")
    p.add_argument("--perp-rt-bps", type=float, default=8.0, help="永续进出双边总摩擦估算 (费率+滑点 bps，默认 8.0)")
    p.add_argument("--settle-fee-bps", type=float, default=1.5, help="期权到期单实值腿交割费 (bps，默认 1.5)")
    p.add_argument("--early-exit-days", type=float, default=5.0, help="提前平仓年化测算天数 (默认 5.0)")
    p.add_argument("--mem-limit", default="1GB")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--temp-dir", default="/tmp/duckdb_spill")
    p.add_argument("--out-csv", type=Path, default=None, help="可选: 导出汇总 CSV 路径")
    args = p.parse_args()

    t0 = time.monotonic()
    files = list_rollup_files(args.rollup_dir.expanduser().resolve(), args.dt_glob)
    if not files:
        raise SystemExit(f"未找到 rollup_1m 文件: {args.rollup_dir}")

    print(
        f"[INIT] files={len(files)} | exchs={args.exchanges} | unds={args.underlyings} | "
        f"DTE=[{args.min_dte},{args.max_dte}]d | opt_tk={args.opt_taker_bps}bp | perp_rt={args.perp_rt_bps}bp",
        flush=True,
    )
    con = init_duckdb(args.mem_limit, args.threads, args.temp_dir)
    since_clause = f"AND ts_1m >= TIMESTAMPTZ '{args.since}'" if args.since else ""

    results: List[Dict[str, Any]] = []
    for exch in args.exchanges:
        for und in [u.upper() for u in args.underlyings]:
            exp_rows = con.execute(f"""
                SELECT DISTINCT strftime(expiry_ts, '%Y-%m-%d') AS exp_d
                FROM read_parquet({files})
                WHERE exchange = '{exch}'
                  AND underlying = '{und}'
                  AND quote_ccy = 'USDC'
                  {since_clause}
                  AND EXTRACT(EPOCH FROM (expiry_ts - ts_1m)) / 86400.0 BETWEEN {args.min_dte} AND {args.max_dte}
                ORDER BY 1;
            """).fetchall()

            for (exp_d,) in exp_rows:
                q = f"""
                WITH legs AS (
                    SELECT
                        ts_1m, expiry_ts, strike, option_type,
                        best_bid, best_ask, l2_bid1_sz, l2_ask1_sz,
                        COALESCE(index_price, underlying_price) AS idx,
                        COALESCE(underlying_price, index_price) AS F_ref
                    FROM read_parquet({files})
                    WHERE exchange = '{exch}'
                      AND underlying = '{und}'
                      AND quote_ccy = 'USDC'
                      AND expiry_ts >= TIMESTAMPTZ '{exp_d} 00:00:00+00'
                      AND expiry_ts <  TIMESTAMPTZ '{exp_d} 00:00:00+00' + INTERVAL '1 day'
                      {since_clause}
                      AND best_bid > 0 AND best_ask > best_bid
                      AND l2_bid1_sz > 0 AND l2_ask1_sz > 0
                      AND COALESCE(index_price, underlying_price) > 0
                ),
                cp AS (
                    SELECT
                        c.ts_1m,
                        c.strike,
                        COALESCE(c.idx, p.idx) AS idx,
                        COALESCE(c.F_ref, p.F_ref) AS F_ref,
                        EXTRACT(EPOCH FROM (c.expiry_ts - c.ts_1m)) / 86400.0 AS dte_days,
                        c.best_bid AS c_bid, c.best_ask AS c_ask,
                        c.l2_bid1_sz AS c_bid_sz, c.l2_ask1_sz AS c_ask_sz,
                        p.best_bid AS p_bid, p.best_ask AS p_ask,
                        p.l2_bid1_sz AS p_bid_sz, p.l2_ask1_sz AS p_ask_sz,
                        row_number() OVER (
                            PARTITION BY c.ts_1m
                            ORDER BY abs(c.strike - COALESCE(c.idx, p.idx)) ASC
                        ) AS atm_rn
                    FROM legs c
                    JOIN legs p
                      ON c.ts_1m = p.ts_1m AND c.expiry_ts = p.expiry_ts AND c.strike = p.strike
                    WHERE c.option_type = 'C' AND p.option_type = 'P'
                )
                SELECT
                    strike, idx, F_ref, dte_days,
                    c_bid, c_ask, c_bid_sz, c_ask_sz,
                    p_bid, p_ask, p_bid_sz, p_ask_sz
                FROM cp
                WHERE atm_rn = 1
                  AND abs(strike - idx) / idx <= 0.12
                  AND dte_days BETWEEN {args.min_dte} AND {args.max_dte};
                """
                arrs = con.execute(q).fetchnumpy()
                row = compute_syn_forward_metrics(
                    arrs=arrs,
                    exchange=exch,
                    underlying=und,
                    expiry_day=exp_d,
                    opt_taker_rate=args.opt_taker_bps / 10_000.0,
                    opt_maker_rate=args.opt_maker_bps / 10_000.0,
                    fee_cap=args.fee_cap,
                    perp_rt_bps=args.perp_rt_bps,
                    settle_fee_bps=args.settle_fee_bps,
                    early_exit_days=args.early_exit_days,
                    min_samples=args.min_samples,
                )
                if row is not None:
                    results.append(row)
                del arrs
                gc.collect()

    results.sort(key=lambda r: (r["underlying"], r["exchange"], r["dte"]))
    cols = [
        ("exchange", "EXCH", 13), ("underlying", "UND", 4), ("expiry", "EXPIRY", 10),
        ("dte", "DTE", 5), ("mins", "MINS", 5),
        ("mid_bas_bp", "MID_bp", 6), ("mid_apr%", "MID_APR", 7),
        ("spd2_bp", "SPD2bp", 6), ("fric_h_apr", "FR_H%", 6), ("fric_5d_apr", "FR_5D%", 6),
        ("lng_be_tt%", "L_BE_TT", 7), ("lng_be_mt%", "L_BE_MT", 7), ("lng_p10%", "L_P10%", 7),
        ("sht_net_tt%", "S_NET%", 7), ("sht_p90%", "S_P90%", 7), ("bbo_usd50", "BBO50$", 7),
    ]
    print_table(
        "Route A: Single-Venue 2-Leg ATM Synthetic Forward Basis & Funding Break-Even APR",
        results,
        cols,
    )

    if args.out_csv is not None:
        save_csv(args.out_csv, results)

    print(f"\n[DONE] Scanned {len(results)} (exchange, underlying, expiry) buckets in {time.monotonic() - t0:.2f}s")


if __name__ == "__main__":
    main()