#!/usr/bin/env python3
"""
HYPE 677 笔真实成交方向拆解 + 成交驱动 (Trade-Driven) 盘口冲击/回归/跨所对冲分析器
基于 /root/data/opt_trades 与 /root/data/rollup_1m，低内存 DuckDB + 纯 NumPy 向量化 (兼容 Python 3.14)。

核心设计 (吸取 BTC/ETH 77.3% 空盘闪烁教训):
1. 第一部分：全面拆解 Derive HYPE 真实成交方向、到期日、C/P、RFQ vs CLOB 集中度及 Top 重叠合约。
2. 第二部分：严格由真实成交 (opt_trades) 触发事件，彻底杜绝“盘口撤单真空”假信号：
   - 将同合约同分钟同方向的真实成交聚合为 Trade Episode，用真实成交 VWAP 反算 Black-76 trade_iv
   - 对照同分钟 Coinbase USDC 公允 IV，检验：
     (a) Instant Edge：Taker 成交价相对 Coinbase Mid IV 是否给出了折价/溢价
     (b) 跨所秒对冲 (Cross-Hedge)：Derive Maker 接单 + 当分钟 Coinbase Taker 对冲的扣费净利
     (c) 单所回归 vs 毒流跟随 (+5m/+15m/+30m/+60m)：区分“Derive 自身回归 (可赚)”与“Coinbase 跟随 Derive (毒流)”
     (d) 严格扣除 Maker/Taker 手续费的单所平仓净利 (MT_NET)
"""
from __future__ import annotations

import argparse
import csv
import gc
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np

HORIZONS = (5, 15, 30, 60)


# ==========================================
# 1. 纯 NumPy 向量化 Black-76 (无 scipy 依赖)
# ==========================================
def np_erf(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (
        ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
          - 0.284496736) * t + 0.254829592) * t
    ) * np.exp(-ax * ax)
    return sign * y


def np_norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np_erf(x / math.sqrt(2.0)))


def np_norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def black76_price_vec(
    F: np.ndarray, K: np.ndarray, T: np.ndarray, sigma: np.ndarray, is_call: np.ndarray
) -> np.ndarray:
    sqrt_T = np.sqrt(np.maximum(T, 1e-12))
    vol_sqrt_T = np.maximum(sigma * sqrt_T, 1e-12)
    d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T
    call_px = F * np_norm_cdf(d1) - K * np_norm_cdf(d2)
    put_px = K * np_norm_cdf(-d2) - F * np_norm_cdf(-d1)
    return np.where(is_call, call_px, put_px)


def implied_vol_vec(
    price: np.ndarray,
    F: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    is_call: np.ndarray,
    n_iter: int = 40,
) -> np.ndarray:
    price = np.asarray(price, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    is_call = np.asarray(is_call, dtype=bool)

    intrinsic = np.where(is_call, np.maximum(F - K, 0.0), np.maximum(K - F, 0.0))
    valid = (
        np.isfinite(price) & np.isfinite(F) & np.isfinite(K) & np.isfinite(T)
        & (F > 0.0) & (K > 0.0) & (T > 0.0) & (price > intrinsic + 1e-6)
    )
    iv = np.full(price.shape, np.nan, dtype=np.float64)
    if not np.any(valid):
        return iv

    p_v, F_v, K_v, T_v, c_v = price[valid], F[valid], K[valid], T[valid], is_call[valid]
    lo = np.full_like(p_v, 0.005)
    hi = np.full_like(p_v, 6.0)
    in_bounds = (black76_price_vec(F_v, K_v, T_v, lo, c_v) < p_v) & (
        black76_price_vec(F_v, K_v, T_v, hi, c_v) > p_v
    )
    if not np.any(in_bounds):
        return iv

    p_b, F_b, K_b, T_b, c_b = p_v[in_bounds], F_v[in_bounds], K_v[in_bounds], T_v[in_bounds], c_v[in_bounds]
    lo_b, hi_b = lo[in_bounds], hi[in_bounds]
    for _ in range(n_iter):
        mid = 0.5 * (lo_b + hi_b)
        above = black76_price_vec(F_b, K_b, T_b, mid, c_b) > p_b
        hi_b = np.where(above, mid, hi_b)
        lo_b = np.where(above, lo_b, mid)

    tmp = np.full_like(p_v, np.nan)
    tmp[in_bounds] = 0.5 * (lo_b + hi_b)
    iv[valid] = tmp
    return iv


def black76_vega_delta_vec(
    F: np.ndarray, K: np.ndarray, T: np.ndarray, sigma: np.ndarray, is_call: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    sqrt_T = np.sqrt(np.maximum(T, 1e-12))
    vol_sqrt_T = np.maximum(sigma * sqrt_T, 1e-12)
    d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / vol_sqrt_T
    vega_1vol = F * np_norm_pdf(d1) * sqrt_T * 0.01
    delta = np.where(is_call, np_norm_cdf(d1), np_norm_cdf(d1) - 1.0)
    return vega_1vol, delta


def opt_fee_scalar(index_px: float, opt_px: float, rate: float, cap_pct: float = 0.125) -> float:
    return min(rate * index_px, cap_pct * max(opt_px, 0.0))


# ==========================================
# 2. DuckDB 初始化与通用输出工具
# ==========================================
def init_duckdb(mem_limit: str, threads: int, temp_dir: str) -> duckdb.DuckDBPyConnection:
    Path(temp_dir).mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{mem_limit}';")
    con.execute(f"SET threads = {threads};")
    con.execute("SET preserve_insertion_order = false;")
    con.execute(f"SET temp_directory = '{temp_dir}';")
    return con


def _fmt_strike(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def print_table(title: str, rows: List[Dict[str, Any]], cols: List[Tuple[str, str, int]], limit: int = 30):
    print(f"\n=== {title} (showing {min(len(rows), limit)} / {len(rows)}) ===")
    if not rows:
        print("  (No matching records)")
        return
    header = " ".join(f"{lbl:>{w}}" for _, lbl, w in cols)
    print(header)
    print("-" * len(header))
    for r in rows[:limit]:
        parts = []
        for k, _, w in cols:
            v = r.get(k, "")
            if isinstance(v, float) and math.isnan(v):
                s, align = "n/a", ">"
            elif isinstance(v, (int, float)):
                s, align = str(v), ">"
            else:
                s, align = str(v), "<"
            parts.append(f"{s:{align}{w}}")
        print(" ".join(parts))


def save_csv(path: Path, rows: List[Dict[str, Any]]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[SAVED] {path} ({len(rows)} rows)")


# ==========================================
# 3. 第一部分：HYPE 真实成交方向、RFQ 与主力合约拆解
# ==========================================
def run_flow_breakdown(
    con: duckdb.DuckDBPyConnection,
    derive_trade_files: List[str],
    all_trade_files: List[str],
    since: str,
):
    # 1A. Derive 总体按 [RFQ/CLOB x C/P x Taker方向] 净失衡汇总
    q_net = f"""
    SELECT
        CASE WHEN is_block_trade = 1 THEN 'RFQ' ELSE 'CLOB' END AS flow_type,
        option_type AS t,
        lower(side) AS taker_side,
        count(*) AS trades,
        round(sum(size), 1) AS qty,
        round(sum(price * size), 0) AS prem_usd,
        round(sum(index_price * size), 0) AS notl_usd,
        round(median(price * size), 1) AS med_prem$
    FROM read_parquet({derive_trade_files})
    WHERE recv_ts >= TIMESTAMPTZ '{since}'
    GROUP BY 1, 2, 3
    ORDER BY 1, 2, 3;
    """
    rows_net = [
        dict(zip(["flow_type", "t", "taker_side", "trades", "qty", "prem_usd", "notl_usd", "med_prem$"], r))
        for r in con.execute(q_net).fetchall()
    ]
    print_table(
        "PART 1A. Derive HYPE Net Order-Flow Imbalance (CLOB vs RFQ x Call/Put x Taker Side)",
        rows_net,
        [
            ("flow_type", "FLOW", 5), ("t", "T", 1), ("taker_side", "TK_SIDE", 7),
            ("trades", "TRADES", 6), ("qty", "QTY", 9), ("prem_usd", "PREM$", 9),
            ("notl_usd", "NOTL$", 10), ("med_prem$", "MED_P$", 8),
        ],
        limit=20,
    )

    # 1B. Derive 按 [到期日 x C/P x 是否RFQ x Taker方向] Top 20 资金流
    q_exp = f"""
    SELECT
        strftime(expiry_ts, '%Y-%m-%d') AS expiry,
        option_type AS t,
        CASE WHEN is_block_trade = 1 THEN 'RFQ' ELSE 'CLOB' END AS flow,
        lower(side) AS tk_side,
        count(*) AS n,
        round(sum(price * size), 0) AS prem_usd,
        round(sum(index_price * size), 0) AS notl_usd,
        round(median(price * size), 1) AS med_prem$
    FROM read_parquet({derive_trade_files})
    WHERE recv_ts >= TIMESTAMPTZ '{since}'
    GROUP BY 1, 2, 3, 4
    HAVING sum(price * size) >= 500
    ORDER BY prem_usd DESC
    LIMIT 20;
    """
    rows_exp = [
        dict(zip(["expiry", "t", "flow", "tk_side", "n", "prem_usd", "notl_usd", "med_prem$"], r))
        for r in con.execute(q_exp).fetchall()
    ]
    print_table(
        "PART 1B. Derive HYPE Top Flows by [Expiry x C/P x Flow x Taker Side] (Prem >= $500)",
        rows_exp,
        [
            ("expiry", "EXPIRY", 10), ("t", "T", 1), ("flow", "FLOW", 4), ("tk_side", "TK_SIDE", 7),
            ("n", "N", 4), ("prem_usd", "PREM$", 9), ("notl_usd", "NOTL$", 10), ("med_prem$", "MED_P$", 8),
        ],
        limit=20,
    )

    # 1C. 双所 (Derive vs Coinbase USDC) 按标准化四元组聚合 Top 15 活跃合约
    q_top = f"""
    SELECT
        strftime(expiry_ts, '%Y-%m-%d') AS expiry,
        option_type AS t,
        strike,
        sum(CASE WHEN exchange = 'derive' THEN 1 ELSE 0 END) AS d_n,
        sum(CASE WHEN exchange = 'derive' AND is_block_trade = 1 THEN 1 ELSE 0 END) AS d_rfq,
        round(sum(CASE WHEN exchange = 'derive' AND lower(side) = 'buy'  THEN price * size ELSE 0 END), 0) AS d_buy$,
        round(sum(CASE WHEN exchange = 'derive' AND lower(side) = 'sell' THEN price * size ELSE 0 END), 0) AS d_sell$,
        sum(CASE WHEN exchange = 'coinbase_usdc' THEN 1 ELSE 0 END) AS c_n,
        round(sum(CASE WHEN exchange = 'coinbase_usdc' THEN price * size ELSE 0 END), 0) AS c_prem$
    FROM read_parquet({all_trade_files}, hive_partitioning=true)
    WHERE recv_ts >= TIMESTAMPTZ '{since}'
    GROUP BY 1, 2, 3
    ORDER BY (d_buy$ + d_sell$ + c_prem$) DESC
    LIMIT 15;
    """
    rows_top = []
    for r in con.execute(q_top).fetchall():
        rows_top.append({
            "expiry": r[0], "t": r[1], "strike": _fmt_strike(float(r[2])),
            "d_n": int(r[3]), "d_rfq": int(r[4]),
            "d_buy$": round(float(r[5]), 0), "d_sell$": round(float(r[6]), 0),
            "c_n": int(r[7]), "c_prem$": round(float(r[8]), 0),
        })
    print_table(
        "PART 1C. Top 15 Most Active HYPE Contracts Across Derive & Coinbase USDC",
        rows_top,
        [
            ("expiry", "EXPIRY", 10), ("t", "T", 1), ("strike", "STRIKE", 7),
            ("d_n", "D_N", 4), ("d_rfq", "D_RFQ", 5), ("d_buy$", "D_BUY$", 8),
            ("d_sell$", "D_SELL$", 8), ("c_n", "C_N", 4), ("c_prem$", "C_PREM$", 8),
        ],
        limit=15,
    )

    # 1D. Derive HYPE 成交按 UTC 小时分布 (检查集中爆发时段)
    q_hr = f"""
    SELECT
        CAST(EXTRACT(HOUR FROM recv_ts) AS INTEGER) AS utc_hr,
        count(*) AS trades,
        sum(is_block_trade) AS rfq_n,
        round(sum(CASE WHEN lower(side) = 'buy'  THEN price * size ELSE 0 END), 0) AS buy_prem$,
        round(sum(CASE WHEN lower(side) = 'sell' THEN price * size ELSE 0 END), 0) AS sell_prem$,
        round(sum(price * size), 0) AS tot_prem$
    FROM read_parquet({derive_trade_files})
    WHERE recv_ts >= TIMESTAMPTZ '{since}'
    GROUP BY 1
    ORDER BY 1;
    """
    rows_hr = [
        dict(zip(["utc_hr", "trades", "rfq_n", "buy_prem$", "sell_prem$", "tot_prem$"], r))
        for r in con.execute(q_hr).fetchall()
    ]
    print_table(
        "PART 1D. Derive HYPE Hourly UTC Trade & RFQ Distribution",
        rows_hr,
        [
            ("utc_hr", "UTC_H", 5), ("trades", "TRADES", 6), ("rfq_n", "RFQ", 4),
            ("buy_prem$", "TK_BUY$", 9), ("sell_prem$", "TK_SELL$", 9), ("tot_prem$", "TOT$", 9),
        ],
        limit=24,
    )


# ==========================================
# 4. 第二部分：成交驱动 (Trade-Driven) 盘口冲击、回归与跨所对冲评估
# ==========================================
def evaluate_trade_driven_slice(
    trade_arrs: Dict[str, np.ndarray],
    book_arrs: Dict[str, np.ndarray],
    underlying: str,
    expiry_day: str,
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    """
    对单个 (underlying, expiry_day) 切片执行成交驱动回归与跨所对冲评估。
    严格按真实成交 VWAP 价格反算 trade_iv，消除空盘闪烁幻觉。
    """
    if len(trade_arrs["ts_min"]) == 0 or len(book_arrs["ts_min"]) == 0:
        return []

    b_ts = book_arrs["ts_min"].astype(np.int64, copy=False)
    b_k = book_arrs["strike"].astype(np.float64, copy=False)
    b_isc = np.asarray(book_arrs["option_type"]) == "C"
    b_F = book_arrs["F"].astype(np.float64, copy=False)
    b_idx = book_arrs["idx"].astype(np.float64, copy=False)
    b_T = book_arrs["T"].astype(np.float64, copy=False)

    d_bid = book_arrs["d_bid"].astype(np.float64, copy=False)
    d_ask = book_arrs["d_ask"].astype(np.float64, copy=False)
    c_bid = book_arrs["c_bid"].astype(np.float64, copy=False)
    c_ask = book_arrs["c_ask"].astype(np.float64, copy=False)
    c_bid_sz = book_arrs["c_bid_sz"].astype(np.float64, copy=False)
    c_ask_sz = book_arrs["c_ask_sz"].astype(np.float64, copy=False)

    d_bid_iv = implied_vol_vec(d_bid, b_F, b_k, b_T, b_isc)
    d_ask_iv = implied_vol_vec(d_ask, b_F, b_k, b_T, b_isc)
    c_bid_iv = implied_vol_vec(c_bid, b_F, b_k, b_T, b_isc)
    c_ask_iv = implied_vol_vec(c_ask, b_F, b_k, b_T, b_isc)

    d_mid_iv = 0.5 * (d_bid_iv + d_ask_iv)
    c_mid_iv = 0.5 * (c_bid_iv + c_ask_iv)
    ref_iv = np.where(np.isfinite(c_mid_iv), c_mid_iv, d_mid_iv)
    vega_1v, delta = black76_vega_delta_vec(b_F, b_k, b_T, ref_iv, b_isc)

    book_index: Dict[Tuple[int, float, int], int] = {}
    for i in range(len(b_ts)):
        book_index[(1 if bool(b_isc[i]) else 0, round(float(b_k[i]), 6), int(b_ts[i]))] = i

    def lookup_book(c_int: int, k_r: float, t_m: int) -> Optional[int]:
        idx_hit = book_index.get((c_int, k_r, t_m))
        if idx_hit is not None:
            return idx_hit
        idx_hit = book_index.get((c_int, k_r, t_m + 1))
        if idx_hit is not None:
            return idx_hit
        return book_index.get((c_int, k_r, t_m - 1))

    t_ts = trade_arrs["ts_min"].astype(np.int64, copy=False)
    t_k = trade_arrs["strike"].astype(np.float64, copy=False)
    t_isc = np.asarray(trade_arrs["option_type"]) == "C"
    t_side = np.asarray(trade_arrs["taker_side"])
    t_rfq = trade_arrs["is_rfq"].astype(np.int8, copy=False)
    t_vwap = trade_arrs["vwap_px"].astype(np.float64, copy=False)
    t_qty = trade_arrs["qty"].astype(np.float64, copy=False)
    t_prem = trade_arrs["prem_usd"].astype(np.float64, copy=False)
    t_notl = trade_arrs["notl_usd"].astype(np.float64, copy=False)
    t_cnt = trade_arrs["fills"].astype(np.int32, copy=False)

    order = np.lexsort((t_ts, t_k, t_isc.astype(np.int8)))
    last_trigger: Dict[Tuple[int, float], int] = {}

    maker_rate = args.maker_fee_bps / 10_000.0
    taker_rate = args.taker_fee_bps / 10_000.0
    fee_cap = args.fee_cap

    matched_idx: List[int] = []
    matched_b0: List[int] = []
    for oi in order:
        if float(t_prem[oi]) < args.min_prem_usd:
            continue
        c_int = 1 if bool(t_isc[oi]) else 0
        k_r = round(float(t_k[oi]), 6)
        tm = int(t_ts[oi])
        if (tm - last_trigger.get((c_int, k_r), -10**12)) < args.cooldown_mins:
            continue
        b0 = lookup_book(c_int, k_r, tm)
        if b0 is None or not math.isfinite(d_mid_iv[b0]):
            continue
        if lookup_book(c_int, k_r, tm + 15) is None and lookup_book(c_int, k_r, tm + 30) is None:
            continue
        if not math.isfinite(delta[b0]) or not (args.delta_min <= abs(float(delta[b0])) <= args.delta_max):
            continue
        last_trigger[(c_int, k_r)] = tm
        matched_idx.append(int(oi))
        matched_b0.append(int(b0))

    if not matched_idx:
        return []

    m_oi = np.array(matched_idx, dtype=np.int64)
    m_b0 = np.array(matched_b0, dtype=np.int64)
    trade_iv = implied_vol_vec(t_vwap[m_oi], b_F[m_b0], t_k[m_oi], b_T[m_b0], t_isc[m_oi])

    events: List[Dict[str, Any]] = []
    for pos, (oi, b0) in enumerate(zip(matched_idx, matched_b0)):
        tr_iv = float(trade_iv[pos])
        if not math.isfinite(tr_iv):
            continue

        c_int = 1 if bool(t_isc[oi]) else 0
        k_r = round(float(t_k[oi]), 6)
        tm = int(t_ts[oi])
        tk_side = str(t_side[oi]).lower()
        is_rfq = int(t_rfq[oi]) == 1

        # 站在 Taker 对手方 (Fade Taker / Maker 接盘):
        # Taker SELL -> 我们 BUY_VOL (+1) 以真实成交价 vwap_px 买入
        # Taker BUY  -> 我们 SELL_VOL (-1) 以真实成交价 vwap_px 卖出
        fade_dir = 1.0 if tk_side == "sell" else -1.0
        fade_str = "BUY_VOL" if fade_dir > 0 else "SELL_VOL"

        v1 = float(vega_1v[b0])
        ix0 = float(b_idx[b0])
        vwap0 = float(t_vwap[oi])
        qty0 = float(t_qty[oi])
        prem0 = float(t_prem[oi])

        bm1 = book_index.get((c_int, k_r, tm - 1))
        book_impact_v = (
            -fade_dir * (float(d_mid_iv[b0]) - float(d_mid_iv[bm1])) * 100.0
            if (bm1 is not None and math.isfinite(d_mid_iv[bm1]))
            else math.nan
        )

        cb_mid0 = float(c_mid_iv[b0])
        inst_edge_cb_v = fade_dir * (cb_mid0 - tr_iv) * 100.0 if math.isfinite(cb_mid0) else math.nan

        # 即时跨所对冲 (Cross-Hedge): Derive Maker 按真实 vwap0 成交 + 同分钟去 Coinbase Taker 对冲
        xh_net_1u = math.nan
        xh_bps = math.nan
        xh_exec_sz = math.nan
        if fade_dir > 0 and math.isfinite(c_bid[b0]) and float(c_bid[b0]) > 0:
            fee_xh = opt_fee_scalar(ix0, vwap0, maker_rate, fee_cap) + opt_fee_scalar(ix0, float(c_bid[b0]), taker_rate, fee_cap)
            xh_net_1u = (float(c_bid[b0]) - vwap0) - fee_xh
            xh_bps = (xh_net_1u / ix0) * 10_000.0
            xh_exec_sz = min(qty0, float(c_bid_sz[b0])) if math.isfinite(c_bid_sz[b0]) else math.nan
        elif fade_dir < 0 and math.isfinite(c_ask[b0]) and float(c_ask[b0]) > 0:
            fee_xh = opt_fee_scalar(ix0, vwap0, maker_rate, fee_cap) + opt_fee_scalar(ix0, float(c_ask[b0]), taker_rate, fee_cap)
            xh_net_1u = (vwap0 - float(c_ask[b0])) - fee_xh
            xh_bps = (xh_net_1u / ix0) * 10_000.0
            xh_exec_sz = min(qty0, float(c_ask_sz[b0])) if math.isfinite(c_ask_sz[b0]) else math.nan

        dt_utc = datetime.fromtimestamp(tm * 60, tz=timezone.utc)
        ev: Dict[str, Any] = {
            "ts_utc": dt_utc.strftime("%m-%d %H:%M"),
            "utc_hour": dt_utc.hour,
            "underlying": underlying,
            "expiry": expiry_day,
            "type": "C" if c_int == 1 else "P",
            "strike": _fmt_strike(float(t_k[oi])),
            "flow": "RFQ" if is_rfq else "CLOB",
            "tk_side": tk_side.upper(),
            "fade_side": fade_str,
            "fills": int(t_cnt[oi]),
            "qty": round(qty0, 1),
            "prem_usd": round(prem0, 1),
            "notl_usd": round(float(t_notl[oi]), 0),
            "delta": round(float(delta[b0]), 2),
            "vega_1v": round(v1, 4),
            "d_spd_v": round((float(d_ask_iv[b0]) - float(d_bid_iv[b0])) * 100.0, 2),
            "trade_iv_pct": round(tr_iv * 100.0, 2),
            "cb_iv_pct": round(cb_mid0 * 100.0, 2) if math.isfinite(cb_mid0) else math.nan,
            "inst_edge_v": round(inst_edge_cb_v, 2) if math.isfinite(inst_edge_cb_v) else math.nan,
            "impact_v": round(book_impact_v, 2) if math.isfinite(book_impact_v) else math.nan,
            "xh_net_1u": round(xh_net_1u, 4) if math.isfinite(xh_net_1u) else math.nan,
            "xh_bps": round(xh_bps, 1) if math.isfinite(xh_bps) else math.nan,
            "xh_exec_sz": round(xh_exec_sz, 1) if math.isfinite(xh_exec_sz) else math.nan,
        }

        for h in HORIZONS:
            bf = lookup_book(c_int, k_r, tm + h)
            if bf is None or not math.isfinite(d_mid_iv[bf]):
                ev[f"drv_mid_rev_{h}m"] = math.nan
                ev[f"cb_follow_{h}m"] = math.nan
                ev[f"mt_net_{h}m"] = math.nan
                ev[f"mt_bps_{h}m"] = math.nan
                continue

            drv_mid_rev = fade_dir * (float(d_mid_iv[bf]) - tr_iv) * 100.0
            cb_mid_f = float(c_mid_iv[bf])
            cb_follow = (
                -fade_dir * (cb_mid_f - cb_mid0) * 100.0
                if (math.isfinite(cb_mid0) and math.isfinite(cb_mid_f))
                else math.nan
            )

            if fade_dir > 0:
                exit_iv = float(d_bid_iv[bf])
                exit_px = float(d_bid[bf])
            else:
                exit_iv = float(d_ask_iv[bf])
                exit_px = float(d_ask[bf])

            if math.isfinite(exit_iv) and exit_px > 0:
                mt_iv_chg = fade_dir * (exit_iv - tr_iv) * 100.0
                mt_fee = opt_fee_scalar(ix0, vwap0, maker_rate, fee_cap) + opt_fee_scalar(
                    float(b_idx[bf]), exit_px, taker_rate, fee_cap
                )
                mt_net = mt_iv_chg * v1 - mt_fee
                mt_bps = (mt_net / ix0) * 10_000.0
            else:
                mt_net, mt_bps = math.nan, math.nan

            ev[f"drv_mid_rev_{h}m"] = round(float(drv_mid_rev), 2)
            ev[f"cb_follow_{h}m"] = round(float(cb_follow), 2) if math.isfinite(cb_follow) else math.nan
            ev[f"mt_net_{h}m"] = round(float(mt_net), 4) if math.isfinite(mt_net) else math.nan
            ev[f"mt_bps_{h}m"] = round(float(mt_bps), 1) if math.isfinite(mt_bps) else math.nan

        events.append(ev)

    return events


def summarize_td_group(label: str, evs: List[Dict[str, Any]], h: int = 30) -> Dict[str, Any]:
    n = len(evs)
    if n == 0:
        return {"group": label, "n": 0}

    def fin(key: str) -> np.ndarray:
        a = np.array([e[key] for e in evs], dtype=np.float64)
        return a[np.isfinite(a)]

    prem = fin("prem_usd")
    inst_e = fin("inst_edge_v")
    xh_bps = fin("xh_bps")
    drv_r = fin(f"drv_mid_rev_{h}m")
    cb_f = fin(f"cb_follow_{h}m")
    mt_bps = fin(f"mt_bps_{h}m")
    mt_1u = fin(f"mt_net_{h}m")

    return {
        "group": label,
        "n": n,
        "prem50$": round(float(np.median(prem)), 0) if len(prem) else math.nan,
        "edge50v": round(float(np.median(inst_e)), 2) if len(inst_e) else math.nan,
        "xh_w%": round(float(np.mean(xh_bps > 0.0) * 100.0), 1) if len(xh_bps) else math.nan,
        "xh50bp": round(float(np.median(xh_bps)), 1) if len(xh_bps) else math.nan,
        "rev_w%": round(float(np.mean(drv_r > 0.0) * 100.0), 1) if len(drv_r) else math.nan,
        "rev50v": round(float(np.median(drv_r)), 2) if len(drv_r) else math.nan,
        "cb_flw": round(float(np.median(cb_f)), 2) if len(cb_f) else math.nan,
        "mt_w%": round(float(np.mean(mt_bps > 0.0) * 100.0), 1) if len(mt_bps) else math.nan,
        "mt50bp": round(float(np.median(mt_bps)), 1) if len(mt_bps) else math.nan,
        "mtavgbp": round(float(np.mean(mt_bps)), 1) if len(mt_bps) else math.nan,
        "mt50$": round(float(np.median(mt_1u)), 4) if len(mt_1u) else math.nan,
    }


def main():
    p = argparse.ArgumentParser(
        description="HYPE 677-Trade Flow Breakdown & Trade-Driven IV Reversion / Cross-Hedge Analyzer"
    )
    p.add_argument("--data-dir", type=Path, default=Path("/root/data"))
    p.add_argument("--underlying", default="HYPE", help="目标标的 (默认 HYPE)")
    p.add_argument("--since", default="2026-12-11 04:00:00+00", help="起始 UTC 时间")
    p.add_argument("--min-prem-usd", type=float, default=150.0, help="触发成交冲击事件的单分钟最小权利金 (USD，默认 150)")
    p.add_argument("--large-prem-usd", type=float, default=500.0, help="大单分层阈值 (USD，默认 500)")
    p.add_argument("--cooldown-mins", type=int, default=15, help="同合约事件冷却去重窗口 (分钟，默认 15)")
    p.add_argument("--delta-min", type=float, default=0.10, help="最小 |Delta| (默认 0.10)")
    p.add_argument("--delta-max", type=float, default=0.80, help="最大 |Delta| (默认 0.80)")
    p.add_argument("--maker-fee-bps", type=float, default=1.0, help="Derive Maker 费率 (bps，默认 1.0 = 0.01%%)")
    p.add_argument("--taker-fee-bps", type=float, default=3.0, help="Taker 费率 (bps，默认 3.0 = 0.03%%)")
    p.add_argument("--fee-cap", type=float, default=0.125, help="单腿权利金手续费封顶比例 (默认 12.5%%)")
    p.add_argument("--mem-limit", default="1GB")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--temp-dir", default="/tmp/duckdb_spill")
    p.add_argument("--out-dir", type=Path, default=None, help="可选: 导出事件明细 CSV 目录")
    args = p.parse_args()

    t0 = time.monotonic()
    data_dir = args.data_dir.expanduser().resolve()
    und = args.underlying.upper()

    derive_trade_files = sorted(str(x) for x in (data_dir / "opt_trades").glob(f"exchange=derive/underlying={und}/dt=*/hr=*/*.parquet"))
    all_trade_files = sorted(str(x) for x in (data_dir / "opt_trades").glob(f"exchange=*/underlying={und}/dt=*/hr=*/*.parquet"))
    rollup_files = sorted(str(x) for x in (data_dir / "rollup_1m").glob("dt=*/hr=*.parquet"))

    if not derive_trade_files:
        raise SystemExit(f"未找到 Derive {und} 成交文件: {data_dir}/opt_trades/exchange=derive/underlying={und}")
    if not rollup_files:
        raise SystemExit(f"未找到 rollup_1m 文件: {data_dir}/rollup_1m")

    print(
        f"[INIT] und={und} | since={args.since} | derive_trade_files={len(derive_trade_files)} | "
        f"rollup_files={len(rollup_files)} | min_prem=${args.min_prem_usd:.0f} | cooldown={args.cooldown_mins}m",
        flush=True,
    )
    con = init_duckdb(args.mem_limit, args.threads, args.temp_dir)

    # 第一部分：真实成交方向拆解
    run_flow_breakdown(con, derive_trade_files, all_trade_files, args.since)

    # 第二部分：按到期日切片执行成交驱动回归与跨所对冲评估
    expiries = [
        r[0] for r in con.execute(f"""
            SELECT DISTINCT strftime(expiry_ts, '%Y-%m-%d') AS exp_d
            FROM read_parquet({derive_trade_files})
            WHERE recv_ts >= TIMESTAMPTZ '{args.since}'
            ORDER BY 1;
        """).fetchall()
    ]

    all_events: List[Dict[str, Any]] = []
    for exp in expiries:
        q_trades = f"""
        SELECT
            CAST(FLOOR(EXTRACT(EPOCH FROM recv_ts) / 60.0) AS BIGINT) AS ts_min,
            strike,
            option_type,
            lower(side) AS taker_side,
            max(is_block_trade) AS is_rfq,
            sum(price * size) / sum(size) AS vwap_px,
            sum(size) AS qty,
            sum(price * size) AS prem_usd,
            sum(index_price * size) AS notl_usd,
            count(*) AS fills
        FROM read_parquet({derive_trade_files})
        WHERE recv_ts >= TIMESTAMPTZ '{args.since}'
          AND expiry_ts >= TIMESTAMPTZ '{exp} 00:00:00+00'
          AND expiry_ts <  TIMESTAMPTZ '{exp} 00:00:00+00' + INTERVAL '1 day'
          AND price > 0 AND size > 0
        GROUP BY 1, 2, 3, 4;
        """
        t_arrs = con.execute(q_trades).fetchnumpy()
        if len(t_arrs["ts_min"]) == 0:
            continue

        q_book = f"""
        WITH d AS (
            SELECT
                ts_1m, expiry_ts, strike, option_type,
                best_bid, best_ask, underlying_price, index_price
            FROM read_parquet({rollup_files})
            WHERE exchange = 'derive'
              AND underlying = '{und}'
              AND expiry_ts >= TIMESTAMPTZ '{exp} 00:00:00+00'
              AND expiry_ts <  TIMESTAMPTZ '{exp} 00:00:00+00' + INTERVAL '1 day'
              AND ts_1m >= TIMESTAMPTZ '{args.since}' - INTERVAL '5 minutes'
              AND best_bid > 0 AND best_ask > best_bid
        ),
        c AS (
            SELECT
                ts_1m, expiry_ts, strike, option_type,
                best_bid, best_ask, l2_bid1_sz, l2_ask1_sz, underlying_price, index_price
            FROM read_parquet({rollup_files})
            WHERE exchange = 'coinbase_usdc'
              AND underlying = '{und}'
              AND expiry_ts >= TIMESTAMPTZ '{exp} 00:00:00+00'
              AND expiry_ts <  TIMESTAMPTZ '{exp} 00:00:00+00' + INTERVAL '1 day'
              AND ts_1m >= TIMESTAMPTZ '{args.since}' - INTERVAL '5 minutes'
              AND best_bid > 0 AND best_ask > best_bid
        )
        SELECT
            CAST(FLOOR(EXTRACT(EPOCH FROM d.ts_1m) / 60.0) AS BIGINT) AS ts_min,
            d.strike,
            d.option_type,
            COALESCE(c.underlying_price, d.underlying_price) AS F,
            COALESCE(c.index_price, d.index_price, c.underlying_price, d.underlying_price) AS idx,
            EXTRACT(EPOCH FROM (d.expiry_ts - d.ts_1m)) / (365.0 * 86400.0) AS T,
            d.best_bid AS d_bid,
            d.best_ask AS d_ask,
            c.best_bid AS c_bid,
            c.best_ask AS c_ask,
            c.l2_bid1_sz AS c_bid_sz,
            c.l2_ask1_sz AS c_ask_sz
        FROM d
        LEFT JOIN c
          ON d.ts_1m = c.ts_1m
         AND d.expiry_ts = c.expiry_ts
         AND d.strike = c.strike
         AND d.option_type = c.option_type
        WHERE COALESCE(c.underlying_price, d.underlying_price) > 0
          AND EXTRACT(EPOCH FROM (d.expiry_ts - d.ts_1m)) > 1800;
        """
        b_arrs = con.execute(q_book).fetchnumpy()
        slice_evs = evaluate_trade_driven_slice(t_arrs, b_arrs, und, exp, args)
        all_events.extend(slice_evs)
        del t_arrs, b_arrs
        gc.collect()

    sum_cols = [
        ("group", "GROUP", 18), ("n", "N", 4), ("prem50$", "PREM50$", 7),
        ("edge50v", "EDGE_V", 6), ("xh_w%", "XH_W%", 6), ("xh50bp", "XH50bp", 7),
        ("rev_w%", "REV_W%", 6), ("rev50v", "REV50v", 6), ("cb_flw", "CB_FLW", 6),
        ("mt_w%", "MT_W%", 6), ("mt50bp", "MT50bp", 7), ("mtavgbp", "MTAVbp", 7), ("mt50$", "MT50$", 8),
    ]

    # 2A. 按成交类型与方向分组 (@ +30m)
    groups_2a = [
        ("ALL_TRADES", all_events),
        ("CLOB_ALL", [e for e in all_events if e["flow"] == "CLOB"]),
        (f"CLOB_LARGE>={int(args.large_prem_usd)}$", [e for e in all_events if e["flow"] == "CLOB" and e["prem_usd"] >= args.large_prem_usd]),
        ("RFQ_BLOCK", [e for e in all_events if e["flow"] == "RFQ"]),
        ("FADE_TK_SELL(BUY)", [e for e in all_events if e["fade_side"] == "BUY_VOL"]),
        ("FADE_TK_BUY(SELL)", [e for e in all_events if e["fade_side"] == "SELL_VOL"]),
        ("EDGE_POS(>=0.5v)", [e for e in all_events if math.isfinite(e["inst_edge_v"]) and e["inst_edge_v"] >= 0.5]),
        ("EDGE_POS(>=1.5v)", [e for e in all_events if math.isfinite(e["inst_edge_v"]) and e["inst_edge_v"] >= 1.5]),
    ]
    rows_2a = [summarize_td_group(lbl, evs, h=30) for lbl, evs in groups_2a]
    print_table(
        "PART 2A. Trade-Driven Fade Performance @ +30m (Maker at Real Trade VWAP)",
        rows_2a,
        sum_cols,
        limit=20,
    )

    # 2B. 多周期回归与毒流跟随曲线 (+5m / +15m / +30m / +60m)
    rows_2b = []
    for lbl, evs in [("ALL_TRADES", all_events), ("CLOB_ALL", [e for e in all_events if e["flow"] == "CLOB"]), ("RFQ_BLOCK", [e for e in all_events if e["flow"] == "RFQ"])]:
        for h in HORIZONS:
            rows_2b.append(summarize_td_group(f"{lbl} +{h}m", evs, h=h))
    print_table(
        "PART 2B. Multi-Horizon Reversion vs Coinbase Lead-Lag (+5m/+15m/+30m/+60m)",
        rows_2b,
        sum_cols,
        limit=20,
    )

    # 2C. 按到期日拆解 (@ +30m)
    by_exp: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in all_events:
        by_exp[e["expiry"]].append(e)
    rows_2c = [summarize_td_group(exp, by_exp[exp], h=30) for exp in sorted(by_exp.keys())]
    print_table("PART 2C. Trade-Driven Breakdown by Expiry @ +30m", rows_2c, sum_cols, limit=20)

    # 2D. 权利金最大的 Top 15 真实成交冲击事件明细
    top_evs = sorted(all_events, key=lambda e: e["prem_usd"], reverse=True)
    detail_cols = [
        ("ts_utc", "UTC_TIME", 11), ("expiry", "EXPIRY", 10), ("type", "T", 1),
        ("strike", "STRK", 6), ("flow", "FLOW", 4), ("tk_side", "TK", 4),
        ("prem_usd", "PREM$", 7), ("trade_iv_pct", "TR_IV", 6), ("cb_iv_pct", "CB_IV", 6),
        ("inst_edge_v", "EDGEv", 6), ("xh_bps", "XHbp", 6), ("drv_mid_rev_30m", "REV30v", 6),
        ("cb_follow_30m", "CBFLW", 6), ("mt_bps_30m", "MT30bp", 7),
    ]
    print_table("PART 2D. Top 15 Largest Real Trade Episodes (Event-Level Audit)", top_evs, detail_cols, limit=15)

    if args.out_dir is not None:
        save_csv(args.out_dir / f"{und.lower()}_trade_driven_events.csv", all_events)

    print(f"\n[DONE] Evaluated {len(all_events)} trade episodes in {time.monotonic() - t0:.2f}s (mem_limit={args.mem_limit})")


if __name__ == "__main__":
    main()