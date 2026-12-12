#!/usr/bin/env python3
"""
低内存 DuckDB + NumPy 向量化套利扫描器 (基于 /root/data/rollup_1m，兼容 Python 3.14 及 BTC/ETH/SOL/HYPE):
1. 跨所真实可执行价差扫描: derive vs coinbase_usdc
   - 统一远期价 F 反算纯 NumPy 向量化 Black-76 Bid/Ask IV、标准 Vega 与 Delta
   - 同步核算双边 Taker 净空间 (USD/合约 与 bps)、Derive Maker + Coinbase Taker 理论空间与真实 BBO 瓶颈深度
2. 单所 Box Spread 无风险年化扫描: derive 与 coinbase_usdc 各自独立扫描 (适配 $3k-$5k 单所组合保证金)
   - 严格扣除 4 腿全额 Taker 手续费 (保守下界)，过滤畸形宽盘口/穿价脏数据
   - 同步计算在目标预算 (默认 $4,000) 下的可建仓数量、锁定利润与持续分钟数
"""
from __future__ import annotations

import argparse
import csv
import gc
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import numpy as np

DEFAULT_EXPIRIES = ["2026-12-18", "2026-12-25", "2027-01-29", "2027-03-26"]
DEFAULT_UNDERLYINGS = ["HYPE"]
MIN_LOT_BY_UNDERLYING = {"BTC": 0.1, "ETH": 1.0, "SOL": 1.0, "HYPE": 1.0}


# ==========================================
# 1. 纯 NumPy 向量化 Black-76 定价 / IV / Vega / Delta
# ==========================================
def np_erf(x: np.ndarray) -> np.ndarray:
    """Abramowitz & Stegun 7.1.26 向量化 erf 近似 (最大误差 < 1.5e-7，无需 scipy)"""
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
    """向量化二分法反算 Black-76 IV (范围 0.5% ~ 600%，越界返回 NaN)"""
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
    """返回 (每 1 vol 点的美元 Vega, 远期 Delta)"""
    sqrt_T = np.sqrt(np.maximum(T, 1e-12))
    vol_sqrt_T = np.maximum(sigma * sqrt_T, 1e-12)
    d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / vol_sqrt_T
    vega_1vol = F * np_norm_pdf(d1) * sqrt_T * 0.01
    delta = np.where(is_call, np_norm_cdf(d1), np_norm_cdf(d1) - 1.0)
    return vega_1vol, delta


def opt_fee_vec(index_px: np.ndarray, opt_px: np.ndarray, rate: float, cap_pct: float = 0.125) -> np.ndarray:
    """标准期权手续费模型: min(rate * Index, cap_pct * OptionPrice)"""
    return np.minimum(rate * index_px, cap_pct * np.maximum(opt_px, 0.0))


def _px_decimals(ref_price: float) -> int:
    """按标的价格自适应保留小数位（BTC/ETH 保留 2 位，SOL/HYPE 保留 4 位）"""
    return 4 if ref_price < 500.0 else 2


def _fmt_strike(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


# ==========================================
# 2. DuckDB 资源受限连接与文件发现
# ==========================================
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


# ==========================================
# 3. 扫描模块 A: derive vs coinbase_usdc 跨所可执行价差
# ==========================================
def compute_cross_venue_metrics(
    arrs: Dict[str, np.ndarray],
    underlying: str,
    expiry_day: str,
    taker_rate: float,
    maker_rate: float,
    fee_cap: float,
    min_samples: int,
    delta_min: float,
    delta_max: float,
) -> List[Dict[str, Any]]:
    """纯 NumPy 向量化计算单个 (underlying, expiry) 切片的跨所可执行统计"""
    if len(arrs["strike"]) == 0:
        return []

    strike = arrs["strike"].astype(np.float64, copy=False)
    is_call = np.asarray(arrs["option_type"]) == "C"
    F = arrs["F"].astype(np.float64, copy=False)
    idx = arrs["idx"].astype(np.float64, copy=False)
    T = arrs["T"].astype(np.float64, copy=False)

    d_bid = arrs["d_bid"].astype(np.float64, copy=False)
    d_ask = arrs["d_ask"].astype(np.float64, copy=False)
    d_bid_sz = arrs["d_bid_sz"].astype(np.float64, copy=False)
    d_ask_sz = arrs["d_ask_sz"].astype(np.float64, copy=False)

    c_bid = arrs["c_bid"].astype(np.float64, copy=False)
    c_ask = arrs["c_ask"].astype(np.float64, copy=False)
    c_bid_sz = arrs["c_bid_sz"].astype(np.float64, copy=False)
    c_ask_sz = arrs["c_ask_sz"].astype(np.float64, copy=False)

    # 统一远期价 F 反算双所真实 Bid / Ask IV
    d_bid_iv = implied_vol_vec(d_bid, F, strike, T, is_call)
    d_ask_iv = implied_vol_vec(d_ask, F, strike, T, is_call)
    c_bid_iv = implied_vol_vec(c_bid, F, strike, T, is_call)
    c_ask_iv = implied_vol_vec(c_ask, F, strike, T, is_call)

    valid = np.isfinite(d_bid_iv) & np.isfinite(d_ask_iv) & np.isfinite(c_bid_iv) & np.isfinite(c_ask_iv)
    if not np.any(valid):
        return []

    strike, is_call = strike[valid], is_call[valid]
    F, idx, T = F[valid], idx[valid], T[valid]
    d_bid, d_ask, d_bid_sz, d_ask_sz = d_bid[valid], d_ask[valid], d_bid_sz[valid], d_ask_sz[valid]
    c_bid, c_ask, c_bid_sz, c_ask_sz = c_bid[valid], c_ask[valid], c_bid_sz[valid], c_ask_sz[valid]
    d_bid_iv, d_ask_iv, c_bid_iv, c_ask_iv = d_bid_iv[valid], d_ask_iv[valid], c_bid_iv[valid], c_ask_iv[valid]

    c_mid_iv = 0.5 * (c_bid_iv + c_ask_iv)
    vega_1vol, delta = black76_vega_delta_vec(F, strike, T, c_mid_iv, is_call)

    abs_d = np.abs(delta)
    in_band = (abs_d >= delta_min) & (abs_d <= delta_max)
    if not np.any(in_band):
        return []

    strike, is_call = strike[in_band], is_call[in_band]
    idx, vega_1vol, delta = idx[in_band], vega_1vol[in_band], delta[in_band]
    d_bid, d_ask, d_bid_sz, d_ask_sz = d_bid[in_band], d_ask[in_band], d_bid_sz[in_band], d_ask_sz[in_band]
    c_bid, c_ask, c_bid_sz, c_ask_sz = c_bid[in_band], c_ask[in_band], c_bid_sz[in_band], c_ask_sz[in_band]
    d_bid_iv, d_ask_iv, c_bid_iv, c_ask_iv = d_bid_iv[in_band], d_ask_iv[in_band], c_bid_iv[in_band], c_ask_iv[in_band]

    d_spd_vol = (d_ask_iv - d_bid_iv) * 100.0
    c_spd_vol = (c_ask_iv - c_bid_iv) * 100.0

    # 方向 A: 买 Derive / 卖 Coinbase USDC (双边 Taker)
    buy_d_tt_vol = (c_bid_iv - d_ask_iv) * 100.0
    buy_d_tt_fee = opt_fee_vec(idx, d_ask, taker_rate, fee_cap) + opt_fee_vec(idx, c_bid, taker_rate, fee_cap)
    buy_d_tt_net = (c_bid - d_ask) - buy_d_tt_fee
    buy_d_exec_sz = np.minimum(d_ask_sz, c_bid_sz)

    # 方向 A' (理论): Derive 买一挂 Maker + Coinbase 买一 Taker 卖出对冲
    buy_d_mt_fee = opt_fee_vec(idx, d_bid, maker_rate, fee_cap) + opt_fee_vec(idx, c_bid, taker_rate, fee_cap)
    buy_d_mt_net = (c_bid - d_bid) - buy_d_mt_fee

    # 方向 B: 卖 Derive / 买 Coinbase USDC (双边 Taker)
    sell_d_tt_vol = (d_bid_iv - c_ask_iv) * 100.0
    sell_d_tt_fee = opt_fee_vec(idx, d_bid, taker_rate, fee_cap) + opt_fee_vec(idx, c_ask, taker_rate, fee_cap)
    sell_d_tt_net = (d_bid - c_ask) - sell_d_tt_fee
    sell_d_exec_sz = np.minimum(d_bid_sz, c_ask_sz)

    # 方向 B' (理论): Derive 卖一挂 Maker + Coinbase 卖一 Taker 买入对冲
    sell_d_mt_fee = opt_fee_vec(idx, d_ask, maker_rate, fee_cap) + opt_fee_vec(idx, c_ask, taker_rate, fee_cap)
    sell_d_mt_net = (d_ask - c_ask) - sell_d_mt_fee

    # 向量化分组: 按 (is_call, strike) 排序切片聚合，零 Pandas 内存拷贝
    order = np.lexsort((strike, is_call.astype(np.int8)))
    k_c = is_call[order]
    k_s = strike[order]
    boundaries = np.flatnonzero((k_c[1:] != k_c[:-1]) | (k_s[1:] != k_s[:-1])) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(order)]))

    nd = _px_decimals(float(np.median(idx)))
    rows: List[Dict[str, Any]] = []
    for st, ed in zip(starts, ends):
        cnt = int(ed - st)
        if cnt < min_samples:
            continue
        sl = order[st:ed]
        b_tt, s_tt = buy_d_tt_net[sl], sell_d_tt_net[sl]
        b_mt, s_mt = buy_d_mt_net[sl], sell_d_mt_net[sl]
        b_sz, s_sz = buy_d_exec_sz[sl], sell_d_exec_sz[sl]
        sl_idx = idx[sl]

        best_dir = "BUY_D" if float(np.median(b_tt)) >= float(np.median(s_tt)) else "SELL_D"
        dom_tt = b_tt if best_dir == "BUY_D" else s_tt
        dom_mt = b_mt if best_dir == "BUY_D" else s_mt
        dom_vol = buy_d_tt_vol[sl] if best_dir == "BUY_D" else sell_d_tt_vol[sl]
        dom_sz = b_sz if best_dir == "BUY_D" else s_sz

        pos_mask = dom_tt > 0.0
        bbo_pnl = np.where(pos_mask, dom_tt * dom_sz, 0.0)
        tt_bps = (dom_tt / np.maximum(sl_idx, 1e-6)) * 10_000.0

        rows.append({
            "underlying": underlying,
            "expiry": expiry_day,
            "type": "C" if bool(k_c[st]) else "P",
            "strike": _fmt_strike(float(k_s[st])),
            "samples": cnt,
            "avg_delta": round(float(np.mean(delta[sl])), 2),
            "vega_1v": round(float(np.median(vega_1vol[sl])), nd),
            "d_spd_v": round(float(np.median(d_spd_vol[sl])), 2),
            "c_spd_v": round(float(np.median(c_spd_vol[sl])), 2),
            "dir": best_dir,
            "tt_vol_p50": round(float(np.median(dom_vol)), 2),
            "tt_net_p50": round(float(np.median(dom_tt)), nd),
            "tt_net_p95": round(float(np.percentile(dom_tt, 95)), nd),
            "tt_bps_p95": round(float(np.percentile(tt_bps, 95)), 1),
            "pos_tt_pct": round(float(np.mean(pos_mask) * 100.0), 1),
            "mt_net_p50": round(float(np.median(dom_mt)), nd),
            "mt_net_p95": round(float(np.percentile(dom_mt, 95)), nd),
            "exec_sz_p50": round(float(np.median(dom_sz)), 2),
            "bbo_pnl_p95": round(float(np.percentile(bbo_pnl, 95)), 2),
        })

    return rows


def scan_cross_venue(
    con: duckdb.DuckDBPyConnection,
    files: List[str],
    underlyings: List[str],
    expiries: List[str],
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    all_rows: List[Dict[str, Any]] = []
    taker_rate = args.taker_fee_bps / 10_000.0
    maker_rate = args.maker_fee_bps / 10_000.0
    since_clause = f"AND ts_1m >= TIMESTAMPTZ '{args.since}'" if args.since else ""

    for und in underlyings:
        for exp in expiries:
            query = f"""
            WITH base AS (
                SELECT
                    ts_1m,
                    exchange,
                    expiry_ts,
                    strike,
                    option_type,
                    best_bid,
                    best_ask,
                    l2_bid1_sz,
                    l2_ask1_sz,
                    underlying_price,
                    index_price
                FROM read_parquet({files})
                WHERE underlying = '{und}'
                  AND expiry_ts >= TIMESTAMPTZ '{exp} 00:00:00+00'
                  AND expiry_ts <  TIMESTAMPTZ '{exp} 00:00:00+00' + INTERVAL '1 day'
                  AND exchange IN ('derive', 'coinbase_usdc')
                  AND quote_ccy = 'USDC'
                  AND best_bid > 0 AND best_ask > best_bid
                  AND l2_bid1_sz > 0 AND l2_ask1_sz > 0
                  {since_clause}
            )
            SELECT
                d.strike,
                d.option_type,
                COALESCE(c.underlying_price, d.underlying_price) AS F,
                COALESCE(c.index_price, d.index_price, c.underlying_price, d.underlying_price) AS idx,
                EXTRACT(EPOCH FROM (d.expiry_ts - d.ts_1m)) / (365.0 * 86400.0) AS T,
                d.best_bid AS d_bid,
                d.best_ask AS d_ask,
                d.l2_bid1_sz AS d_bid_sz,
                d.l2_ask1_sz AS d_ask_sz,
                c.best_bid AS c_bid,
                c.best_ask AS c_ask,
                c.l2_bid1_sz AS c_bid_sz,
                c.l2_ask1_sz AS c_ask_sz
            FROM base d
            JOIN base c
              ON d.ts_1m = c.ts_1m
             AND d.expiry_ts = c.expiry_ts
             AND d.strike = c.strike
             AND d.option_type = c.option_type
            WHERE d.exchange = 'derive'
              AND c.exchange = 'coinbase_usdc'
              AND COALESCE(c.underlying_price, d.underlying_price) > 0
              AND EXTRACT(EPOCH FROM (d.expiry_ts - d.ts_1m)) > 3600;
            """
            arrs = con.execute(query).fetchnumpy()
            slice_rows = compute_cross_venue_metrics(
                arrs=arrs,
                underlying=und,
                expiry_day=exp,
                taker_rate=taker_rate,
                maker_rate=maker_rate,
                fee_cap=args.fee_cap,
                min_samples=args.min_samples,
                delta_min=args.delta_min,
                delta_max=args.delta_max,
            )
            all_rows.extend(slice_rows)
            del arrs
            gc.collect()

    return all_rows


# ==========================================
# 4. 扫描模块 B: 单所 Box Spread 无风险年化 (Long Box & Short Box 负利率套利)
# ==========================================
def compute_box_metrics(
    arrs: Dict[str, np.ndarray],
    exchange: str,
    underlying: str,
    expiry_day: str,
    mode: str,
    min_apy: float,
    max_apy: float,
    budget_usd: float,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    向量化计算 Box Spread 年化收益与小资金可落地规模:
    - mode == 'LONG_BOX' : 借出 USDC 锁息; cost_net < width => APY = (W - cost_net) / cost_net * 365 / DTE
    - mode == 'SHORT_BOX': 借入 USDC 套利; credit_net > width => 负借款利率 (无风险即期锁定正收益)
    """
    if len(arrs["k1"]) == 0:
        return [], 0

    k1 = arrs["k1"].astype(np.float64, copy=False)
    k2 = arrs["k2"].astype(np.float64, copy=False)
    dte = arrs["dte_days"].astype(np.float64, copy=False)
    cash_net = arrs["cash_net"].astype(np.float64, copy=False)
    exec_sz = arrs["exec_sz"].astype(np.float64, copy=False)
    width = k2 - k1

    if mode == "LONG_BOX":
        net_pnl = width - cash_net
        sane = (cash_net > 0.50 * width) & (net_pnl > 0.0) & (dte > 0.25)
        apy = np.where(sane, (net_pnl / cash_net) * (365.0 / dte) * 100.0, np.nan)
    else:
        net_pnl = cash_net - width
        sane = (cash_net < 1.50 * width) & (net_pnl > 0.0) & (dte > 0.25)
        apy = np.where(sane, (net_pnl / width) * (365.0 / dte) * 100.0, np.nan)

    outlier_cnt = int(np.sum(sane & (apy > max_apy)))
    keep = sane & (apy >= min_apy) & (apy <= max_apy)
    if not np.any(keep):
        return [], outlier_cnt

    k1, k2 = k1[keep], k2[keep]
    cash_net, net_pnl, apy, exec_sz, dte = (
        cash_net[keep], net_pnl[keep], apy[keep], exec_sz[keep], dte[keep]
    )

    order = np.lexsort((k2, k1))
    s_k1, s_k2 = k1[order], k2[order]
    boundaries = np.flatnonzero((s_k1[1:] != s_k1[:-1]) | (s_k2[1:] != s_k2[:-1])) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(order)]))

    min_lot = MIN_LOT_BY_UNDERLYING.get(underlying, 0.1)
    nd = _px_decimals(float(np.median(s_k2)))
    rows: List[Dict[str, Any]] = []
    for st, ed in zip(starts, ends):
        sl = order[st:ed]
        hit_mins = int(ed - st)
        w_val = float(s_k2[st] - s_k1[st])
        cost_p50 = float(np.median(cash_net[sl]))
        pnl_p50 = float(np.median(net_pnl[sl]))
        apy_p50 = float(np.median(apy[sl]))
        apy_p95 = float(np.percentile(apy[sl], 95))
        sz_p50 = float(np.median(exec_sz[sl]))
        dte_p50 = float(np.median(dte[sl]))

        unit_cap = cost_p50 if mode == "LONG_BOX" else w_val
        raw_fit = min(sz_p50, budget_usd / max(unit_cap, 1e-6))
        budget_qty = math.floor(raw_fit / min_lot) * min_lot
        budget_pnl = budget_qty * pnl_p50

        rows.append({
            "exchange": exchange,
            "mode": mode,
            "underlying": underlying,
            "expiry": expiry_day,
            "dte": round(dte_p50, 1),
            "k1": _fmt_strike(float(s_k1[st])),
            "k2": _fmt_strike(float(s_k2[st])),
            "width": round(w_val, nd),
            "hit_mins": hit_mins,
            "cost_net_p50": round(cost_p50, nd),
            "pnl_1u_p50": round(pnl_p50, nd),
            "apy_p50": round(apy_p50, 2),
            "apy_p95": round(apy_p95, 2),
            "exec_sz_p50": round(sz_p50, 2),
            "budget_qty": round(budget_qty, 2),
            "budget_pnl": round(budget_pnl, 2),
        })

    return rows, outlier_cnt


def scan_box_spreads(
    con: duckdb.DuckDBPyConnection,
    files: List[str],
    underlyings: List[str],
    expiries: List[str],
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], int]:
    all_rows: List[Dict[str, Any]] = []
    total_outliers = 0
    r = args.taker_fee_bps / 10_000.0
    cap = args.fee_cap
    since_clause = f"AND ts_1m >= TIMESTAMPTZ '{args.since}'" if args.since else ""

    for exch in ("derive", "coinbase_usdc"):
        for und in underlyings:
            for exp in expiries:
                base_cte = f"""
                WITH legs AS (
                    SELECT
                        ts_1m,
                        expiry_ts,
                        strike,
                        option_type,
                        best_bid,
                        best_ask,
                        l2_bid1_sz,
                        l2_ask1_sz,
                        COALESCE(index_price, underlying_price) AS idx
                    FROM read_parquet({files})
                    WHERE exchange = '{exch}'
                      AND underlying = '{und}'
                      AND expiry_ts >= TIMESTAMPTZ '{exp} 00:00:00+00'
                      AND expiry_ts <  TIMESTAMPTZ '{exp} 00:00:00+00' + INTERVAL '1 day'
                      AND quote_ccy = 'USDC'
                      AND best_bid > 0 AND best_ask > best_bid
                      AND l2_bid1_sz > 0 AND l2_ask1_sz > 0
                      AND (best_ask - best_bid) / best_ask <= {args.max_leg_spread_pct}
                      AND COALESCE(index_price, underlying_price) > 0
                      AND EXTRACT(EPOCH FROM (expiry_ts - ts_1m)) > 21600
                      {since_clause}
                ),
                cp AS (
                    SELECT
                        c.ts_1m,
                        c.expiry_ts,
                        c.strike,
                        COALESCE(c.idx, p.idx) AS idx,
                        c.best_bid AS c_bid, c.best_ask AS c_ask,
                        c.l2_bid1_sz AS c_bid_sz, c.l2_ask1_sz AS c_ask_sz,
                        p.best_bid AS p_bid, p.best_ask AS p_ask,
                        p.l2_bid1_sz AS p_bid_sz, p.l2_ask1_sz AS p_ask_sz
                    FROM legs c
                    JOIN legs p
                      ON c.ts_1m = p.ts_1m AND c.expiry_ts = p.expiry_ts AND c.strike = p.strike
                    WHERE c.option_type = 'C' AND p.option_type = 'P'
                )
                """

                # 1) Long Box: 买 C1(ask) + 卖 C2(bid) + 买 P2(ask) + 卖 P1(bid)
                q_long = base_cte + f"""
                SELECT
                    a.strike AS k1,
                    b.strike AS k2,
                    EXTRACT(EPOCH FROM (a.expiry_ts - a.ts_1m)) / 86400.0 AS dte_days,
                    (a.c_ask - b.c_bid + b.p_ask - a.p_bid)
                      + LEAST({r} * a.idx, {cap} * a.c_ask)
                      + LEAST({r} * b.idx, {cap} * b.c_bid)
                      + LEAST({r} * b.idx, {cap} * b.p_ask)
                      + LEAST({r} * a.idx, {cap} * a.p_bid) AS cash_net,
                    LEAST(a.c_ask_sz, b.c_bid_sz, b.p_ask_sz, a.p_bid_sz) AS exec_sz
                FROM cp a
                JOIN cp b
                  ON a.ts_1m = b.ts_1m AND a.expiry_ts = b.expiry_ts AND a.strike < b.strike
                WHERE (b.strike - a.strike) > (
                    (a.c_ask - b.c_bid + b.p_ask - a.p_bid)
                      + LEAST({r} * a.idx, {cap} * a.c_ask)
                      + LEAST({r} * b.idx, {cap} * b.c_bid)
                      + LEAST({r} * b.idx, {cap} * b.p_ask)
                      + LEAST({r} * a.idx, {cap} * a.p_bid)
                );
                """
                arr_l = con.execute(q_long).fetchnumpy()
                rows_l, out_l = compute_box_metrics(
                    arr_l, exch, und, exp, "LONG_BOX",
                    args.min_box_apy, args.max_box_apy, args.budget_usd,
                )
                all_rows.extend(rows_l)
                total_outliers += out_l
                del arr_l

                # 2) Short Box 负利率套利: 卖 C1(bid) + 买 C2(ask) + 卖 P2(bid) + 买 P1(ask)
                q_short = base_cte + f"""
                SELECT
                    a.strike AS k1,
                    b.strike AS k2,
                    EXTRACT(EPOCH FROM (a.expiry_ts - a.ts_1m)) / 86400.0 AS dte_days,
                    (a.c_bid - b.c_ask + b.p_bid - a.p_ask)
                      - LEAST({r} * a.idx, {cap} * a.c_bid)
                      - LEAST({r} * b.idx, {cap} * b.c_ask)
                      - LEAST({r} * b.idx, {cap} * b.p_bid)
                      - LEAST({r} * a.idx, {cap} * a.p_ask) AS cash_net,
                    LEAST(a.c_bid_sz, b.c_ask_sz, b.p_bid_sz, a.p_ask_sz) AS exec_sz
                FROM cp a
                JOIN cp b
                  ON a.ts_1m = b.ts_1m AND a.expiry_ts = b.expiry_ts AND a.strike < b.strike
                WHERE (
                    (a.c_bid - b.c_ask + b.p_bid - a.p_ask)
                      - LEAST({r} * a.idx, {cap} * a.c_bid)
                      - LEAST({r} * b.idx, {cap} * b.c_ask)
                      - LEAST({r} * b.idx, {cap} * b.p_bid)
                      - LEAST({r} * a.idx, {cap} * a.p_ask)
                ) > (b.strike - a.strike);
                """
                arr_s = con.execute(q_short).fetchnumpy()
                rows_s, out_s = compute_box_metrics(
                    arr_s, exch, und, exp, "SHORT_BOX",
                    args.min_box_apy, args.max_box_apy, args.budget_usd,
                )
                all_rows.extend(rows_s)
                total_outliers += out_s
                del arr_s
                gc.collect()

    return all_rows, total_outliers


# ==========================================
# 5. 终端表格打印与 CSV 导出
# ==========================================
def print_table(title: str, rows: List[Dict[str, Any]], cols: List[Tuple[str, str, int]], limit: int = 30):
    print(f"\n=== {title} (showing {min(len(rows), limit)} / {len(rows)}) ===")
    if not rows:
        print("  (No matching records)")
        return
    header = " ".join(f"{label:>{w}}" for _, label, w in cols)
    print(header)
    print("-" * len(header))
    for r in rows[:limit]:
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
        description="Low-memory DuckDB + NumPy Scanner: derive vs coinbase_usdc & Box Spread"
    )
    p.add_argument("--rollup-dir", type=Path, default=Path("/root/data/rollup_1m"))
    p.add_argument("--dt-glob", default="*", help="日期分区通配符，例如 2026-12-11 或 *")
    p.add_argument("--since", default=None, help="可选起始 UTC 时间，例如 '2026-12-11 04:00:00+00'")
    p.add_argument("--underlyings", nargs="+", default=DEFAULT_UNDERLYINGS)
    p.add_argument("--expiries", nargs="+", default=DEFAULT_EXPIRIES, help="到期日列表 YYYY-MM-DD")
    p.add_argument("--delta-min", type=float, default=0.12, help="跨所扫描最小 |Delta|")
    p.add_argument("--delta-max", type=float, default=0.55, help="跨所扫描最大 |Delta|")
    p.add_argument("--min-samples", type=int, default=30, help="跨所单合约最少有效分钟样本数")
    p.add_argument("--taker-fee-bps", type=float, default=3.0, help="Taker 标的指数费率 (bps, 默认 3.0 = 0.03%%)")
    p.add_argument("--maker-fee-bps", type=float, default=1.0, help="Derive Maker 费率 (bps, 默认 1.0 = 0.01%%)")
    p.add_argument("--fee-cap", type=float, default=0.125, help="单腿权利金手续费封顶比例 (默认 12.5%%)")
    p.add_argument("--min-box-apy", type=float, default=10.0, help="Box Spread 最小展示年化 (%%)")
    p.add_argument("--max-box-apy", type=float, default=500.0, help="Box Spread 最大合法年化 (%%, 过滤异常脏数据)")
    p.add_argument("--max-leg-spread-pct", type=float, default=0.45, help="Box 单腿最大盘口价差比 (ask-bid)/ask")
    p.add_argument("--budget-usd", type=float, default=4000.0, help="小资金规模测算基准 (USD)")
    p.add_argument("--mem-limit", default="1GB")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--temp-dir", default="/tmp/duckdb_spill")
    p.add_argument("--out-dir", type=Path, default=None, help="可选: 导出完整结果 CSV 目录")
    args = p.parse_args()

    t0 = time.monotonic()
    rollup_dir = args.rollup_dir.expanduser().resolve()
    files = list_rollup_files(rollup_dir, args.dt_glob)
    if not files:
        raise SystemExit(f"未找到 rollup_1m Parquet 文件: {rollup_dir} (dt={args.dt_glob})")

    print(
        f"[INIT] files={len(files)} | underlyings={args.underlyings} | expiries={args.expiries} | "
        f"since={args.since or 'ALL'} | taker={args.taker_fee_bps}bps | maker={args.maker_fee_bps}bps | "
        f"budget=${args.budget_usd:,.0f}",
        flush=True,
    )
    con = init_duckdb(args.mem_limit, args.threads, args.temp_dir)

    # 1. 跨所真实可执行价差扫描
    cross_rows = scan_cross_venue(con, files, [u.upper() for u in args.underlyings], args.expiries, args)
    cross_rows.sort(key=lambda r: (r["pos_tt_pct"], r["tt_bps_p95"], r["mt_net_p50"]), reverse=True)

    cross_cols = [
        ("underlying", "UND", 4), ("expiry", "EXPIRY", 10), ("type", "T", 1),
        ("strike", "STRIKE", 8), ("samples", "MINS", 5), ("avg_delta", "DELTA", 6),
        ("d_spd_v", "D_SPD", 6), ("c_spd_v", "C_SPD", 6), ("dir", "DIR", 6),
        ("tt_vol_p50", "TT_V50", 6), ("tt_net_p50", "TT_P50$", 9), ("tt_net_p95", "TT_P95$", 9),
        ("tt_bps_p95", "TT95bp", 7), ("pos_tt_pct", "POS%", 5), ("mt_net_p50", "MT_P50$", 9),
        ("exec_sz_p50", "SZ50", 7), ("bbo_pnl_p95", "BBO95$", 7),
    ]
    print_table(
        "1. Cross-Venue Executable Spread: derive vs coinbase_usdc (Sorted by POS% & Taker P95 bps)",
        cross_rows,
        cross_cols,
        limit=30,
    )

    mt_sorted = sorted(cross_rows, key=lambda r: r["mt_net_p50"], reverse=True)
    print_table(
        "1B. Top Derive-Maker + Coinbase-Taker Theoretical Candidates (Sorted by MT_P50$)",
        mt_sorted,
        cross_cols,
        limit=15,
    )

    # 2. 单所 Box Spread 无风险年化扫描
    box_rows, box_outliers = scan_box_spreads(con, files, [u.upper() for u in args.underlyings], args.expiries, args)
    box_rows.sort(key=lambda r: (r["hit_mins"] >= 5, r["apy_p50"], r["budget_pnl"]), reverse=True)

    box_cols = [
        ("exchange", "EXCH", 13), ("mode", "MODE", 9), ("underlying", "UND", 4),
        ("expiry", "EXPIRY", 10), ("dte", "DTE", 5), ("k1", "K1", 8), ("k2", "K2", 8),
        ("width", "WIDTH", 8), ("hit_mins", "HITS", 5), ("cost_net_p50", "NET_C$", 9),
        ("pnl_1u_p50", "PNL1U$", 8), ("apy_p50", "APY50%", 7), ("apy_p95", "APY95%", 7),
        ("exec_sz_p50", "SZ50", 7), ("budget_qty", "QTY4K", 7), ("budget_pnl", "PNL4K$", 7),
    ]
    print_table(
        f"2. Single-Venue Box Spread Risk-Free Yield (4-Leg Taker Fee Deducted; filtered {box_outliers} >{args.max_box_apy}% outliers)",
        box_rows,
        box_cols,
        limit=30,
    )

    if args.out_dir is not None:
        save_csv(args.out_dir / "cross_venue_derive_vs_cb.csv", cross_rows)
        save_csv(args.out_dir / "box_spread_scan.csv", box_rows)

    print(f"\n[DONE] Completed in {time.monotonic() - t0:.2f}s (duckdb mem_limit={args.mem_limit}, threads={args.threads})")


if __name__ == "__main__":
    main()