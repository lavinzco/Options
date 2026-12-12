#!/usr/bin/env python3
"""
低内存 DuckDB + NumPy 向量化脚本：
基于 /root/data/rollup_1m 检查 08:00 UTC 与 13:00-16:00 UTC 窗口内
Derive vs Deribit 瞬时 IV 错价的均值回归胜率、半衰期、归因拆解与单所对冲净收益。

核心防偏差设计：
1. 统一远期价 F（Deribit underlying_price）重算双所可执行 Bid/Ask/Mid IV 与标准 Vega
2. 严格因果滚动中位数基线（仅用过去 --lookback-mins 分钟，零未来函数），剥离结构性 Skew 基差
3. 同一合约触发后强制冷却（--cooldown-mins），避免把同一次偏离重复统计为多笔独立胜率
4. 归因拆解：区分“Derive 自身 IV 回归（单所可赚）” vs “Deribit 主动向 Derive 靠拢（单所赚不到）”
5. 双口径单所收益核验：Mid Vega Markout、Maker 进 + Taker 出扣费净利、Taker 进 + Taker 出扣费净利
"""
from __future__ import annotations

import argparse
import csv
import gc
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np

DEFAULT_EXPIRIES = ["2026-12-18", "2026-12-25", "2027-01-29", "2027-02-26"]
DEFAULT_UNDERLYINGS = ["BTC", "ETH"]
HORIZONS = (5, 15, 30, 60)  # 未来检验窗口（分钟）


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
# 2. 时段标签与因果滚动基线
# ==========================================
def classify_utc_session(utc_hour: int) -> str:
    if utc_hour == 8:
        return "08UTC_EXPIRY"
    if 13 <= utc_hour < 16:
        return "13_16UTC_US"
    return "OTHER_UTC"


def causal_rolling_median(ts_min: np.ndarray, vals: np.ndarray, lookback_mins: int, min_obs: int) -> np.ndarray:
    """
    严格因果（不包含当前分钟 t，仅使用 [t - lookback_mins, t - 1]）滚动中位数基线。
    """
    n = len(vals)
    out = np.full(n, np.nan, dtype=np.float64)
    left = 0
    for i in range(n):
        cutoff = ts_min[i] - lookback_mins
        while left < i and ts_min[left] < cutoff:
            left += 1
        cnt = i - left
        if cnt >= min_obs:
            out[i] = float(np.median(vals[left:i]))
    return out


# ==========================================
# 3. 单合约事件检测与回归评估
# ==========================================
def evaluate_contract_events(
    ts_min: np.ndarray,
    utc_hour: np.ndarray,
    d_bid: np.ndarray,
    d_ask: np.ndarray,
    d_bid_iv: np.ndarray,
    d_ask_iv: np.ndarray,
    b_mid_iv: np.ndarray,
    vega_1vol: np.ndarray,
    delta: np.ndarray,
    idx_px: np.ndarray,
    d_spd_vol: np.ndarray,
    underlying: str,
    expiry_day: str,
    opt_type: str,
    strike: float,
    lookback_mins: int,
    min_baseline_obs: int,
    threshold_vol: float,
    cooldown_mins: int,
    maker_rate: float,
    taker_rate: float,
    fee_cap: float,
) -> List[Dict[str, Any]]:
    n = len(ts_min)
    if n < min_baseline_obs + 5:
        return []

    d_mid_iv = 0.5 * (d_bid_iv + d_ask_iv)
    spread_vol = (d_mid_iv - b_mid_iv) * 100.0
    baseline = causal_rolling_median(ts_min, spread_vol, lookback_mins, min_baseline_obs)
    disloc = spread_vol - baseline

    min_to_idx: Dict[int, int] = {int(m): i for i, m in enumerate(ts_min)}

    def lookup_future(t_target: int) -> Optional[int]:
        if t_target in min_to_idx:
            return min_to_idx[t_target]
        if (t_target + 1) in min_to_idx:
            return min_to_idx[t_target + 1]
        if (t_target - 1) in min_to_idx:
            return min_to_idx[t_target - 1]
        return None

    events: List[Dict[str, Any]] = []
    last_trigger_min = -10**12

    for i in range(n):
        dv = disloc[i]
        if not math.isfinite(dv) or abs(dv) < threshold_vol:
            continue
        t0 = int(ts_min[i])
        if (t0 - last_trigger_min) < cooldown_mins:
            continue

        fut_idx = {h: lookup_future(t0 + h) for h in HORIZONS}
        if fut_idx[15] is None and fut_idx[30] is None:
            continue

        last_trigger_min = t0
        direction = 1.0 if dv < 0.0 else -1.0  # +1: BUY_VOL (Derive 便宜), -1: SELL_VOL (Derive 贵)
        side_str = "BUY_VOL" if direction > 0 else "SELL_VOL"
        hr = int(utc_hour[i])
        sess = classify_utc_session(hr)
        v1 = float(vega_1vol[i])
        ix0 = float(idx_px[i])

        # 计算 60 分钟内的半衰期
        half_target = 0.5 * abs(dv)
        half_life_min = math.nan
        j = i + 1
        while j < n and int(ts_min[j]) <= t0 + 60:
            if direction * (spread_vol[j] - baseline[i]) >= -half_target:
                half_life_min = float(ts_min[j] - t0)
                break
            j += 1

        ev: Dict[str, Any] = {
            "ts_min": t0,
            "utc_hour": hr,
            "session": sess,
            "underlying": underlying,
            "expiry": expiry_day,
            "type": opt_type,
            "strike": strike,
            "side": side_str,
            "delta": round(float(delta[i]), 3),
            "vega_1v": round(v1, 2),
            "d_spd_v": round(float(d_spd_vol[i]), 2),
            "entry_disloc_v": round(float(dv), 3),
            "abs_disloc_v": round(abs(float(dv)), 3),
            "half_life_m": round(half_life_min, 1) if math.isfinite(half_life_min) else math.nan,
        }

        for h in HORIZONS:
            fi = fut_idx[h]
            if fi is None:
                ev[f"rev_tot_{h}m"] = math.nan
                ev[f"rev_drv_{h}m"] = math.nan
                ev[f"rev_dbb_{h}m"] = math.nan
                ev[f"mid_pnl_{h}m"] = math.nan
                ev[f"mt_net_{h}m"] = math.nan
                ev[f"tt_net_{h}m"] = math.nan
                continue

            rev_tot = direction * (spread_vol[fi] - spread_vol[i])
            rev_drv = direction * (d_mid_iv[fi] - d_mid_iv[i]) * 100.0
            rev_dbb = -direction * (b_mid_iv[fi] - b_mid_iv[i]) * 100.0
            mid_pnl = rev_drv * v1

            # Maker 进 + Taker 出 (保守现实口径) vs 双边 Taker
            if direction > 0:
                mt_iv_chg = (d_bid_iv[fi] - d_bid_iv[i]) * 100.0
                mt_fee = opt_fee_scalar(ix0, float(d_bid[i]), maker_rate, fee_cap) + opt_fee_scalar(
                    float(idx_px[fi]), float(d_bid[fi]), taker_rate, fee_cap
                )
                tt_iv_chg = (d_bid_iv[fi] - d_ask_iv[i]) * 100.0
                tt_fee = opt_fee_scalar(ix0, float(d_ask[i]), taker_rate, fee_cap) + opt_fee_scalar(
                    float(idx_px[fi]), float(d_bid[fi]), taker_rate, fee_cap
                )
            else:
                mt_iv_chg = (d_ask_iv[i] - d_ask_iv[fi]) * 100.0
                mt_fee = opt_fee_scalar(ix0, float(d_ask[i]), maker_rate, fee_cap) + opt_fee_scalar(
                    float(idx_px[fi]), float(d_ask[fi]), taker_rate, fee_cap
                )
                tt_iv_chg = (d_bid_iv[i] - d_ask_iv[fi]) * 100.0
                tt_fee = opt_fee_scalar(ix0, float(d_bid[i]), taker_rate, fee_cap) + opt_fee_scalar(
                    float(idx_px[fi]), float(d_ask[fi]), taker_rate, fee_cap
                )

            ev[f"rev_tot_{h}m"] = round(float(rev_tot), 3)
            ev[f"rev_drv_{h}m"] = round(float(rev_drv), 3)
            ev[f"rev_dbb_{h}m"] = round(float(rev_dbb), 3)
            ev[f"mid_pnl_{h}m"] = round(float(mid_pnl), 2)
            ev[f"mt_net_{h}m"] = round(float(mt_iv_chg * v1 - mt_fee), 2)
            ev[f"tt_net_{h}m"] = round(float(tt_iv_chg * v1 - tt_fee), 2)

        events.append(ev)

    return events


def process_slice_arrays(
    arrs: Dict[str, np.ndarray],
    underlying: str,
    expiry_day: str,
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    if len(arrs["strike"]) == 0:
        return []

    ts_min = arrs["ts_min"].astype(np.int64, copy=False)
    utc_hour = arrs["utc_hour"].astype(np.int32, copy=False)
    strike = arrs["strike"].astype(np.float64, copy=False)
    is_call = np.asarray(arrs["option_type"]) == "C"

    F = arrs["F"].astype(np.float64, copy=False)
    idx = arrs["idx"].astype(np.float64, copy=False)
    T = arrs["T"].astype(np.float64, copy=False)

    d_bid = arrs["d_bid_usd"].astype(np.float64, copy=False)
    d_ask = arrs["d_ask_usd"].astype(np.float64, copy=False)
    b_bid = arrs["b_bid_usd"].astype(np.float64, copy=False)
    b_ask = arrs["b_ask_usd"].astype(np.float64, copy=False)

    d_bid_iv = implied_vol_vec(d_bid, F, strike, T, is_call)
    d_ask_iv = implied_vol_vec(d_ask, F, strike, T, is_call)
    b_bid_iv = implied_vol_vec(b_bid, F, strike, T, is_call)
    b_ask_iv = implied_vol_vec(b_ask, F, strike, T, is_call)

    valid = np.isfinite(d_bid_iv) & np.isfinite(d_ask_iv) & np.isfinite(b_bid_iv) & np.isfinite(b_ask_iv)
    if not np.any(valid):
        return []

    ts_min, utc_hour = ts_min[valid], utc_hour[valid]
    strike, is_call = strike[valid], is_call[valid]
    F, idx, T = F[valid], idx[valid], T[valid]
    d_bid, d_ask = d_bid[valid], d_ask[valid]
    d_bid_iv, d_ask_iv = d_bid_iv[valid], d_ask_iv[valid]
    b_mid_iv = 0.5 * (b_bid_iv[valid] + b_ask_iv[valid])

    vega_1vol, delta = black76_vega_delta_vec(F, strike, T, b_mid_iv, is_call)
    d_spd_vol = (d_ask_iv - d_bid_iv) * 100.0

    in_band = (
        (np.abs(delta) >= args.delta_min)
        & (np.abs(delta) <= args.delta_max)
        & (d_spd_vol > 0.0)
        & (d_spd_vol <= args.max_derive_spread_vol)
    )
    if not np.any(in_band):
        return []

    ts_min, utc_hour = ts_min[in_band], utc_hour[in_band]
    strike, is_call = strike[in_band], is_call[in_band]
    idx, d_bid, d_ask = idx[in_band], d_bid[in_band], d_ask[in_band]
    d_bid_iv, d_ask_iv, b_mid_iv = d_bid_iv[in_band], d_ask_iv[in_band], b_mid_iv[in_band]
    vega_1vol, delta, d_spd_vol = vega_1vol[in_band], delta[in_band], d_spd_vol[in_band]

    order = np.lexsort((ts_min, strike, is_call.astype(np.int8)))
    k_c = is_call[order]
    k_s = strike[order]
    boundaries = np.flatnonzero((k_c[1:] != k_c[:-1]) | (k_s[1:] != k_s[:-1])) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(order)]))

    maker_rate = args.maker_fee_bps / 10_000.0
    taker_rate = args.taker_fee_bps / 10_000.0
    all_events: List[Dict[str, Any]] = []

    for st, ed in zip(starts, ends):
        sl = order[st:ed]
        evs = evaluate_contract_events(
            ts_min=ts_min[sl],
            utc_hour=utc_hour[sl],
            d_bid=d_bid[sl],
            d_ask=d_ask[sl],
            d_bid_iv=d_bid_iv[sl],
            d_ask_iv=d_ask_iv[sl],
            b_mid_iv=b_mid_iv[sl],
            vega_1vol=vega_1vol[sl],
            delta=delta[sl],
            idx_px=idx[sl],
            d_spd_vol=d_spd_vol[sl],
            underlying=underlying,
            expiry_day=expiry_day,
            opt_type="C" if bool(k_c[st]) else "P",
            strike=float(k_s[st]),
            lookback_mins=args.lookback_mins,
            min_baseline_obs=args.min_baseline_obs,
            threshold_vol=args.threshold_vol,
            cooldown_mins=args.cooldown_mins,
            maker_rate=maker_rate,
            taker_rate=taker_rate,
            fee_cap=args.fee_cap,
        )
        all_events.extend(evs)

    return all_events


# ==========================================
# 4. 聚合报表与 DuckDB 数据加载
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


def summarize_group(label: str, evs: List[Dict[str, Any]], h: int = 30) -> Dict[str, Any]:
    n = len(evs)
    if n == 0:
        return {"group": label, "n": 0}

    def fin(key: str) -> np.ndarray:
        a = np.array([e[key] for e in evs], dtype=np.float64)
        return a[np.isfinite(a)]

    rev_tot = fin(f"rev_tot_{h}m")
    rev_drv = fin(f"rev_drv_{h}m")
    rev_dbb = fin(f"rev_dbb_{h}m")
    mt_net = fin(f"mt_net_{h}m")
    tt_net = fin(f"tt_net_{h}m")
    hl = fin("half_life_m")
    dis = fin("abs_disloc_v")
    spd = fin("d_spd_v")

    return {
        "group": label,
        "n": n,
        "dis_p50": round(float(np.median(dis)), 2) if len(dis) else math.nan,
        "spd_p50": round(float(np.median(spd)), 2) if len(spd) else math.nan,
        "hl_pct": round((len(hl) / n * 100.0) if n else 0.0, 1),
        "hl_p50m": round(float(np.median(hl)), 1) if len(hl) else math.nan,
        "tot_win": round(float(np.mean(rev_tot > 0.0) * 100.0), 1) if len(rev_tot) else math.nan,
        "tot_p50v": round(float(np.median(rev_tot)), 2) if len(rev_tot) else math.nan,
        "drv_win": round(float(np.mean(rev_drv > 0.0) * 100.0), 1) if len(rev_drv) else math.nan,
        "drv_p50v": round(float(np.median(rev_drv)), 2) if len(rev_drv) else math.nan,
        "dbb_p50v": round(float(np.median(rev_dbb)), 2) if len(rev_dbb) else math.nan,
        "mt_win": round(float(np.mean(mt_net > 0.0) * 100.0), 1) if len(mt_net) else math.nan,
        "mt_p50$": round(float(np.median(mt_net)), 2) if len(mt_net) else math.nan,
        "mt_avg$": round(float(np.mean(mt_net)), 2) if len(mt_net) else math.nan,
        "tt_p50$": round(float(np.median(tt_net)), 2) if len(tt_net) else math.nan,
    }


def print_table(title: str, rows: List[Dict[str, Any]], cols: List[Tuple[str, str, int]]):
    print(f"\n=== {title} ===")
    if not rows:
        print("  (No events triggered)")
        return
    header = " ".join(f"{lbl:>{w}}" for _, lbl, w in cols)
    print(header)
    print("-" * len(header))
    for r in rows:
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


def main():
    p = argparse.ArgumentParser(
        description="Check Derive vs Deribit instantaneous IV dislocation mean-reversion across UTC sessions"
    )
    p.add_argument("--rollup-dir", type=Path, default=Path("/root/data/rollup_1m"))
    p.add_argument("--dt-glob", default="*", help="日期分区通配符，例如 2026-12-10 或 *")
    p.add_argument("--underlyings", nargs="+", default=DEFAULT_UNDERLYINGS)
    p.add_argument("--expiries", nargs="+", default=DEFAULT_EXPIRIES, help="到期日列表 YYYY-MM-DD")
    p.add_argument("--threshold-vol", type=float, default=1.5, help="触发瞬时错价的最小偏离阈值 (vol 点，默认 1.5)")
    p.add_argument("--lookback-mins", type=int, default=60, help="因果滚动基线回看窗口 (分钟，默认 60)")
    p.add_argument("--min-baseline-obs", type=int, default=20, help="基线最少有效历史分钟数 (默认 20)")
    p.add_argument("--cooldown-mins", type=int, default=30, help="同一合约去重冷却期 (分钟，默认 30)")
    p.add_argument("--delta-min", type=float, default=0.15, help="最小 |Delta| (默认 0.15)")
    p.add_argument("--delta-max", type=float, default=0.55, help="最大 |Delta| (默认 0.55)")
    p.add_argument("--max-derive-spread-vol", type=float, default=8.0, help="过滤 Derive 异常宽盘口上限 (vol 点，默认 8.0)")
    p.add_argument("--maker-fee-bps", type=float, default=1.0, help="Derive Maker 费率 (bps，默认 1.0 = 0.01%%)")
    p.add_argument("--taker-fee-bps", type=float, default=3.0, help="Derive Taker 费率 (bps，默认 3.0 = 0.03%%)")
    p.add_argument("--fee-cap", type=float, default=0.125, help="单腿权利金手续费封顶比例 (默认 12.5%%)")
    p.add_argument("--mem-limit", default="1GB")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--temp-dir", default="/tmp/duckdb_spill")
    p.add_argument("--out-csv", type=Path, default=None, help="可选: 导出全部触发事件明细 CSV")
    args = p.parse_args()

    t0 = time.monotonic()
    files = list_rollup_files(args.rollup_dir.expanduser().resolve(), args.dt_glob)
    if not files:
        raise SystemExit(f"未找到 rollup_1m 文件: {args.rollup_dir}")

    print(
        f"[INIT] files={len(files)} | underlyings={args.underlyings} | expiries={args.expiries} | "
        f"thresh={args.threshold_vol}v | lookback={args.lookback_mins}m | cooldown={args.cooldown_mins}m",
        flush=True,
    )
    con = init_duckdb(args.mem_limit, args.threads, args.temp_dir)
    all_events: List[Dict[str, Any]] = []

    for und in [u.upper() for u in args.underlyings]:
        for exp in args.expiries:
            exp_ts = f"{exp} 08:00:00+00"
            query = f"""
            WITH base AS (
                SELECT
                    ts_1m,
                    exchange,
                    strike,
                    option_type,
                    best_bid,
                    best_ask,
                    underlying_price,
                    index_price
                FROM read_parquet({files})
                WHERE underlying = '{und}'
                  AND expiry_ts = TIMESTAMPTZ '{exp_ts}'
                  AND exchange IN ('derive', 'deribit')
                  AND best_bid > 0 AND best_ask > best_bid
                  AND l2_bid1_sz > 0 AND l2_ask1_sz > 0
            )
            SELECT
                CAST(FLOOR(EXTRACT(EPOCH FROM d.ts_1m) / 60.0) AS BIGINT) AS ts_min,
                CAST(EXTRACT(HOUR FROM d.ts_1m) AS INTEGER) AS utc_hour,
                d.strike,
                d.option_type,
                b.underlying_price AS F,
                COALESCE(b.index_price, b.underlying_price) AS idx,
                EXTRACT(EPOCH FROM (TIMESTAMPTZ '{exp_ts}' - d.ts_1m)) / (365.0 * 86400.0) AS T,
                d.best_bid AS d_bid_usd,
                d.best_ask AS d_ask_usd,
                b.best_bid * b.underlying_price AS b_bid_usd,
                b.best_ask * b.underlying_price AS b_ask_usd
            FROM base d
            JOIN base b
              ON d.ts_1m = b.ts_1m
             AND d.strike = b.strike
             AND d.option_type = b.option_type
            WHERE d.exchange = 'derive'
              AND b.exchange = 'deribit'
              AND b.underlying_price > 0
              AND EXTRACT(EPOCH FROM (TIMESTAMPTZ '{exp_ts}' - d.ts_1m)) > 3600;
            """
            arrs = con.execute(query).fetchnumpy()
            slice_evs = process_slice_arrays(arrs, und, exp, args)
            all_events.extend(slice_evs)
            del arrs
            gc.collect()

    cols = [
        ("group", "GROUP", 18), ("n", "N", 5), ("dis_p50", "|DIS|50", 7),
        ("spd_p50", "DSPD50", 6), ("hl_pct", "HL60%", 6), ("hl_p50m", "HL50m", 6),
        ("tot_win", "TOT_W%", 6), ("tot_p50v", "TOT_V", 6),
        ("drv_win", "DRV_W%", 6), ("drv_p50v", "DRV_V", 6), ("dbb_p50v", "DBB_V", 6),
        ("mt_win", "MT_W%", 6), ("mt_p50$", "MT50$", 7), ("mt_avg$", "MTAVG$", 7), ("tt_p50$", "TT50$", 7),
    ]

    # 1. 核心三时段对比 (+30m 回归基准)
    by_sess: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in all_events:
        by_sess[e["session"]].append(e)
    sess_rows = [summarize_group("ALL_SESSIONS", all_events, h=30)]
    for s in ("08UTC_EXPIRY", "13_16UTC_US", "OTHER_UTC"):
        sess_rows.append(summarize_group(s, by_sess[s], h=30))
    print_table(f"1. Session Comparison @ +30m Horizon (|disloc| >= {args.threshold_vol} vol)", sess_rows, cols)

    # 2. 多周期回归曲线 (+5m / +15m / +30m / +60m)
    horizon_rows = []
    for s in ("08UTC_EXPIRY", "13_16UTC_US", "OTHER_UTC"):
        for h in HORIZONS:
            horizon_rows.append(summarize_group(f"{s} +{h}m", by_sess[s], h=h))
    print_table("2. Multi-Horizon Decay Curve (+5m / +15m / +30m / +60m)", horizon_rows, cols)

    # 3. 方向对称性 (BUY_VOL vs SELL_VOL) x 时段 (@ +30m)
    side_rows = []
    for s in ("08UTC_EXPIRY", "13_16UTC_US", "OTHER_UTC"):
        for sd in ("BUY_VOL", "SELL_VOL"):
            sub = [e for e in by_sess[s] if e["side"] == sd]
            if sub:
                side_rows.append(summarize_group(f"{s[:5]}_{sd}", sub, h=30))
    print_table("3. Direction Symmetry (BUY_VOL=Derive Cheap vs SELL_VOL=Derive Rich) @ +30m", side_rows, cols)

    # 4. 标的 x 到期日拆解 (@ +30m)
    by_ue: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in all_events:
        by_ue[f"{e['underlying']}_{e['expiry'][5:]}"].append(e)
    ue_rows = [summarize_group(k, by_ue[k], h=30) for k in sorted(by_ue.keys())]
    print_table("4. Breakdown by Underlying x Expiry @ +30m", ue_rows, cols)

    # 5. 逐 UTC 小时分布
    by_hr: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for e in all_events:
        by_hr[e["utc_hour"]].append(e)
    hr_rows = [summarize_group(f"UTC_{hr:02d}h", by_hr[hr], h=30) for hr in sorted(by_hr.keys())]
    print_table("5. Hourly UTC Breakdown @ +30m", hr_rows, cols)

    if args.out_csv is not None:
        save_csv(args.out_csv, all_events)

    print(f"\n[DONE] Total events={len(all_events)} in {time.monotonic() - t0:.2f}s (mem_limit={args.mem_limit})")


if __name__ == "__main__":
    main()