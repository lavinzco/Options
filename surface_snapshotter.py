#!/usr/bin/env python3
"""
轻量化三池期权波动率曲面 & 永续快照器 (Surface Snapshotter)
替代重型 L2 录制器，采用低频 REST 轮询 (默认 5 分钟一次，零常驻 WebSocket):
- 覆盖三池四币种:
  1) deribit       : BTC / ETH 币本位期权 + 永续 (www.deribit.com/api/v2)
  2) coinbase_usdc : BTC / ETH / SOL / HYPE USDC 线性期权 + 永续 (drb.coinbase.com/api/v2)
  3) derive        : BTC / ETH / SOL / HYPE USDC 线性期权 + 永续 (api.derive.xyz/v3/public，含完整 stats.oi 与永续费率)
- 输出三张轻量 ZSTD-5 Parquet 表 (按小时原子落盘，日总占用约 15-20 MB):
  1) /root/data/surface_5m/chain/    : 全链期权报价、IV、Delta、OI、成交量 (过滤 DTE <= 120d)
  2) /root/data/surface_5m/perp/     : 对应永续价格、实时年化资金费率、OI
  3) /root/data/surface_5m/features/ : 预计算标准化曲面因子 (7d/14d/30d/60d ATM IV、期限斜率、25d Skew、25d Butterfly、ATM 基差与点差)
"""
from __future__ import annotations

import argparse
import asyncio
import math
import os
import signal
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
import numpy as np
import orjson
import pyarrow as pa
import pyarrow.parquet as pq


def _parse_csv_env(name: str, default: str) -> List[str]:
    raw = os.getenv(name, default)
    return [x.strip().upper() for x in raw.split(",") if x.strip()]


# ==========================================
# 1. 全局配置与 PyArrow Float32 紧凑 Schema
# ==========================================
OUT_DIR: Path = Path(os.getenv("SURFACE_DATA_DIR", "/root/data/surface_5m")).expanduser().resolve()
SNAPSHOT_INTERVAL_SEC: int = int(os.getenv("SNAPSHOT_INTERVAL_SEC", "300"))
MAX_DTE_DAYS: int = int(os.getenv("MAX_EXPIRY_DTE_DAYS", "120"))
META_REFRESH_SEC: int = int(os.getenv("META_REFRESH_SEC", "3600"))
COIN_CURRENCIES: List[str] = _parse_csv_env("COIN_MARGINED_CURRENCIES", "BTC,ETH")
USDC_CURRENCIES: List[str] = _parse_csv_env("USDC_CURRENCIES", "BTC,ETH,SOL,HYPE")
DERIVE_CONCURRENCY: int = int(os.getenv("DERIVE_CONCURRENCY", "6"))

SCHEMAS = {
    "chain": pa.schema([
        ("ts", pa.timestamp("s", tz="UTC")),
        ("exchange", pa.string()),
        ("underlying", pa.string()),
        ("expiry_ts", pa.timestamp("s", tz="UTC")),
        ("dte_days", pa.float32()),
        ("strike", pa.float64()),
        ("option_type", pa.string()),
        ("instrument_name", pa.string()),
        ("quote_ccy", pa.string()),
        ("index_price", pa.float64()),
        ("underlying_price", pa.float64()),
        ("mark_price", pa.float64()),
        ("best_bid", pa.float64()),
        ("best_ask", pa.float64()),
        ("bid_size", pa.float32()),
        ("ask_size", pa.float32()),
        ("mark_iv", pa.float32()),
        ("delta", pa.float32()),
        ("open_interest", pa.float32()),
        ("volume_24h", pa.float32()),
    ]),
    "perp": pa.schema([
        ("ts", pa.timestamp("s", tz="UTC")),
        ("exchange", pa.string()),
        ("underlying", pa.string()),
        ("instrument_name", pa.string()),
        ("quote_ccy", pa.string()),
        ("index_price", pa.float64()),
        ("mark_price", pa.float64()),
        ("best_bid", pa.float64()),
        ("best_ask", pa.float64()),
        ("funding_rate_1h", pa.float32()),
        ("funding_apr", pa.float32()),
        ("open_interest", pa.float32()),
        ("volume_24h", pa.float32()),
    ]),
    "features": pa.schema([
        ("ts", pa.timestamp("s", tz="UTC")),
        ("exchange", pa.string()),
        ("underlying", pa.string()),
        ("spot_price", pa.float64()),
        ("perp_mark", pa.float64()),
        ("perp_funding_apr", pa.float32()),
        ("perp_oi", pa.float32()),
        ("active_options", pa.int32()),
        ("valid_quote_pct", pa.float32()),
        ("iv_atm_7d", pa.float32()),
        ("iv_atm_14d", pa.float32()),
        ("iv_atm_30d", pa.float32()),
        ("iv_atm_60d", pa.float32()),
        ("term_slope_7_30", pa.float32()),
        ("skew_25d_14d", pa.float32()),
        ("skew_25d_30d", pa.float32()),
        ("bfly_25d_14d", pa.float32()),
        ("syn_fwd_basis_apr_14d", pa.float32()),
        ("atm_spread_pct_14d", pa.float32()),
        ("total_opt_oi", pa.float32()),
    ]),
}


def safe_float(val: Any) -> float:
    if val is None or val == "":
        return math.nan
    try:
        f = float(val)
        return math.nan if (math.isnan(f) or math.isinf(f)) else f
    except (ValueError, TypeError):
        return math.nan


# ==========================================
# 2. 纯 NumPy 向量化 Black-76 Delta 与曲面插值引擎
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


def compute_b76_delta_vec(
    F: np.ndarray, K: np.ndarray, T: np.ndarray, iv: np.ndarray, is_call: np.ndarray
) -> np.ndarray:
    valid = (
        np.isfinite(F) & np.isfinite(K) & np.isfinite(T) & np.isfinite(iv)
        & (F > 0) & (K > 0) & (T > 0) & (iv > 0.005)
    )
    out = np.full(F.shape, np.nan, dtype=np.float64)
    if not np.any(valid):
        return out
    Fv, Kv, Tv, ivv, cv = F[valid], K[valid], T[valid], iv[valid], is_call[valid]
    vol_sqT = ivv * np.sqrt(Tv)
    d1 = (np.log(Fv / Kv) + 0.5 * ivv * ivv * Tv) / np.maximum(vol_sqT, 1e-12)
    out[valid] = np.where(cv, np_norm_cdf(d1), np_norm_cdf(d1) - 1.0)
    return out


def _interp_iv_at_delta(deltas: np.ndarray, ivs: np.ndarray, target_delta: float) -> float:
    """在单到期日链条上按 Delta 线性插值 IV (ATM=±0.50, 25d=±0.25)"""
    m = np.isfinite(deltas) & np.isfinite(ivs) & (ivs > 0.01) & (ivs < 8.0)
    if int(np.sum(m)) < 2:
        return math.nan
    d = deltas[m]
    v = ivs[m]
    order = np.argsort(d)
    d, v = d[order], v[order]
    if target_delta < d[0] - 0.08 or target_delta > d[-1] + 0.08:
        return math.nan
    clamped = min(max(target_delta, float(d[0])), float(d[-1]))
    return float(np.interp(clamped, d, v))


def _interp_const_maturity_iv(dtes: List[float], ivs: List[float], target_dte: float) -> float:
    """按总方差 (sigma^2 * T) 线性插值标准化恒定期限 IV"""
    pts = sorted((t, s) for t, s in zip(dtes, ivs) if t > 0.25 and math.isfinite(s) and s > 0.01)
    if not pts:
        return math.nan
    ts = [p[0] for p in pts]
    tvs = [(p[1] ** 2) * (p[0] / 365.0) for p in pts]
    if target_dte <= ts[0]:
        return pts[0][1] if (ts[0] - target_dte) <= 5.0 else math.nan
    if target_dte >= ts[-1]:
        return pts[-1][1] if (target_dte - ts[-1]) <= 15.0 else math.nan
    for i in range(len(ts) - 1):
        if ts[i] <= target_dte <= ts[i + 1]:
            w = (target_dte - ts[i]) / max(ts[i + 1] - ts[i], 1e-9)
            tv_interp = tvs[i] + w * (tvs[i + 1] - tvs[i])
            return math.sqrt(max(tv_interp / (target_dte / 365.0), 1e-8))
    return math.nan


def _interp_linear_by_dte(dtes: List[float], vals: List[float], target_dte: float) -> float:
    pts = sorted((t, v) for t, v in zip(dtes, vals) if t > 0.25 and math.isfinite(v))
    if not pts:
        return math.nan
    ts = [p[0] for p in pts]
    vs = [p[1] for p in pts]
    if target_dte <= ts[0]:
        return vs[0] if (ts[0] - target_dte) <= 5.0 else math.nan
    if target_dte >= ts[-1]:
        return vs[-1] if (target_dte - ts[-1]) <= 15.0 else math.nan
    return float(np.interp(target_dte, ts, vs))


def compute_surface_features(
    ts: datetime,
    chain_rows: List[dict],
    perp_rows: List[dict],
) -> List[dict]:
    """补齐 Black-76 Delta 并按 (exchange, underlying) 聚合生成标准化曲面因子"""
    if not chain_rows:
        return []

    F_arr = np.array(
        [r["underlying_price"] if math.isfinite(r["underlying_price"]) else r["index_price"] for r in chain_rows],
        dtype=np.float64,
    )
    K_arr = np.array([r["strike"] for r in chain_rows], dtype=np.float64)
    T_arr = np.array([r["dte_days"] / 365.0 for r in chain_rows], dtype=np.float64)
    iv_arr = np.array([r["mark_iv"] for r in chain_rows], dtype=np.float64)
    isc_arr = np.array([r["option_type"] == "C" for r in chain_rows], dtype=bool)
    calc_delta = compute_b76_delta_vec(F_arr, K_arr, T_arr, iv_arr, isc_arr)

    for i, r in enumerate(chain_rows):
        if not math.isfinite(r["delta"]) and math.isfinite(calc_delta[i]):
            r["delta"] = float(calc_delta[i])

    perp_map: Dict[Tuple[str, str], dict] = {(p["exchange"], p["underlying"]): p for p in perp_rows}

    grouped: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for r in chain_rows:
        grouped[(r["exchange"], r["underlying"])].append(r)

    features: List[dict] = []
    for (exch, und), rows in sorted(grouped.items()):
        valid_q = sum(
            1 for r in rows
            if math.isfinite(r["best_bid"]) and math.isfinite(r["best_ask"]) and r["best_bid"] > 0 and r["best_ask"] > r["best_bid"]
        )
        valid_q_pct = (valid_q / len(rows) * 100.0) if rows else 0.0
        total_oi = sum(r["open_interest"] for r in rows if math.isfinite(r["open_interest"]))

        idx_vals = [r["index_price"] for r in rows if math.isfinite(r["index_price"]) and r["index_price"] > 0]
        spot = float(np.median(idx_vals)) if idx_vals else math.nan

        p_info = perp_map.get((exch, und), {})
        if not math.isfinite(spot):
            spot = safe_float(p_info.get("index_price"))

        by_exp: Dict[datetime, List[dict]] = defaultdict(list)
        for r in rows:
            if r["dte_days"] >= 0.5:
                by_exp[r["expiry_ts"]].append(r)

        exp_dtes: List[float] = []
        exp_atm_iv: List[float] = []
        exp_skew25: List[float] = []
        exp_bfly25: List[float] = []
        exp_basis_apr: List[float] = []
        exp_atm_spd: List[float] = []

        for exp_ts, erows in sorted(by_exp.items()):
            dte = float(erows[0]["dte_days"])
            calls = [r for r in erows if r["option_type"] == "C"]
            puts = [r for r in erows if r["option_type"] == "P"]

            c_deltas = np.array([r["delta"] for r in calls], dtype=np.float64)
            c_ivs = np.array([r["mark_iv"] for r in calls], dtype=np.float64)
            p_deltas = np.array([r["delta"] for r in puts], dtype=np.float64)
            p_ivs = np.array([r["mark_iv"] for r in puts], dtype=np.float64)

            iv_atm_c = _interp_iv_at_delta(c_deltas, c_ivs, 0.50)
            iv_atm_p = _interp_iv_at_delta(p_deltas, p_ivs, -0.50)
            atm_candidates = [x for x in (iv_atm_c, iv_atm_p) if math.isfinite(x)]
            iv_atm = float(np.mean(atm_candidates)) if atm_candidates else math.nan

            iv_25c = _interp_iv_at_delta(c_deltas, c_ivs, 0.25)
            iv_25p = _interp_iv_at_delta(p_deltas, p_ivs, -0.25)
            skew25 = (iv_25p - iv_25c) if (math.isfinite(iv_25p) and math.isfinite(iv_25c)) else math.nan
            bfly25 = (0.5 * (iv_25p + iv_25c) - iv_atm) if (math.isfinite(iv_25p) and math.isfinite(iv_25c) and math.isfinite(iv_atm)) else math.nan

            basis_apr = math.nan
            atm_spd_pct = math.nan
            if math.isfinite(spot) and spot > 0:
                c_by_k = {r["strike"]: r for r in calls if math.isfinite(r["best_bid"]) and math.isfinite(r["best_ask"]) and r["best_bid"] > 0}
                p_by_k = {r["strike"]: r for r in puts if math.isfinite(r["best_bid"]) and math.isfinite(r["best_ask"]) and r["best_bid"] > 0}
                common_k = sorted(set(c_by_k.keys()) & set(p_by_k.keys()), key=lambda k: abs(k - spot))
                if common_k:
                    k0 = common_k[0]
                    rc, rp = c_by_k[k0], p_by_k[k0]
                    c_mid = 0.5 * (rc["best_bid"] + rc["best_ask"])
                    p_mid = 0.5 * (rp["best_bid"] + rp["best_ask"])
                    F_u = rc["underlying_price"] if math.isfinite(rc["underlying_price"]) else spot
                    mult = 1.0 if rc["quote_ccy"] == "USDC" else F_u
                    f_syn = k0 + (c_mid - p_mid) * mult
                    basis_apr = ((f_syn - spot) / spot) * (365.0 / dte) * 100.0
                    c_spd = (rc["best_ask"] - rc["best_bid"]) / c_mid * 100.0
                    p_spd = (rp["best_ask"] - rp["best_bid"]) / p_mid * 100.0
                    atm_spd_pct = 0.5 * (c_spd + p_spd)

            exp_dtes.append(dte)
            exp_atm_iv.append(iv_atm)
            exp_skew25.append(skew25)
            exp_bfly25.append(bfly25)
            exp_basis_apr.append(basis_apr)
            exp_atm_spd.append(atm_spd_pct)

        iv_7d = _interp_const_maturity_iv(exp_dtes, exp_atm_iv, 7.0)
        iv_14d = _interp_const_maturity_iv(exp_dtes, exp_atm_iv, 14.0)
        iv_30d = _interp_const_maturity_iv(exp_dtes, exp_atm_iv, 30.0)
        iv_60d = _interp_const_maturity_iv(exp_dtes, exp_atm_iv, 60.0)
        slope_7_30 = (iv_7d - iv_30d) if (math.isfinite(iv_7d) and math.isfinite(iv_30d)) else math.nan

        features.append({
            "ts": ts,
            "exchange": exch,
            "underlying": und,
            "spot_price": spot,
            "perp_mark": safe_float(p_info.get("mark_price")),
            "perp_funding_apr": safe_float(p_info.get("funding_apr")),
            "perp_oi": safe_float(p_info.get("open_interest")),
            "active_options": len(rows),
            "valid_quote_pct": round(valid_q_pct, 2),
            "iv_atm_7d": iv_7d,
            "iv_atm_14d": iv_14d,
            "iv_atm_30d": iv_30d,
            "iv_atm_60d": iv_60d,
            "term_slope_7_30": slope_7_30,
            "skew_25d_14d": _interp_linear_by_dte(exp_dtes, exp_skew25, 14.0),
            "skew_25d_30d": _interp_linear_by_dte(exp_dtes, exp_skew25, 30.0),
            "bfly_25d_14d": _interp_linear_by_dte(exp_dtes, exp_bfly25, 14.0),
            "syn_fwd_basis_apr_14d": _interp_linear_by_dte(exp_dtes, exp_basis_apr, 14.0),
            "atm_spread_pct_14d": _interp_linear_by_dte(exp_dtes, exp_atm_spd, 14.0),
            "total_opt_oi": total_oi,
        })

    return features


# ==========================================
# 3. 三池轻量 REST 采集器 (Deribit / Coinbase-USDC / Derive v3)
# ==========================================
def parse_derive_option_name(inst: str, currencies: List[str], exact_expiry_sec: Optional[int] = None) -> Optional[dict]:
    parts = inst.split("-")
    if len(parts) < 4 or len(parts) > 5:
        return None
    ccy, expiry_str, strike_str, opt_type = parts[0], parts[1], parts[2], parts[3]
    if ccy not in currencies or opt_type not in ("C", "P"):
        return None
    try:
        if exact_expiry_sec is not None:
            expiry_dt = datetime.fromtimestamp(int(exact_expiry_sec), tz=timezone.utc)
        else:
            expiry_dt = datetime.strptime(expiry_str, "%Y%m%d").replace(hour=8, minute=0, second=0, tzinfo=timezone.utc)
        strike = float(strike_str.replace("_", "."))
    except (ValueError, TypeError):
        return None
    return {
        "underlying": ccy,
        "expiry_ts": expiry_dt,
        "expiry_ymd": expiry_str,
        "strike": strike,
        "option_type": opt_type,
        "quote_ccy": "USDC",
    }


class MetadataCache:
    """每小时刷新一次活跃合约静态元数据"""
    def __init__(self, max_dte_days: int = MAX_DTE_DAYS):
        self.max_dte_days = max_dte_days
        self.last_refresh: float = 0.0
        self.deribit_opt: Dict[str, dict] = {}
        self.cb_opt: Dict[str, dict] = {}
        self.derive_opt: Dict[str, dict] = {}
        self.derive_expiries: Dict[str, List[str]] = defaultdict(list)

    async def ensure_fresh(self, session: aiohttp.ClientSession, now_utc: datetime):
        if (time.monotonic() - self.last_refresh) < META_REFRESH_SEC and (self.deribit_opt or self.cb_opt or self.derive_opt):
            return
        await asyncio.gather(
            self._refresh_deribit_like(session, "https://www.deribit.com/api/v2", COIN_CURRENCIES, False, now_utc),
            self._refresh_deribit_like(session, "https://drb.coinbase.com/api/v2", USDC_CURRENCIES, True, now_utc),
            self._refresh_derive(session, USDC_CURRENCIES, now_utc),
            return_exceptions=True,
        )
        self.last_refresh = time.monotonic()
        print(
            f"[META] refreshed | deribit={len(self.deribit_opt)} | coinbase_usdc={len(self.cb_opt)} | "
            f"derive={len(self.derive_opt)} ({sum(len(v) for v in self.derive_expiries.values())} expiry buckets)",
            flush=True,
        )

    async def _refresh_deribit_like(
        self, session: aiohttp.ClientSession, base_url: str, currencies: List[str], usdc_linear: bool, now_utc: datetime
    ):
        meta: Dict[str, dict] = {}
        query_ccys = ["USDC"] if usdc_linear else currencies
        for ccy in query_ccys:
            url = f"{base_url}/public/get_instruments?currency={ccy}&kind=option&expired=false"
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status != 200:
                        continue
                    data = await resp.json(loads=orjson.loads)
                for item in data.get("result", []):
                    inst = item["instrument_name"]
                    base = (item.get("base_currency") or inst.split("_")[0].split("-")[0]).upper()
                    if base not in currencies:
                        continue
                    exp_dt = datetime.fromtimestamp(item["expiration_timestamp"] / 1000.0, tz=timezone.utc)
                    dte = (exp_dt - now_utc).total_seconds() / 86400.0
                    if dte <= 0 or (self.max_dte_days > 0 and dte > self.max_dte_days):
                        continue
                    meta[inst] = {
                        "underlying": base,
                        "expiry_ts": exp_dt,
                        "strike": float(item["strike"]),
                        "option_type": "C" if item["option_type"] == "call" else "P",
                        "quote_ccy": "USDC" if usdc_linear else base,
                    }
            except Exception as e:
                print(f"[META WARN] {base_url} {ccy} failed: {e}", flush=True)
        if meta:
            if usdc_linear:
                self.cb_opt = meta
            else:
                self.deribit_opt = meta

    async def _refresh_derive(self, session: aiohttp.ClientSession, currencies: List[str], now_utc: datetime):
        url = "https://api.derive.xyz/v3/public/get_all_live_instruments"
        meta: Dict[str, dict] = {}
        exp_map: Dict[str, set] = defaultdict(set)
        try:
            async with session.post(
                url, json={"instrument_type": "option"}, timeout=aiohttp.ClientTimeout(total=12)
            ) as resp:
                if resp.status != 200:
                    print(f"[META WARN] Derive HTTP {resp.status}", flush=True)
                    return
                data = await resp.json(loads=orjson.loads)
            for item in data.get("result", []):
                inst = item if isinstance(item, str) else item.get("instrument_name", "")
                exact_exp = None if isinstance(item, str) else (item.get("option_details") or {}).get("expiry")
                parsed = parse_derive_option_name(inst, currencies, exact_expiry_sec=exact_exp)
                if not parsed:
                    continue
                dte = (parsed["expiry_ts"] - now_utc).total_seconds() / 86400.0
                if dte <= 0 or (self.max_dte_days > 0 and dte > self.max_dte_days):
                    continue
                meta[inst] = parsed
                exp_map[parsed["underlying"]].add(parsed["expiry_ymd"])
        except Exception as e:
            print(f"[META WARN] Derive refresh failed: {e}", flush=True)
            return

        if meta:
            self.derive_opt = meta
            self.derive_expiries = {k: sorted(v) for k, v in exp_map.items()}


async def fetch_deribit_like_snapshot(
    session: aiohttp.ClientSession,
    ts: datetime,
    exchange: str,
    base_url: str,
    currencies: List[str],
    usdc_linear: bool,
    opt_meta: Dict[str, dict],
) -> Tuple[List[dict], List[dict]]:
    chain_rows: List[dict] = []
    perp_rows: List[dict] = []
    query_ccys = ["USDC"] if usdc_linear else currencies

    index_by_und: Dict[str, float] = {}
    for ccy in query_ccys:
        url = f"{base_url}/public/get_book_summary_by_currency?currency={ccy}&kind=future"
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status != 200:
                    continue
                data = await resp.json(loads=orjson.loads)
            for item in data.get("result", []):
                inst = item.get("instrument_name", "")
                if not inst.endswith("-PERPETUAL"):
                    continue
                und = inst.split("_")[0].split("-")[0].upper()
                if und not in currencies:
                    continue
                mark_px = safe_float(item.get("mark_price"))
                est_idx = safe_float(item.get("estimated_delivery_price"))
                idx_px = est_idx if math.isfinite(est_idx) else mark_px
                if math.isfinite(idx_px):
                    index_by_und[und] = idx_px
                f8 = safe_float(item.get("funding_8h"))
                if not math.isfinite(f8):
                    f8 = safe_float(item.get("current_funding"))
                f1h = f8 / 8.0 if math.isfinite(f8) else math.nan
                f_apr = f8 * 3.0 * 365.0 * 100.0 if math.isfinite(f8) else math.nan
                perp_rows.append({
                    "ts": ts,
                    "exchange": exchange,
                    "underlying": und,
                    "instrument_name": inst,
                    "quote_ccy": "USDC" if usdc_linear else und,
                    "index_price": idx_px,
                    "mark_price": mark_px,
                    "best_bid": safe_float(item.get("bid_price")),
                    "best_ask": safe_float(item.get("ask_price")),
                    "funding_rate_1h": f1h,
                    "funding_apr": f_apr,
                    "open_interest": safe_float(item.get("open_interest")),
                    "volume_24h": safe_float(item.get("volume")),
                })
        except Exception as e:
            print(f"[SNAP WARN] {exchange} perp {ccy}: {e}", flush=True)

    for ccy in query_ccys:
        url = f"{base_url}/public/get_book_summary_by_currency?currency={ccy}&kind=option"
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=12)) as resp:
                if resp.status != 200:
                    continue
                data = await resp.json(loads=orjson.loads)
            for item in data.get("result", []):
                inst = item.get("instrument_name", "")
                m = opt_meta.get(inst)
                if not m:
                    continue
                dte = (m["expiry_ts"] - ts).total_seconds() / 86400.0
                if dte <= 0:
                    continue
                und = m["underlying"]
                u_px = safe_float(item.get("underlying_price"))
                idx_px = index_by_und.get(und, u_px)
                raw_iv = safe_float(item.get("mark_iv"))
                mark_iv = (raw_iv / 100.0) if math.isfinite(raw_iv) else math.nan
                chain_rows.append({
                    "ts": ts,
                    "exchange": exchange,
                    "underlying": und,
                    "expiry_ts": m["expiry_ts"],
                    "dte_days": dte,
                    "strike": m["strike"],
                    "option_type": m["option_type"],
                    "instrument_name": inst,
                    "quote_ccy": m["quote_ccy"],
                    "index_price": idx_px,
                    "underlying_price": u_px,
                    "mark_price": safe_float(item.get("mark_price")),
                    "best_bid": safe_float(item.get("bid_price")),
                    "best_ask": safe_float(item.get("ask_price")),
                    "bid_size": math.nan,
                    "ask_size": math.nan,
                    "mark_iv": mark_iv,
                    "delta": math.nan,
                    "open_interest": safe_float(item.get("open_interest")),
                    "volume_24h": safe_float(item.get("volume")),
                })
        except Exception as e:
            print(f"[SNAP WARN] {exchange} opt {ccy}: {e}", flush=True)

    return chain_rows, perp_rows


async def fetch_derive_snapshot(
    session: aiohttp.ClientSession,
    ts: datetime,
    currencies: List[str],
    opt_meta: Dict[str, dict],
    expiries_by_ccy: Dict[str, List[str]],
) -> Tuple[List[dict], List[dict]]:
    chain_rows: List[dict] = []
    perp_rows: List[dict] = []
    url = "https://api.derive.xyz/v3/public/get_tickers"

    # 1. 拉取全部 Derive v3 永续快照 (1 次批量调用)
    try:
        async with session.post(
            url, json={"instrument_type": "perp"}, timeout=aiohttp.ClientTimeout(total=10)
        ) as resp:
            if resp.status == 200:
                data = await resp.json(loads=orjson.loads)
                tickers = (data.get("result") or {}).get("tickers") or data.get("result") or {}
                if isinstance(tickers, dict):
                    for inst, t in tickers.items():
                        if not isinstance(t, dict) or not inst.endswith("-PERP"):
                            continue
                        und = inst.split("-")[0].upper()
                        if und not in currencies:
                            continue
                        f1h = safe_float(t.get("f"))
                        f_apr = f1h * 24.0 * 365.0 * 100.0 if math.isfinite(f1h) else math.nan
                        st = t.get("stats") or {}
                        perp_rows.append({
                            "ts": ts,
                            "exchange": "derive",
                            "underlying": und,
                            "instrument_name": inst,
                            "quote_ccy": "USDC",
                            "index_price": safe_float(t.get("I")),
                            "mark_price": safe_float(t.get("M")),
                            "best_bid": safe_float(t.get("b")),
                            "best_ask": safe_float(t.get("a")),
                            "funding_rate_1h": f1h,
                            "funding_apr": f_apr,
                            "open_interest": safe_float(st.get("oi")),
                            "volume_24h": safe_float(st.get("v")),
                        })
    except Exception as e:
        print(f"[SNAP WARN] derive perp failed: {e}", flush=True)

    # 2. 按 (currency, expiry_date) 限并发批量拉取期权快照 (含完整 stats.oi)
    sem = asyncio.Semaphore(DERIVE_CONCURRENCY)

    async def fetch_bucket(ccy: str, ymd: str):
        async with sem:
            try:
                async with session.post(
                    url,
                    json={"instrument_type": "option", "currency": ccy, "expiry_date": ymd},
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    if resp.status != 200:
                        return []
                    data = await resp.json(loads=orjson.loads)
                tickers = (data.get("result") or {}).get("tickers") or data.get("result") or {}
                if not isinstance(tickers, dict):
                    return []
                out = []
                for inst, t in tickers.items():
                    if not isinstance(t, dict):
                        continue
                    m = opt_meta.get(inst) or parse_derive_option_name(inst, currencies)
                    if not m:
                        continue
                    dte = (m["expiry_ts"] - ts).total_seconds() / 86400.0
                    if dte <= 0:
                        continue
                    op = t.get("option_pricing") or {}
                    st = t.get("stats") or {}
                    out.append({
                        "ts": ts,
                        "exchange": "derive",
                        "underlying": m["underlying"],
                        "expiry_ts": m["expiry_ts"],
                        "dte_days": dte,
                        "strike": m["strike"],
                        "option_type": m["option_type"],
                        "instrument_name": inst,
                        "quote_ccy": "USDC",
                        "index_price": safe_float(t.get("I")),
                        "underlying_price": safe_float(op.get("f")),
                        "mark_price": safe_float(t.get("M")),
                        "best_bid": safe_float(t.get("b")),
                        "best_ask": safe_float(t.get("a")),
                        "bid_size": safe_float(t.get("B")),
                        "ask_size": safe_float(t.get("A")),
                        "mark_iv": safe_float(op.get("i")),
                        "delta": safe_float(op.get("d")),
                        "open_interest": safe_float(st.get("oi")),
                        "volume_24h": safe_float(st.get("v")),
                    })
                return out
            except Exception as e:
                print(f"[SNAP WARN] derive opt {ccy} {ymd}: {e}", flush=True)
                return []

    tasks = [
        fetch_bucket(ccy, ymd)
        for ccy, ymds in expiries_by_ccy.items()
        for ymd in ymds
    ]
    if tasks:
        batches = await asyncio.gather(*tasks)
        for b in batches:
            chain_rows.extend(b)

    return chain_rows, perp_rows


# ==========================================
# 4. 小时级原子落盘缓冲器 (杜绝碎文件)
# ==========================================
class HourlyParquetBuffer:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.buffers: Dict[Tuple[str, str, str], List[dict]] = defaultdict(list)
        self._seq = 0

    def add(self, table: str, ts: datetime, rows: List[dict]):
        if not rows:
            return
        key = (table, ts.strftime("%Y-%m-%d"), ts.strftime("%H"))
        self.buffers[key].extend(rows)

    def flush_closed_hours(self, cur_ts: datetime):
        cur_dt_hr = (cur_ts.strftime("%Y-%m-%d"), cur_ts.strftime("%H"))
        for key in list(self.buffers.keys()):
            if (key[1], key[2]) < cur_dt_hr and self.buffers[key]:
                self._flush_key(key)

    def flush_all(self):
        for key in list(self.buffers.keys()):
            if self.buffers[key]:
                self._flush_key(key)

    def _flush_key(self, key: Tuple[str, str, str]):
        rows = self.buffers.pop(key, [])
        if not rows:
            return
        table, dt_str, hr_str = key
        out_dir = self.base_dir / table / f"dt={dt_str}"
        out_dir.mkdir(parents=True, exist_ok=True)
        self._seq += 1
        ts_ms = int(time.time() * 1000)
        tmp_path = out_dir / f".hr={hr_str}-{ts_ms}-{self._seq}.parquet.tmp"
        out_path = out_dir / f"hr={hr_str}-{ts_ms}-{self._seq}.parquet"
        pa_tbl = pa.Table.from_pylist(rows, schema=SCHEMAS[table])
        pq.write_table(pa_tbl, tmp_path, compression="zstd", compression_level=5)
        os.replace(tmp_path, out_path)
        size_kb = out_path.stat().st_size / 1024.0
        print(f"[FLUSH] {out_path} ({len(rows):,} rows, {size_kb:.1f} KB)", flush=True)


# ==========================================
# 5. 主循环与 CLI 入口
# ==========================================
async def take_one_snapshot(
    session: aiohttp.ClientSession,
    meta_cache: MetadataCache,
    buf: HourlyParquetBuffer,
    flush_immediately: bool = False,
):
    t0 = time.monotonic()
    ts = datetime.now(timezone.utc).replace(microsecond=0)
    await meta_cache.ensure_fresh(session, ts)

    results = await asyncio.gather(
        fetch_deribit_like_snapshot(
            session, ts, "deribit", "https://www.deribit.com/api/v2",
            COIN_CURRENCIES, False, meta_cache.deribit_opt,
        ),
        fetch_deribit_like_snapshot(
            session, ts, "coinbase_usdc", "https://drb.coinbase.com/api/v2",
            USDC_CURRENCIES, True, meta_cache.cb_opt,
        ),
        fetch_derive_snapshot(
            session, ts, USDC_CURRENCIES, meta_cache.derive_opt, meta_cache.derive_expiries,
        ),
        return_exceptions=True,
    )

    chain_rows: List[dict] = []
    perp_rows: List[dict] = []
    for res in results:
        if isinstance(res, Exception):
            print(f"[SNAP ERROR] {res}", flush=True)
            continue
        c_r, p_r = res
        chain_rows.extend(c_r)
        perp_rows.extend(p_r)

    feat_rows = compute_surface_features(ts, chain_rows, perp_rows)

    buf.add("chain", ts, chain_rows)
    buf.add("perp", ts, perp_rows)
    buf.add("features", ts, feat_rows)
    if flush_immediately:
        buf.flush_all()
    else:
        buf.flush_closed_hours(ts)

    elapsed = time.monotonic() - t0
    print(
        f"[SNAP {ts.strftime('%H:%M:%S UTC')}] chain={len(chain_rows):,} | perp={len(perp_rows)} | "
        f"features={len(feat_rows)} | elapsed={elapsed:.2f}s",
        flush=True,
    )
    for f in feat_rows:
        iv14 = f"{f['iv_atm_14d']*100:.1f}%" if math.isfinite(f["iv_atm_14d"]) else "n/a"
        slp = f"{f['term_slope_7_30']*100:+.1f}v" if math.isfinite(f["term_slope_7_30"]) else "n/a"
        skw = f"{f['skew_25d_14d']*100:+.1f}v" if math.isfinite(f["skew_25d_14d"]) else "n/a"
        fnd = f"{f['perp_funding_apr']:+.1f}%" if math.isfinite(f["perp_funding_apr"]) else "n/a"
        print(
            f"  {f['exchange']:<13} {f['underlying']:<4} spot={f['spot_price']:>8.2f} "
            f"IV14={iv14:<6} 7-30={slp:<6} SKW25={skw:<6} FUND={fnd:<7} OI={f['total_opt_oi']:>8.0f}",
            flush=True,
        )


async def run_service(args: argparse.Namespace):
    out_dir = args.out_dir.expanduser().resolve()
    interval = args.interval
    print(
        f"[INIT] Lightweight Surface Snapshotter | OUT_DIR={out_dir} | "
        f"INTERVAL={interval}s | MAX_DTE={MAX_DTE_DAYS}d | ONCE={args.once}",
        flush=True,
    )
    meta_cache = MetadataCache(max_dte_days=MAX_DTE_DAYS)
    buf = HourlyParquetBuffer(out_dir)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    connector = aiohttp.TCPConnector(limit=24, ttl_dns_cache=300)
    async with aiohttp.ClientSession(connector=connector) as session:
        if args.once:
            await take_one_snapshot(session, meta_cache, buf, flush_immediately=True)
            return

        while not stop_event.is_set():
            cycle_start = time.monotonic()
            await take_one_snapshot(session, meta_cache, buf, flush_immediately=args.flush_each)
            sleep_sec = max(1.0, interval - (time.monotonic() - cycle_start))
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=sleep_sec)
            except asyncio.TimeoutError:
                pass

    print("[SHUTDOWN] Flushing remaining hourly buffers...", flush=True)
    buf.flush_all()
    print("[SHUTDOWN] Clean exit.", flush=True)


def main():
    p = argparse.ArgumentParser(
        description="Lightweight 5-min Volatility Surface & Perp Snapshotter (Deribit / Coinbase-USDC / Derive v3)"
    )
    p.add_argument("--out-dir", type=Path, default=OUT_DIR, help="输出根目录 (默认 /root/data/surface_5m)")
    p.add_argument("--interval", type=int, default=SNAPSHOT_INTERVAL_SEC, help="采样间隔秒数 (默认 300 = 5 分钟)")
    p.add_argument("--once", action="store_true", help="仅抓取并落盘 1 次后退出 (用于验收或配合 systemd.timer)")
    p.add_argument("--flush-each", action="store_true", help="每次采样立即刷盘 (默认按整点每小时合并落盘)")
    args = p.parse_args()
    asyncio.run(run_service(args))


if __name__ == "__main__":
    main()