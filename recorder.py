#!/usr/bin/env python3
"""
三池全链期权异步录制器 (BTC / ETH / SOL / HYPE):
- deribit       : 币本位主盘 (仅 BTC / ETH)
- derive        : Derive v3 USDC 期权池 (BTC / ETH / SOL / HYPE)
- coinbase_usdc : Coinbase Global Derivatives / Deribit 统一 USDC 线性期权池 (BTC / ETH / SOL / HYPE)

已集成全部 P0/P1 修复与资源优化:
- P0-2: 严格按 recv_ts (UTC) 分区落盘，杜绝跨整点漂移
- P0-3: 统一 DATA_DIR 绝对路径解析
- P1-1: 动态订阅失败指数退避重试 + 断线重连全量补订
- P1-2: .parquet.tmp 原子替换 + 写盘异常 Discord 告警与内存回滚恢复
- P1-4: InstrumentRegistry 跨交易所合约唯一性校验
- 资源优化: L2 前 5 档去重、opt_ticker 分级去重 (含 NaN 归一化与 30s 保活心跳)、
           远月合约 DTE 过滤 (默认 120 天)、opt_trades 600s 长周期刷盘、分片错峰建连防 429
"""
import asyncio
import math
import os
import signal
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import aiohttp
import orjson
import pyarrow as pa
import pyarrow.parquet as pq
import websockets


def _parse_csv_env(name: str, default: str) -> List[str]:
    raw = os.getenv(name, default)
    return [x.strip().upper() for x in raw.split(",") if x.strip()]


# ==========================================
# 1. 全局配置与 PyArrow Schema 定义 (P0-3)
# ==========================================
DATA_DIR: Path = Path(os.getenv("DATA_DIR", "/root/data")).expanduser().resolve()
DISCORD_WEBHOOK_URL: str = os.getenv("DISCORD_WEBHOOK_URL", "")

# 关键区分: Deribit 币本位期权仅支持 BTC/ETH; SOL/HYPE 在 Deribit/Coinbase 与 Derive 均为 USDC 线性结算
COIN_MARGINED_CURRENCIES: List[str] = _parse_csv_env("COIN_MARGINED_CURRENCIES", "BTC,ETH")
USDC_CURRENCIES: List[str] = _parse_csv_env("USDC_CURRENCIES", "BTC,ETH,SOL,HYPE")

MAX_CHANNELS_PER_SHARD: int = int(os.getenv("MAX_CHANNELS_PER_SHARD", "150"))
SHARD_SPAWN_DELAY_SEC: float = float(os.getenv("SHARD_SPAWN_DELAY_SEC", "0.15"))
DISCOVERY_INTERVAL_SEC: int = int(os.getenv("DISCOVERY_INTERVAL_SEC", "600"))
MAX_RECOVERY_BUFFER_ROWS: int = int(os.getenv("MAX_RECOVERY_BUFFER_ROWS", "500000"))

# 资源优化参数 (均支持通过 /etc/options-recorder.env 热调)
MAX_EXPIRY_DTE_DAYS: int = int(os.getenv("MAX_EXPIRY_DTE_DAYS", "120"))  # <=0 表示不限制远月
TICKER_HEARTBEAT_SEC: float = float(os.getenv("TICKER_HEARTBEAT_SEC", "30.0"))
TICKER_MIN_INTERVAL_SEC: float = float(os.getenv("TICKER_MIN_INTERVAL_SEC", "1.0"))
TRADES_FLUSH_INTERVAL_SEC: float = float(os.getenv("TRADES_FLUSH_INTERVAL_SEC", "600.0"))

TABLE_FLUSH_INTERVALS: Dict[str, float] = {
    "opt_orderbook_l2": 60.0,
    "opt_ticker": 60.0,
    "opt_trades": TRADES_FLUSH_INTERVAL_SEC,
}

SCHEMAS = {
    "opt_orderbook_l2": pa.schema([
        ("recv_ts", pa.timestamp("us", tz="UTC")),
        ("exchange_ts", pa.timestamp("ms", tz="UTC")),
        ("exchange", pa.string()),
        ("underlying", pa.string()),
        ("expiry_ts", pa.timestamp("s", tz="UTC")),
        ("strike", pa.float64()),
        ("option_type", pa.string()),
        ("instrument_name", pa.string()),
        ("quote_ccy", pa.string()),
        ("seq_id", pa.uint64()),
        ("bid_prices", pa.list_(pa.float64())),
        ("bid_sizes", pa.list_(pa.float64())),
        ("ask_prices", pa.list_(pa.float64())),
        ("ask_sizes", pa.list_(pa.float64())),
    ]),
    "opt_ticker": pa.schema([
        ("recv_ts", pa.timestamp("us", tz="UTC")),
        ("exchange_ts", pa.timestamp("ms", tz="UTC")),
        ("exchange", pa.string()),
        ("underlying", pa.string()),
        ("expiry_ts", pa.timestamp("s", tz="UTC")),
        ("strike", pa.float64()),
        ("option_type", pa.string()),
        ("instrument_name", pa.string()),
        ("quote_ccy", pa.string()),
        ("index_price", pa.float64()),
        ("underlying_price", pa.float64()),
        ("mark_price", pa.float64()),
        ("best_bid", pa.float64()),
        ("best_ask", pa.float64()),
        ("mark_iv", pa.float64()),
        ("bid_iv", pa.float64()),
        ("ask_iv", pa.float64()),
        ("delta", pa.float64()),
        ("gamma", pa.float64()),
        ("vega", pa.float64()),
        ("theta", pa.float64()),
        ("open_interest", pa.float64()),
        ("min_price_band", pa.float64()),
        ("max_price_band", pa.float64()),
    ]),
    "opt_trades": pa.schema([
        ("recv_ts", pa.timestamp("us", tz="UTC")),
        ("exchange_ts", pa.timestamp("ms", tz="UTC")),
        ("exchange", pa.string()),
        ("underlying", pa.string()),
        ("expiry_ts", pa.timestamp("s", tz="UTC")),
        ("strike", pa.float64()),
        ("option_type", pa.string()),
        ("instrument_name", pa.string()),
        ("quote_ccy", pa.string()),
        ("trade_id", pa.string()),
        ("side", pa.string()),
        ("price", pa.float64()),
        ("size", pa.float64()),
        ("iv", pa.float64()),
        ("index_price", pa.float64()),
        ("is_block_trade", pa.uint8()),
    ]),
}


def safe_float(val: Any) -> float:
    """缺失值统一转为 NaN，严禁用 0 填充"""
    if val is None or val == "":
        return math.nan
    try:
        f = float(val)
        return math.nan if math.isnan(f) else f
    except (ValueError, TypeError):
        return math.nan


def _norm_sig_val(val: Any, ndigits: Optional[int] = None) -> Any:
    """将 IEEE 754 NaN / Inf 归一化为 None，避免 tuple 去重时因 NaN != NaN 失效"""
    if val is None:
        return None
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        return round(val, ndigits) if ndigits is not None else val
    return val


# ==========================================
# 2. Discord Webhook 告警模块
# ==========================================
class DiscordAlerter:
    def __init__(self, webhook_url: str, cooldown_sec: float = 60.0):
        self.webhook_url = webhook_url
        self.cooldown_sec = cooldown_sec
        self._last_sent: Dict[str, float] = {}

    def notify(self, key: str, message: str):
        now = time.monotonic()
        if now - self._last_sent.get(key, 0.0) < self.cooldown_sec:
            return
        self._last_sent[key] = now
        print(f"[ALERT][{key}] {message}", flush=True)
        if self.webhook_url:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self._post(f"**[Options Recorder | {key}]** {message}"))
            except RuntimeError:
                pass

    async def _post(self, content: str):
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.webhook_url,
                    json={"content": content},
                    timeout=aiohttp.ClientTimeout(total=5),
                ) as resp:
                    if resp.status >= 400:
                        print(f"[ALERT ERROR] Discord HTTP {resp.status}", flush=True)
        except Exception as e:
            print(f"[ALERT ERROR] Failed to send Discord webhook: {e}", flush=True)


# ==========================================
# 3. 异步分批 Parquet Writer (P0-2 + P1-2 + L2/Ticker 去重 + 分表刷盘)
# ==========================================
BufferKey = Tuple[str, str, str, str, str]  # (table, exchange, underlying, dt_str, hr_str)


class ParquetBatchWriter:
    def __init__(
        self,
        alerter: DiscordAlerter,
        base_dir: Path = DATA_DIR,
        flush_rows: int = 50_000,
        flush_interval: float = 60.0,
        table_flush_intervals: Optional[Dict[str, float]] = None,
        ticker_heartbeat_sec: float = TICKER_HEARTBEAT_SEC,
        ticker_min_interval_sec: float = TICKER_MIN_INTERVAL_SEC,
    ):
        self.alerter = alerter
        self.base_dir = Path(base_dir).expanduser().resolve()
        self.flush_rows = flush_rows
        self.flush_interval = flush_interval
        self.table_flush_intervals: Dict[str, float] = (
            dict(table_flush_intervals) if table_flush_intervals is not None else dict(TABLE_FLUSH_INTERVALS)
        )
        self.ticker_heartbeat_sec = ticker_heartbeat_sec
        self.ticker_min_interval_sec = ticker_min_interval_sec

        self.queue: asyncio.Queue = asyncio.Queue(maxsize=300_000)
        self.buffers: Dict[BufferKey, List[dict]] = defaultdict(list)
        self._buffer_opened_at: Dict[BufferKey, float] = {}
        self._last_l2_sig: Dict[Tuple[str, str], tuple] = {}
        # (exchange, instrument_name) -> (bbo_sig, meta_sig, last_emit_mono)
        self._last_ticker_state: Dict[Tuple[str, str], Tuple[tuple, tuple, float]] = {}
        self._dedup_stats: Dict[str, int] = defaultdict(int)
        self._last_stats_log: float = time.monotonic()
        self._part_seq: int = 0
        self._running: bool = True

    def total_buffered_rows(self) -> int:
        return sum(len(v) for v in self.buffers.values())

    def put_nowait(
        self,
        table: str,
        row: dict,
        dedup_l2: bool = False,
        dedup_ticker: bool = False,
    ):
        if dedup_l2 and table == "opt_orderbook_l2":
            sig = (
                tuple(_norm_sig_val(x) for x in row["bid_prices"][:5]),
                tuple(_norm_sig_val(x) for x in row["bid_sizes"][:5]),
                tuple(_norm_sig_val(x) for x in row["ask_prices"][:5]),
                tuple(_norm_sig_val(x) for x in row["ask_sizes"][:5]),
            )
            k = (row["exchange"], row["instrument_name"])
            if self._last_l2_sig.get(k) == sig:
                self._dedup_stats["l2_dropped"] += 1
                return
            self._last_l2_sig[k] = sig
            self._dedup_stats["l2_kept"] += 1

        elif dedup_ticker and table == "opt_ticker":
            bbo_sig = (
                _norm_sig_val(row["best_bid"]),
                _norm_sig_val(row["best_ask"]),
            )
            meta_sig = (
                _norm_sig_val(row["mark_iv"], 3),       # 0.1 vol 点变化触发
                _norm_sig_val(row["open_interest"], 2),
            )
            now_mono = time.monotonic()
            k = (row["exchange"], row["instrument_name"])
            prev = self._last_ticker_state.get(k)
            if prev is not None:
                prev_bbo, prev_meta, last_ts = prev
                elapsed = now_mono - last_ts
                if bbo_sig == prev_bbo:
                    if meta_sig == prev_meta:
                        if elapsed < self.ticker_heartbeat_sec:
                            self._dedup_stats["ticker_dropped"] += 1
                            return
                    elif elapsed < self.ticker_min_interval_sec:
                        self._dedup_stats["ticker_dropped"] += 1
                        return
            self._last_ticker_state[k] = (bbo_sig, meta_sig, now_mono)
            self._dedup_stats["ticker_kept"] += 1

        try:
            self.queue.put_nowait((table, row))
        except asyncio.QueueFull:
            self.alerter.notify(
                "queue_full",
                f"Writer queue full (size={self.queue.maxsize}), dropping {table} records!",
            )

    def _append_row_to_buffer(self, table: str, row: dict) -> BufferKey:
        recv_ts: datetime = row["recv_ts"]
        if recv_ts.tzinfo is None:
            recv_ts = recv_ts.replace(tzinfo=timezone.utc)
        else:
            recv_ts = recv_ts.astimezone(timezone.utc)
        row["recv_ts"] = recv_ts

        dt_str = recv_ts.strftime("%Y-%m-%d")
        hr_str = recv_ts.strftime("%H")
        key: BufferKey = (table, row["exchange"], row["underlying"], dt_str, hr_str)
        if key not in self._buffer_opened_at:
            self._buffer_opened_at[key] = time.monotonic()
        self.buffers[key].append(row)
        return key

    def _maybe_log_dedup_stats(self, now_mono: float):
        if now_mono - self._last_stats_log < 300.0:
            return
        self._last_stats_log = now_mono
        tk_k, tk_d = self._dedup_stats["ticker_kept"], self._dedup_stats["ticker_dropped"]
        l2_k, l2_d = self._dedup_stats["l2_kept"], self._dedup_stats["l2_dropped"]
        tk_pct = (tk_d / (tk_k + tk_d) * 100.0) if (tk_k + tk_d) else 0.0
        l2_pct = (l2_d / (l2_k + l2_d) * 100.0) if (l2_k + l2_d) else 0.0
        print(
            f"[DEDUP 5m] ticker: kept={tk_k:,} dropped={tk_d:,} ({tk_pct:.1f}%) | "
            f"l2: kept={l2_k:,} dropped={l2_d:,} ({l2_pct:.1f}%)",
            flush=True,
        )
        self._dedup_stats.clear()

    async def run(self):
        while self._running or not self.queue.empty():
            try:
                table, row = await asyncio.wait_for(self.queue.get(), timeout=1.0)
                key = self._append_row_to_buffer(table, row)
                if len(self.buffers[key]) >= self.flush_rows:
                    await self._flush_key(key)
            except asyncio.TimeoutError:
                pass

            now_mono = time.monotonic()
            now_utc = datetime.now(timezone.utc)
            cur_dt_hr = (now_utc.strftime("%Y-%m-%d"), now_utc.strftime("%H"))

            expired_keys = []
            for k, opened in list(self._buffer_opened_at.items()):
                if not self.buffers.get(k):
                    continue
                base_interval = self.table_flush_intervals.get(k[0], self.flush_interval)
                # 已闭合的上一小时分区（如 opt_trades 跨整点残留）在 60s 宽限后强制刷盘
                is_closed_hour = (k[3], k[4]) < cur_dt_hr
                effective_interval = min(base_interval, 60.0) if is_closed_hour else base_interval
                if (now_mono - opened) >= effective_interval:
                    expired_keys.append(k)

            for k in expired_keys:
                await self._flush_key(k)

            self._maybe_log_dedup_stats(now_mono)

    async def flush_all(self):
        while not self.queue.empty():
            table, row = self.queue.get_nowait()
            self._append_row_to_buffer(table, row)

        for key in list(self.buffers.keys()):
            if self.buffers[key]:
                await self._flush_key(key)

    async def _flush_key(self, key: BufferKey):
        rows = self.buffers.pop(key, [])
        self._buffer_opened_at.pop(key, None)
        if not rows:
            return

        self._part_seq += 1
        seq = self._part_seq
        try:
            await asyncio.to_thread(self._write_parquet, key, rows, seq)
        except Exception as e:
            self.alerter.notify(
                "parquet_write_error",
                f"Failed to flush {key} ({len(rows)} rows): {e}. Re-queuing batch for retry.",
            )
            current_total = self.total_buffered_rows()
            if current_total + len(rows) <= MAX_RECOVERY_BUFFER_ROWS:
                self.buffers[key] = rows + self.buffers.get(key, [])
                self._buffer_opened_at.setdefault(key, time.monotonic())
            else:
                self.alerter.notify(
                    "parquet_recovery_cap",
                    f"Recovery buffer cap ({MAX_RECOVERY_BUFFER_ROWS}) reached; dropping {len(rows)} rows for {key}!",
                )

    def _write_parquet(self, key: BufferKey, rows: List[dict], seq: int):
        table_name, exchange, underlying, dt_str, hr_str = key
        out_dir = (
            self.base_dir
            / table_name
            / f"exchange={exchange}"
            / f"underlying={underlying}"
            / f"dt={dt_str}"
            / f"hr={hr_str}"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        ts_ms = int(time.time() * 1000)
        tmp_path = out_dir / f".part-{ts_ms}-{seq}.parquet.tmp"
        out_path = out_dir / f"part-{ts_ms}-{seq}.parquet"

        pa_table = pa.Table.from_pylist(rows, schema=SCHEMAS[table_name])
        pq.write_table(pa_table, tmp_path, compression="zstd", compression_level=3)
        os.replace(tmp_path, out_path)
        print(f"[FLUSH] {out_path} ({len(rows)} rows)", flush=True)

    def stop(self):
        self._running = False


# ==========================================
# 4. 跨交易所合约唯一性校验器 (P1-4)
# ==========================================
class InstrumentRegistry:
    """校验全局 instrument_name 不跨所冲突，且单所内四元组唯一"""
    def __init__(self, alerter: DiscordAlerter):
        self.alerter = alerter
        self.global_inst_owner: Dict[str, str] = {}
        self.spec_to_inst: Dict[Tuple[str, str, datetime, float, str], str] = {}

    def filter_and_register(self, exchange: str, raw_meta: Dict[str, dict]) -> Dict[str, dict]:
        accepted: Dict[str, dict] = {}
        for inst, info in raw_meta.items():
            owner = self.global_inst_owner.get(inst)
            if owner is not None and owner != exchange:
                self.alerter.notify(
                    f"inst_collision_{inst}",
                    f"Cross-exchange instrument_name collision detected: '{inst}' claimed by both '{owner}' and '{exchange}'! Skipping on '{exchange}'.",
                )
                continue

            spec_key = (
                exchange,
                info["underlying"],
                info["expiry_ts"],
                round(float(info["strike"]), 8),
                info["option_type"],
            )
            existing_inst = self.spec_to_inst.get(spec_key)
            if existing_inst is not None and existing_inst != inst:
                self.alerter.notify(
                    f"spec_dup_{exchange}_{inst}",
                    f"Duplicate option spec on '{exchange}': {spec_key} mapped to '{existing_inst}' and '{inst}'. Keeping '{existing_inst}'.",
                )
                continue

            self.global_inst_owner[inst] = exchange
            self.spec_to_inst[spec_key] = inst
            accepted[inst] = info
        return accepted


# ==========================================
# 5. 三池合约元数据拉取、标准化与远月过滤
# ==========================================
def parse_derive_option_name(
    inst: str,
    currencies: List[str],
    exact_expiry_sec: Optional[int] = None,
) -> Optional[dict]:
    """
    解析 Derive v3 期权合约名，兼容 BTC/ETH/SOL/HYPE 及小数行权价 (如 'HYPE-20261225-35_5-P', 'SOL-20261225-150-C')。
    兼容可选的第 5 段 risk universe 后缀 (如 '...-C-2')。
    """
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
            expiry_dt = datetime.strptime(expiry_str, "%Y%m%d").replace(
                hour=8, minute=0, second=0, tzinfo=timezone.utc
            )
        strike = float(strike_str.replace("_", "."))
    except (ValueError, TypeError):
        return None

    return {
        "underlying": ccy,
        "expiry_ts": expiry_dt,
        "strike": strike,
        "option_type": opt_type,
        "quote_ccy": "USDC",
    }


def filter_instruments_by_dte(
    raw_meta: Dict[str, dict],
    max_dte_days: int = MAX_EXPIRY_DTE_DAYS,
    now_utc: Optional[datetime] = None,
) -> Tuple[Dict[str, dict], int]:
    """剔除已过期及 DTE > max_dte_days 的远月低流动性合约（max_dte_days <= 0 表示不限制）"""
    now = now_utc or datetime.now(timezone.utc)
    kept: Dict[str, dict] = {}
    dropped = 0
    for inst, info in raw_meta.items():
        dte_days = (info["expiry_ts"] - now).total_seconds() / 86400.0
        if dte_days <= 0 or (max_dte_days > 0 and dte_days > max_dte_days):
            dropped += 1
            continue
        kept[inst] = info
    return kept, dropped


def summarize_by_underlying(meta: Dict[str, dict]) -> str:
    counts: Dict[str, int] = defaultdict(int)
    for info in meta.values():
        counts[info["underlying"]] += 1
    if not counts:
        return "none"
    return ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))


async def fetch_derive_instruments(currencies: List[str]) -> Dict[str, dict]:
    """通过 WebSocket JSON-RPC 拉取 Derive v3 活跃期权列表（支持 BTC/ETH/SOL/HYPE）"""
    ws_url = "wss://api.derive.xyz/v3/ws"
    meta: Dict[str, dict] = {}

    async with websockets.connect(ws_url, open_timeout=10, close_timeout=5, max_size=None) as ws:
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "public/get_all_live_instruments",
            "params": {"instrument_type": "option"},
        }
        await ws.send(orjson.dumps(req).decode())

        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
            msg = orjson.loads(raw)
            if msg.get("id") != 1:
                continue
            if "error" in msg:
                raise RuntimeError(f"Derive RPC error: {msg['error']}")

            for item in msg.get("result", []):
                if isinstance(item, str):
                    inst = item
                    exact_exp = None
                else:
                    inst = item.get("instrument_name", "")
                    exact_exp = (item.get("option_details") or {}).get("expiry")
                parsed = parse_derive_option_name(inst, currencies, exact_expiry_sec=exact_exp)
                if parsed:
                    meta[inst] = parsed
            break

    return meta


async def fetch_deribit_like_instruments(
    session: aiohttp.ClientSession,
    currencies: List[str],
    usdc_linear: bool = False,
    base_url: str = "https://www.deribit.com/api/v2",
) -> Dict[str, dict]:
    """
    通用拉取 Deribit 或 Coinbase Global Derivatives (drb.coinbase.com) 活跃期权列表：
    - usdc_linear=False: 拉取币本位主盘期权 (仅传 BTC/ETH)
    - usdc_linear=True : 拉取 currency=USDC 线性期权，按 base_currency 过滤 (支持 BTC/ETH/SOL/HYPE)
    """
    meta: Dict[str, dict] = {}
    query_ccys = ["USDC"] if usdc_linear else currencies
    for ccy in query_ccys:
        url = f"{base_url}/public/get_instruments?currency={ccy}&kind=option&expired=false"
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status} from {url}")
            data = await resp.json(loads=orjson.loads)
            for item in data.get("result", []):
                inst = item["instrument_name"]
                base = (item.get("base_currency") or inst.split("_")[0].split("-")[0]).upper()
                if base not in currencies:
                    continue
                meta[inst] = {
                    "underlying": base,
                    "expiry_ts": datetime.fromtimestamp(item["expiration_timestamp"] / 1000, tz=timezone.utc),
                    "strike": float(item["strike"]),
                    "option_type": "C" if item["option_type"] == "call" else "P",
                    "quote_ccy": "USDC" if usdc_linear else base,
                }
    return meta


# ==========================================
# 6. 支持动态订阅失败重试的 WebSocket 分片 (P1-1)
# ==========================================
class JsonRpcShard:
    def __init__(
        self,
        shard_id: str,
        exchange: str,
        ws_url: str,
        sub_method: str,
        initial_channels: List[str],
        meta: Dict[str, dict],
        writer: ParquetBatchWriter,
        alerter: DiscordAlerter,
        handler: Callable[[dict, datetime, Dict[str, dict], ParquetBatchWriter, str], None],
    ):
        self.shard_id = shard_id
        self.exchange = exchange
        self.ws_url = ws_url
        self.sub_method = sub_method
        self.channels: List[str] = list(initial_channels)
        self.pending_channels: Set[str] = set(initial_channels)
        self.meta = meta
        self.writer = writer
        self.alerter = alerter
        self.handler = handler
        self._ws = None
        self._req_id = 1
        self._sub_lock = asyncio.Lock()

    async def add_channels(self, new_channels: List[str]):
        if not new_channels:
            return
        for ch in new_channels:
            if ch not in self.channels:
                self.channels.append(ch)
            self.pending_channels.add(ch)
        await self.flush_pending_subscriptions()

    async def flush_pending_subscriptions(self, max_attempts: int = 3):
        async with self._sub_lock:
            if not self.pending_channels or self._ws is None:
                return

            batch = sorted(self.pending_channels)
            delay = 1.0
            for attempt in range(1, max_attempts + 1):
                if self._ws is None:
                    return
                try:
                    await self._send_subscribe(self._ws, batch)
                    self.pending_channels.difference_update(batch)
                    if attempt > 1:
                        print(f"[{self.shard_id}] Subscribed {len(batch)} pending channels on attempt {attempt}.", flush=True)
                    return
                except Exception as e:
                    if attempt == max_attempts:
                        self.alerter.notify(
                            f"{self.shard_id}_sub_retry_fail",
                            f"{self.shard_id} failed to subscribe {len(batch)} channels after {max_attempts} attempts: {e}",
                        )
                    else:
                        await asyncio.sleep(delay)
                        delay *= 2.0

    async def _send_subscribe(self, ws, channels: List[str]):
        self._req_id += 1
        sub_msg = {
            "jsonrpc": "2.0",
            "id": self._req_id,
            "method": self.sub_method,
            "params": {"channels": channels},
        }
        await ws.send(orjson.dumps(sub_msg).decode())

    async def run(self):
        backoff = 1.0
        disconnected_since: Optional[float] = None
        alerted_disconnect = False

        while True:
            try:
                async with websockets.connect(
                    self.ws_url, ping_interval=20, ping_timeout=10, max_size=None
                ) as ws:
                    self._ws = ws
                    backoff = 1.0
                    if alerted_disconnect:
                        self.alerter.notify(
                            f"{self.shard_id}_recovered",
                            f"{self.shard_id} reconnected successfully.",
                        )
                    disconnected_since = None
                    alerted_disconnect = False

                    self.pending_channels = set(self.channels)
                    await self.flush_pending_subscriptions()

                    async for raw in ws:
                        recv_ts = datetime.now(timezone.utc)
                        msg = orjson.loads(raw)
                        if "error" in msg:
                            self.alerter.notify(
                                f"{self.shard_id}_rpc_err",
                                f"{self.shard_id} RPC error: {msg['error']}",
                            )
                            continue
                        self.handler(msg, recv_ts, self.meta, self.writer, self.exchange)

            except asyncio.CancelledError:
                self._ws = None
                break
            except Exception as e:
                self._ws = None
                now = time.monotonic()
                if disconnected_since is None:
                    disconnected_since = now
                elif now - disconnected_since >= 30.0 and not alerted_disconnect:
                    self.alerter.notify(
                        f"{self.shard_id}_down",
                        f"{self.shard_id} disconnected for over 30s! Last error: {e}",
                    )
                    alerted_disconnect = True

                print(f"[{self.shard_id}] WS error: {e}, reconnecting in {backoff}s...", flush=True)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)


class JsonRpcShardManager:
    def __init__(
        self,
        exchange: str,
        ws_url: str,
        sub_method: str,
        writer: ParquetBatchWriter,
        alerter: DiscordAlerter,
        handler: Callable,
        max_per_shard: int = MAX_CHANNELS_PER_SHARD,
        spawn_delay_sec: float = SHARD_SPAWN_DELAY_SEC,
    ):
        self.exchange = exchange
        self.ws_url = ws_url
        self.sub_method = sub_method
        self.writer = writer
        self.alerter = alerter
        self.handler = handler
        self.max_per_shard = max_per_shard
        self.spawn_delay_sec = spawn_delay_sec
        self.meta: Dict[str, dict] = {}
        self.subscribed_channels: Set[str] = set()
        self.shards: List[JsonRpcShard] = []
        self.tasks: List[asyncio.Task] = []

    async def sync_channels(self, new_meta: Dict[str, dict], channels: List[str]):
        self.meta.update(new_meta)

        for shard in self.shards:
            if shard.pending_channels:
                await shard.flush_pending_subscriptions()

        to_add = [c for c in channels if c not in self.subscribed_channels]
        if not to_add:
            return

        self.subscribed_channels.update(to_add)
        idx = 0

        for shard in self.shards:
            free_slots = self.max_per_shard - len(shard.channels)
            if free_slots > 0 and idx < len(to_add):
                batch = to_add[idx : idx + free_slots]
                await shard.add_channels(batch)
                idx += len(batch)

        while idx < len(to_add):
            batch = to_add[idx : idx + self.max_per_shard]
            shard_id = f"{self.exchange}-shard-{len(self.shards)}"
            shard = JsonRpcShard(
                shard_id=shard_id,
                exchange=self.exchange,
                ws_url=self.ws_url,
                sub_method=self.sub_method,
                initial_channels=batch,
                meta=self.meta,
                writer=self.writer,
                alerter=self.alerter,
                handler=self.handler,
            )
            self.shards.append(shard)
            self.tasks.append(asyncio.create_task(shard.run()))
            print(f"[MANAGER] Spawned {shard_id} with {len(batch)} channels.", flush=True)
            idx += len(batch)
            if idx < len(to_add) and self.spawn_delay_sec > 0:
                await asyncio.sleep(self.spawn_delay_sec)

    async def cancel_all(self):
        for t in self.tasks:
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


# ==========================================
# 7. 消息解析器 (启用 L2 与 Ticker 双重去重)
# ==========================================
def handle_deribit_like_msg(
    msg: dict, recv_ts: datetime, meta: Dict[str, dict], writer: ParquetBatchWriter, exchange: str
):
    params = msg.get("params")
    if not params:
        return
    channel = params.get("channel", "")
    data = params.get("data")

    if channel.startswith("book."):
        inst = data["instrument_name"]
        m = meta.get(inst)
        if not m:
            return
        bids, asks = data.get("bids", []), data.get("asks", [])
        writer.put_nowait("opt_orderbook_l2", {
            "recv_ts": recv_ts,
            "exchange_ts": datetime.fromtimestamp(data["timestamp"] / 1000, tz=timezone.utc),
            "exchange": exchange,
            **m,
            "instrument_name": inst,
            "seq_id": int(data.get("change_id", 0)),
            "bid_prices": [float(x[0]) for x in bids],
            "bid_sizes": [float(x[1]) for x in bids],
            "ask_prices": [float(x[0]) for x in asks],
            "ask_sizes": [float(x[1]) for x in asks],
        }, dedup_l2=True)

    elif channel.startswith("ticker."):
        inst = data["instrument_name"]
        m = meta.get(inst)
        if not m:
            return
        greeks = data.get("greeks", {})
        writer.put_nowait("opt_ticker", {
            "recv_ts": recv_ts,
            "exchange_ts": datetime.fromtimestamp(data["timestamp"] / 1000, tz=timezone.utc),
            "exchange": exchange,
            **m,
            "instrument_name": inst,
            "index_price": safe_float(data.get("index_price")),
            "underlying_price": safe_float(data.get("underlying_price")),
            "mark_price": safe_float(data.get("mark_price")),
            "best_bid": safe_float(data.get("best_bid_price")),
            "best_ask": safe_float(data.get("best_ask_price")),
            "mark_iv": safe_float(data.get("mark_iv")) / 100.0,
            "bid_iv": safe_float(data.get("bid_iv")) / 100.0,
            "ask_iv": safe_float(data.get("ask_iv")) / 100.0,
            "delta": safe_float(greeks.get("delta")),
            "gamma": safe_float(greeks.get("gamma")),
            "vega": safe_float(greeks.get("vega")),
            "theta": safe_float(greeks.get("theta")),
            "open_interest": safe_float(data.get("open_interest")),
            "min_price_band": math.nan,
            "max_price_band": math.nan,
        }, dedup_ticker=True)

    elif channel.startswith("trades."):
        for t in data:
            inst = t["instrument_name"]
            m = meta.get(inst)
            if not m:
                continue
            writer.put_nowait("opt_trades", {
                "recv_ts": recv_ts,
                "exchange_ts": datetime.fromtimestamp(t["timestamp"] / 1000, tz=timezone.utc),
                "exchange": exchange,
                **m,
                "instrument_name": inst,
                "trade_id": str(t["trade_id"]),
                "side": t["direction"],
                "price": safe_float(t["price"]),
                "size": safe_float(t["amount"]),
                "iv": safe_float(t.get("iv")) / 100.0,
                "index_price": safe_float(t.get("index_price")),
                "is_block_trade": 1 if t.get("block_trade_id") else 0,
            })


def handle_derive_msg(
    msg: dict, recv_ts: datetime, meta: Dict[str, dict], writer: ParquetBatchWriter, exchange: str
):
    params = msg.get("params")
    if not params:
        return
    channel = params.get("channel", "")
    data = params.get("data")

    if channel.startswith("orderbook."):
        inst = data["instrument_name"]
        m = meta.get(inst)
        if not m:
            return
        bids, asks = data.get("bids", []), data.get("asks", [])
        writer.put_nowait("opt_orderbook_l2", {
            "recv_ts": recv_ts,
            "exchange_ts": datetime.fromtimestamp(data["timestamp"] / 1000, tz=timezone.utc),
            "exchange": exchange,
            **m,
            "instrument_name": inst,
            "seq_id": int(data.get("publish_id", 0)),
            "bid_prices": [float(x[0]) for x in bids],
            "bid_sizes": [float(x[1]) for x in bids],
            "ask_prices": [float(x[0]) for x in asks],
            "ask_sizes": [float(x[1]) for x in asks],
        }, dedup_l2=True)

    elif channel.startswith("ticker_slim."):
        inst = channel.split(".")[1]
        m = meta.get(inst)
        if not m:
            return
        t_data = data.get("instrument_ticker", data)
        op = t_data.get("option_pricing") or {}
        writer.put_nowait("opt_ticker", {
            "recv_ts": recv_ts,
            "exchange_ts": datetime.fromtimestamp(data["timestamp"] / 1000, tz=timezone.utc),
            "exchange": exchange,
            **m,
            "instrument_name": inst,
            "index_price": safe_float(t_data.get("I")),
            "underlying_price": safe_float(op.get("f")),
            "mark_price": safe_float(t_data.get("M")),
            "best_bid": safe_float(t_data.get("b")),
            "best_ask": safe_float(t_data.get("a")),
            "mark_iv": safe_float(op.get("i")),
            "bid_iv": math.nan,
            "ask_iv": math.nan,
            "delta": safe_float(op.get("d")),
            "gamma": safe_float(op.get("g")),
            "vega": safe_float(op.get("v")),
            "theta": safe_float(op.get("t")),
            "open_interest": safe_float(t_data.get("open_interest")),
            "min_price_band": safe_float(t_data.get("minp")),
            "max_price_band": safe_float(t_data.get("maxp")),
        }, dedup_ticker=True)

    elif channel.startswith("trades."):
        for t in data:
            inst = t["instrument_name"]
            m = meta.get(inst)
            if not m:
                continue
            writer.put_nowait("opt_trades", {
                "recv_ts": recv_ts,
                "exchange_ts": datetime.fromtimestamp(t["timestamp"] / 1000, tz=timezone.utc),
                "exchange": exchange,
                **m,
                "instrument_name": inst,
                "trade_id": str(t["trade_id"]),
                "side": t["direction"],
                "price": safe_float(t["trade_price"]),
                "size": safe_float(t["trade_amount"]),
                "iv": math.nan,
                "index_price": safe_float(t.get("index_price")),
                "is_block_trade": 1 if t.get("quote_id") else 0,
            })


# ==========================================
# 8. 三池合约发现主循环与入口
# ==========================================
async def discovery_loop(
    deribit_mgr: JsonRpcShardManager,
    derive_mgr: JsonRpcShardManager,
    cb_mgr: JsonRpcShardManager,
    registry: InstrumentRegistry,
    alerter: DiscordAlerter,
    stop_event: asyncio.Event,
):
    async with aiohttp.ClientSession() as session:
        while not stop_event.is_set():
            # 1. Deribit (币本位主盘: 仅 BTC / ETH)
            try:
                raw_m = await fetch_deribit_like_instruments(
                    session,
                    COIN_MARGINED_CURRENCIES,
                    usdc_linear=False,
                    base_url="https://www.deribit.com/api/v2",
                )
                raw_m, dropped_far = filter_instruments_by_dte(raw_m)
                deribit_meta = registry.filter_and_register("deribit", raw_m)
                active_ccys = sorted({m["underlying"] for m in deribit_meta.values()})
                deribit_ch = [f"trades.option.{c}.100ms" for c in active_ccys]
                for inst in deribit_meta:
                    deribit_ch.append(f"book.{inst}.none.10.100ms")
                    deribit_ch.append(f"ticker.{inst}.100ms")
                await deribit_mgr.sync_channels(deribit_meta, deribit_ch)
                print(
                    f"[DISCOVERY] Deribit (coin-margined): {len(deribit_meta)} options "
                    f"[{summarize_by_underlying(deribit_meta)}] (filtered_dte={dropped_far})",
                    flush=True,
                )
            except Exception as e:
                alerter.notify("deribit_discovery_error", f"Deribit discovery failed: {e}")

            # 2. Derive v3 (USDC: BTC / ETH / SOL / HYPE)
            try:
                raw_m = await fetch_derive_instruments(USDC_CURRENCIES)
                raw_m, dropped_far = filter_instruments_by_dte(raw_m)
                derive_meta = registry.filter_and_register("derive", raw_m)
                active_ccys = sorted({m["underlying"] for m in derive_meta.values()})
                derive_ch = [f"trades.option.{c}" for c in active_ccys]
                for inst in derive_meta:
                    # group=1 为 1x 最小 tick 精度 (非 $1), depth=10; 对 BTC/ETH/SOL/HYPE 均适用
                    derive_ch.append(f"orderbook.{inst}.1.10")
                    derive_ch.append(f"ticker_slim.{inst}.1000")
                await derive_mgr.sync_channels(derive_meta, derive_ch)
                print(
                    f"[DISCOVERY] Derive (USDC): {len(derive_meta)} options "
                    f"[{summarize_by_underlying(derive_meta)}] (filtered_dte={dropped_far})",
                    flush=True,
                )
            except Exception as e:
                alerter.notify("derive_discovery_error", f"Derive discovery failed: {e}")

            # 3. Coinbase Global Derivatives / Deribit 统一 USDC 线性期权池 (BTC / ETH / SOL / HYPE)
            try:
                raw_m = await fetch_deribit_like_instruments(
                    session,
                    USDC_CURRENCIES,
                    usdc_linear=True,
                    base_url="https://drb.coinbase.com/api/v2",
                )
                raw_m, dropped_far = filter_instruments_by_dte(raw_m)
                cb_meta = registry.filter_and_register("coinbase_usdc", raw_m)
                cb_ch = ["trades.option.USDC.100ms"] if cb_meta else []
                for inst in cb_meta:
                    cb_ch.append(f"book.{inst}.none.10.100ms")
                    cb_ch.append(f"ticker.{inst}.100ms")
                await cb_mgr.sync_channels(cb_meta, cb_ch)
                print(
                    f"[DISCOVERY] Coinbase-USDC (drb): {len(cb_meta)} options "
                    f"[{summarize_by_underlying(cb_meta)}] (filtered_dte={dropped_far})",
                    flush=True,
                )
            except Exception as e:
                alerter.notify("coinbase_discovery_error", f"Coinbase-USDC discovery failed: {e}")

            try:
                await asyncio.wait_for(stop_event.wait(), timeout=DISCOVERY_INTERVAL_SEC)
            except asyncio.TimeoutError:
                pass


async def main():
    print(
        f"[INIT] Options Recorder starting | DATA_DIR={DATA_DIR} | "
        f"COIN_CCYS={COIN_MARGINED_CURRENCIES} | USDC_CCYS={USDC_CURRENCIES} | "
        f"MAX_DTE={MAX_EXPIRY_DTE_DAYS}d | TICKER_HB={TICKER_HEARTBEAT_SEC}s | "
        f"TRADES_FLUSH={TRADES_FLUSH_INTERVAL_SEC}s",
        flush=True,
    )
    alerter = DiscordAlerter(DISCORD_WEBHOOK_URL, cooldown_sec=60.0)
    registry = InstrumentRegistry(alerter=alerter)
    writer = ParquetBatchWriter(
        alerter=alerter,
        base_dir=DATA_DIR,
        flush_rows=50_000,
        flush_interval=60.0,
        table_flush_intervals=TABLE_FLUSH_INTERVALS,
        ticker_heartbeat_sec=TICKER_HEARTBEAT_SEC,
        ticker_min_interval_sec=TICKER_MIN_INTERVAL_SEC,
    )

    deribit_mgr = JsonRpcShardManager(
        exchange="deribit",
        ws_url="wss://www.deribit.com/ws/api/v2",
        sub_method="public/subscribe",
        writer=writer,
        alerter=alerter,
        handler=handle_deribit_like_msg,
    )
    derive_mgr = JsonRpcShardManager(
        exchange="derive",
        ws_url="wss://api.derive.xyz/v3/ws",
        sub_method="subscribe",
        writer=writer,
        alerter=alerter,
        handler=handle_derive_msg,
    )
    cb_mgr = JsonRpcShardManager(
        exchange="coinbase_usdc",
        ws_url="wss://streams.drb.coinbase.com/ws/api/v2",
        sub_method="public/subscribe",
        writer=writer,
        alerter=alerter,
        handler=handle_deribit_like_msg,
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    writer_task = asyncio.create_task(writer.run())
    disc_task = asyncio.create_task(
        discovery_loop(deribit_mgr, derive_mgr, cb_mgr, registry, alerter, stop_event)
    )

    try:
        await stop_event.wait()
    except KeyboardInterrupt:
        stop_event.set()

    print("\n[SHUTDOWN] Stopping discovery, shards, and flushing buffers...", flush=True)
    disc_task.cancel()
    await asyncio.gather(disc_task, return_exceptions=True)
    await deribit_mgr.cancel_all()
    await derive_mgr.cancel_all()
    await cb_mgr.cancel_all()

    writer.stop()
    await writer_task
    await writer.flush_all()
    print("[SHUTDOWN] All buffers flushed. Exit cleanly.", flush=True)


if __name__ == "__main__":
    try:
        import uvloop
        uvloop.install()
    except ImportError:
        pass
    asyncio.run(main())