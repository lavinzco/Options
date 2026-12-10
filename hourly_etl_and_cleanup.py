#!/usr/bin/env python3
"""
12GB RAM / 200GB Disk 专用增量物化与安全清理：
- P0-1: 严格要求整日 24/24 小时完整汇总并通过 DuckDB 校验后，才允许删除该日原始数据
- P0-3: 统一 DATA_DIR 绝对路径
- P0-4: 正确处理 IEEE 754 NaN (isnan / isfinite)，不误杀有效报价行
- P1-3: 记录每小时 success / failed / empty 状态至 _etl_status.jsonl 与 _etl_state.json
"""
import argparse
import fcntl
import json
import os
import shutil
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import duckdb

# ==========================================
# 全局配置与统一绝对路径 (P0-3)
# ==========================================
DATA_DIR: Path = Path(os.getenv("DATA_DIR", "/root/data")).expanduser().resolve()
DISCORD_WEBHOOK_URL: str = os.getenv("DISCORD_WEBHOOK_URL", "")
LOCK_FILE: str = "/tmp/options_hourly_etl.lock"

DUCKDB_MEMORY_LIMIT: str = "3GB"
DUCKDB_THREADS: int = 2

RAW_RETENTION_DAYS: int = 7
EMERGENCY_RETENTION_DAYS: int = 2
DISK_WARN_PCT: float = 75.0
ALL_HOURS_24: List[str] = [f"{h:02d}" for h in range(24)]


def notify_discord(message: str):
    print(f"[NOTIFY] {message}", flush=True)
    if not DISCORD_WEBHOOK_URL:
        return
    try:
        req = urllib.request.Request(
            DISCORD_WEBHOOK_URL,
            data=json.dumps({"content": f"**[Options ETL]** {message}"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "OptionsETL/1.1"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5):
            pass
    except Exception as e:
        print(f"[NOTIFY ERROR] {e}", flush=True)


def init_duckdb() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}';")
    con.execute(f"SET threads = {DUCKDB_THREADS};")
    con.execute("SET preserve_insertion_order = false;")
    return con


# ==========================================
# P1-3: 逐小时 ETL 状态持久化账本
# ==========================================
class EtlStateStore:
    def __init__(self, data_dir: Path):
        self.rollup_root = data_dir / "rollup_1m"
        self.state_file = self.rollup_root / "_etl_state.json"
        self.log_file = self.rollup_root / "_etl_status.jsonl"
        self.state: Dict[str, dict] = self._load()

    def _load(self) -> Dict[str, dict]:
        if not self.state_file.exists():
            return {"hours": {}}
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("hours"), dict):
                return data
        except Exception:
            pass
        return {"hours": {}}

    def record(
        self,
        dt_str: str,
        hr_str: str,
        status: str,
        rows: int = 0,
        size_bytes: int = 0,
        duration_sec: float = 0.0,
        error: Optional[str] = None,
    ):
        self.rollup_root.mkdir(parents=True, exist_ok=True)
        entry = {
            "dt": dt_str,
            "hr": hr_str,
            "status": status,  # "success" | "failed" | "empty"
            "rows": rows,
            "size_bytes": size_bytes,
            "duration_sec": round(duration_sec, 3),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "error": error,
        }
        key = f"{dt_str}/{hr_str}"
        self.state["hours"][key] = entry

        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        tmp_state = self.state_file.with_suffix(".json.tmp")
        tmp_state.write_text(json.dumps(self.state, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_state, self.state_file)

    def get_hour_status(self, dt_str: str, hr_str: str) -> Optional[dict]:
        return self.state["hours"].get(f"{dt_str}/{hr_str}")


def discover_completed_hours(data_dir: Path, lookback_hours: int) -> List[Tuple[str, str]]:
    """扫描过去 lookback_hours 内所有已结束的 UTC (dt, hr) 分区，排除当前正在写入的小时"""
    now_utc = datetime.now(timezone.utc)
    current_hour_floor = now_utc.replace(minute=0, second=0, microsecond=0)
    earliest = current_hour_floor - timedelta(hours=lookback_hours)

    hours: Set[Tuple[str, str]] = set()
    for tbl in ("opt_ticker", "opt_orderbook_l2"):
        tbl_dir = data_dir / tbl
        if not tbl_dir.exists():
            continue
        for dt_dir in tbl_dir.glob("exchange=*/underlying=*/dt=*"):
            dt_str = dt_dir.name.split("=", 1)[-1]
            for hr_dir in dt_dir.glob("hr=*"):
                hr_str = hr_dir.name.split("=", 1)[-1]
                try:
                    slot_dt = datetime.strptime(f"{dt_str} {hr_str}", "%Y-%m-%d %H").replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
                if earliest <= slot_dt < current_hour_floor:
                    hours.add((dt_str, hr_str))

    return sorted(hours)


def collect_parquet_files(data_dir: Path, table: str, dt_str: str, hr_str: str) -> List[str]:
    base = data_dir / table
    if not base.exists():
        return []
    return sorted(str(p) for p in base.glob(f"exchange=*/underlying=*/dt={dt_str}/hr={hr_str}/*.parquet"))


def _clean_f32(col: str) -> str:
    """P0-4: 将 IEEE 754 NaN / Inf 安全归一化为 SQL NULL，防止聚合污染"""
    return f"CASE WHEN {col} IS NULL OR isnan({col}) OR NOT isfinite({col}) THEN NULL ELSE CAST({col} AS FLOAT) END"


def materialize_hour(
    con: duckdb.DuckDBPyConnection,
    data_dir: Path,
    state_store: EtlStateStore,
    dt_str: str,
    hr_str: str,
    force: bool = False,
) -> str:
    """
    聚合单个小时分区，返回状态: 'skipped' | 'empty' | 'success' | 'failed'
    """
    out_dir = data_dir / "rollup_1m" / f"dt={dt_str}"
    out_file = out_dir / f"hr={hr_str}.parquet"
    tmp_file = out_dir / f"hr={hr_str}.parquet.tmp"

    prev = state_store.get_hour_status(dt_str, hr_str)
    if out_file.exists() and out_file.stat().st_size > 0 and not force:
        if prev and prev.get("status") == "success":
            return "skipped"

    t0 = time.monotonic()
    ticker_files = collect_parquet_files(data_dir, "opt_ticker", dt_str, hr_str)
    book_files = collect_parquet_files(data_dir, "opt_orderbook_l2", dt_str, hr_str)

    if not ticker_files and not book_files:
        state_store.record(dt_str, hr_str, status="empty", duration_sec=time.monotonic() - t0)
        return "empty"

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        if tmp_file.exists():
            tmp_file.unlink()

        if ticker_files:
            # P0-4: 显式放行 mark_iv IS NULL OR isnan(mark_iv)，避免因缺 mark_iv 误删有效盘口行
            tk_sql = f"""
            SELECT
                time_bucket(INTERVAL '1 minute', recv_ts) AS ts_1m,
                exchange,
                underlying,
                expiry_ts,
                strike,
                option_type,
                any_value(instrument_name) AS instrument_name,
                any_value(quote_ccy) AS quote_ccy,
                {_clean_f32("arg_max(index_price, recv_ts)")} AS index_price,
                {_clean_f32("arg_max(underlying_price, recv_ts)")} AS underlying_price,
                {_clean_f32("arg_max(mark_price, recv_ts)")} AS mark_price,
                {_clean_f32("arg_max(best_bid, recv_ts)")} AS tk_best_bid,
                {_clean_f32("arg_max(best_ask, recv_ts)")} AS tk_best_ask,
                {_clean_f32("arg_max(mark_iv, recv_ts)")} AS mark_iv,
                {_clean_f32("arg_max(bid_iv, recv_ts)")} AS bid_iv,
                {_clean_f32("arg_max(ask_iv, recv_ts)")} AS ask_iv,
                {_clean_f32("arg_max(delta, recv_ts)")} AS delta,
                {_clean_f32("arg_max(gamma, recv_ts)")} AS gamma,
                {_clean_f32("arg_max(vega, recv_ts)")} AS vega,
                {_clean_f32("arg_max(theta, recv_ts)")} AS theta,
                {_clean_f32("arg_max(open_interest, recv_ts)")} AS open_interest,
                {_clean_f32("arg_max(min_price_band, recv_ts)")} AS min_price_band,
                {_clean_f32("arg_max(max_price_band, recv_ts)")} AS max_price_band
            FROM read_parquet({ticker_files})
            WHERE mark_iv IS NULL
               OR isnan(mark_iv)
               OR (isfinite(mark_iv) AND mark_iv > 0.01 AND mark_iv < 8.0)
            GROUP BY 1, 2, 3, 4, 5, 6
            """
        else:
            tk_sql = """
            SELECT
                TIMESTAMPTZ '1970-01-01 00:00:00+00' AS ts_1m, '' AS exchange, '' AS underlying,
                TIMESTAMPTZ '1970-01-01 00:00:00+00' AS expiry_ts, 0.0 AS strike, '' AS option_type,
                '' AS instrument_name, '' AS quote_ccy,
                CAST(NULL AS FLOAT) AS index_price, CAST(NULL AS FLOAT) AS underlying_price,
                CAST(NULL AS FLOAT) AS mark_price, CAST(NULL AS FLOAT) AS tk_best_bid,
                CAST(NULL AS FLOAT) AS tk_best_ask, CAST(NULL AS FLOAT) AS mark_iv,
                CAST(NULL AS FLOAT) AS bid_iv, CAST(NULL AS FLOAT) AS ask_iv,
                CAST(NULL AS FLOAT) AS delta, CAST(NULL AS FLOAT) AS gamma,
                CAST(NULL AS FLOAT) AS vega, CAST(NULL AS FLOAT) AS theta,
                CAST(NULL AS FLOAT) AS open_interest, CAST(NULL AS FLOAT) AS min_price_band,
                CAST(NULL AS FLOAT) AS max_price_band
            WHERE FALSE
            """

        if book_files:
            bk_sql = f"""
            SELECT
                time_bucket(INTERVAL '1 minute', recv_ts) AS ts_1m,
                exchange,
                underlying,
                expiry_ts,
                strike,
                option_type,
                any_value(instrument_name) AS instrument_name,
                any_value(quote_ccy) AS quote_ccy,
                {_clean_f32("arg_max(bid_prices[1], recv_ts)")} AS l2_bid1_px,
                {_clean_f32("arg_max(bid_sizes[1], recv_ts)")}  AS l2_bid1_sz,
                {_clean_f32("arg_max(ask_prices[1], recv_ts)")} AS l2_ask1_px,
                {_clean_f32("arg_max(ask_sizes[1], recv_ts)")}  AS l2_ask1_sz,
                {_clean_f32("arg_max(list_sum(bid_sizes[1:3]), recv_ts)")} AS l2_bid_top3_sz,
                {_clean_f32("arg_max(list_sum(ask_sizes[1:3]), recv_ts)")} AS l2_ask_top3_sz,
                CAST(count(*) AS INTEGER) AS l2_updates_1m
            FROM read_parquet({book_files})
            WHERE len(bid_prices) > 0 OR len(ask_prices) > 0
            GROUP BY 1, 2, 3, 4, 5, 6
            """
        else:
            bk_sql = """
            SELECT
                TIMESTAMPTZ '1970-01-01 00:00:00+00' AS ts_1m, '' AS exchange, '' AS underlying,
                TIMESTAMPTZ '1970-01-01 00:00:00+00' AS expiry_ts, 0.0 AS strike, '' AS option_type,
                '' AS instrument_name, '' AS quote_ccy,
                CAST(NULL AS FLOAT) AS l2_bid1_px, CAST(NULL AS FLOAT) AS l2_bid1_sz,
                CAST(NULL AS FLOAT) AS l2_ask1_px, CAST(NULL AS FLOAT) AS l2_ask1_sz,
                CAST(NULL AS FLOAT) AS l2_bid_top3_sz, CAST(NULL AS FLOAT) AS l2_ask_top3_sz,
                CAST(0 AS INTEGER) AS l2_updates_1m
            WHERE FALSE
            """

        query = f"""
        COPY (
            WITH tk AS ({tk_sql}),
                 bk AS ({bk_sql})
            SELECT
                COALESCE(tk.ts_1m, bk.ts_1m) AS ts_1m,
                COALESCE(tk.exchange, bk.exchange) AS exchange,
                COALESCE(tk.underlying, bk.underlying) AS underlying,
                COALESCE(tk.expiry_ts, bk.expiry_ts) AS expiry_ts,
                COALESCE(tk.strike, bk.strike) AS strike,
                COALESCE(tk.option_type, bk.option_type) AS option_type,
                COALESCE(tk.instrument_name, bk.instrument_name) AS instrument_name,
                COALESCE(tk.quote_ccy, bk.quote_ccy) AS quote_ccy,
                tk.index_price,
                tk.underlying_price,
                tk.mark_price,
                COALESCE(bk.l2_bid1_px, tk.tk_best_bid) AS best_bid,
                COALESCE(bk.l2_ask1_px, tk.tk_best_ask) AS best_ask,
                bk.l2_bid1_sz,
                bk.l2_ask1_sz,
                bk.l2_bid_top3_sz,
                bk.l2_ask_top3_sz,
                bk.l2_updates_1m,
                tk.mark_iv,
                tk.bid_iv,
                tk.ask_iv,
                tk.delta,
                tk.gamma,
                tk.vega,
                tk.theta,
                tk.open_interest,
                tk.min_price_band,
                tk.max_price_band
            FROM tk
            FULL OUTER JOIN bk
              ON tk.ts_1m = bk.ts_1m
             AND tk.exchange = bk.exchange
             AND tk.underlying = bk.underlying
             AND tk.expiry_ts = bk.expiry_ts
             AND tk.strike = bk.strike
             AND tk.option_type = bk.option_type
            ORDER BY exchange, underlying, expiry_ts, strike, option_type, ts_1m
        ) TO '{tmp_file}' (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 3);
        """

        con.execute(query)
        os.replace(tmp_file, out_file)

        # 校验产物可读且非空
        row_count = int(con.execute(f"SELECT count(*) FROM read_parquet('{out_file}')").fetchone()[0])
        size_bytes = out_file.stat().st_size
        dur = time.monotonic() - t0
        state_store.record(dt_str, hr_str, status="success", rows=row_count, size_bytes=size_bytes, duration_sec=dur)
        print(f"[ROLLUP] dt={dt_str} hr={hr_str} -> rows={row_count}, {size_bytes / (1024 * 1024):.2f} MB ({dur:.1f}s)", flush=True)
        return "success"

    except Exception as e:
        if tmp_file.exists():
            tmp_file.unlink(missing_ok=True)
        dur = time.monotonic() - t0
        state_store.record(dt_str, hr_str, status="failed", duration_sec=dur, error=str(e))
        raise


# ==========================================
# P0-1: 整日 24/24 完整汇总校验后才能删除
# ==========================================
def is_day_complete_and_verified(
    con: duckdb.DuckDBPyConnection,
    data_dir: Path,
    state_store: EtlStateStore,
    dt_str: str,
) -> Tuple[bool, str]:
    """
    严格验证整日 (00..23 共 24 小时) 全部完成汇总且产物完整可读。
    任何一个小时缺失、状态非 success 或文件损坏，均返回 (False, 原因)。
    """
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if dt_str >= today_utc:
        return False, f"dt={dt_str} is current or future UTC date"

    rollup_dt_dir = data_dir / "rollup_1m" / f"dt={dt_str}"
    if not rollup_dt_dir.exists():
        return False, f"rollup directory missing for dt={dt_str}"

    # 1. 核对全部 24 小时 (00..23) 的状态账本与物理文件
    for hr in ALL_HOURS_24:
        st = state_store.get_hour_status(dt_str, hr)
        if not st or st.get("status") != "success":
            actual_st = st.get("status") if st else "missing_state"
            return False, f"dt={dt_str} hr={hr} status is '{actual_st}' (requires all 24h 'success')"

        p = rollup_dt_dir / f"hr={hr}.parquet"
        if not p.exists() or p.stat().st_size == 0:
            return False, f"dt={dt_str} hr={hr} rollup parquet missing or 0 bytes"

    # 2. 用 DuckDB 批量校验 24 个rollup 文件均可正常解析且总行数 > 0
    try:
        files_24 = [str(rollup_dt_dir / f"hr={hr}.parquet") for hr in ALL_HOURS_24]
        total_rows = int(con.execute(f"SELECT count(*) FROM read_parquet({files_24})").fetchone()[0])
        if total_rows <= 0:
            return False, f"dt={dt_str} rollup files contain 0 total rows"
    except Exception as e:
        return False, f"dt={dt_str} DuckDB verification failed: {e}"

    return True, f"verified all 24/24 hours ({total_rows} rows)"


def cleanup_old_raw_partitions(
    con: duckdb.DuckDBPyConnection,
    data_dir: Path,
    state_store: EtlStateStore,
    keep_days: int,
    dry_run: bool = False,
) -> Tuple[int, float]:
    """仅当整日 24/24 小时通过 is_day_complete_and_verified 后，才清理超过 keep_days 的原始文件"""
    cutoff_dt = (datetime.now(timezone.utc) - timedelta(days=keep_days)).strftime("%Y-%m-%d")
    candidate_dts: Set[str] = set()

    for tbl in ("opt_orderbook_l2", "opt_ticker"):
        tbl_dir = data_dir / tbl
        if not tbl_dir.exists():
            continue
        for dt_dir in tbl_dir.glob("exchange=*/underlying=*/dt=*"):
            dt_str = dt_dir.name.split("=", 1)[-1]
            if dt_str < cutoff_dt:
                candidate_dts.add(dt_str)

    deleted_files = 0
    freed_bytes = 0

    for dt_str in sorted(candidate_dts):
        ok, reason = is_day_complete_and_verified(con, data_dir, state_store, dt_str)
        if not ok:
            print(f"[CLEANUP SKIP] dt={dt_str}: {reason}", flush=True)
            continue

        print(f"[CLEANUP ELIGIBLE] dt={dt_str}: {reason} (dry_run={dry_run})", flush=True)
        for tbl in ("opt_orderbook_l2", "opt_ticker"):
            tbl_dir = data_dir / tbl
            if not tbl_dir.exists():
                continue
            for dt_dir in sorted(tbl_dir.glob(f"exchange=*/underlying=*/dt={dt_str}")):
                for f in dt_dir.rglob("*.parquet"):
                    try:
                        sz = f.stat().st_size
                        if not dry_run:
                            f.unlink()
                        freed_bytes += sz
                        deleted_files += 1
                    except OSError:
                        pass
                if not dry_run:
                    shutil.rmtree(dt_dir, ignore_errors=True)

    return deleted_files, freed_bytes / (1024 ** 3)


def check_disk_usage(data_dir: Path) -> Tuple[float, float, float]:
    data_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(data_dir)
    used_gb = usage.used / (1024 ** 3)
    total_gb = usage.total / (1024 ** 3)
    used_pct = (usage.used / usage.total) * 100.0
    return used_gb, total_gb, used_pct


def main():
    parser = argparse.ArgumentParser(description="Hourly Parquet Rollup & Safe Whole-Day Cleanup")
    parser.add_argument("--lookback-hours", type=int, default=72, help="扫描最近多少小时的未物化分区")
    parser.add_argument("--keep-days", type=int, default=RAW_RETENTION_DAYS, help="原始高频数据保留天数")
    parser.add_argument("--enable-cleanup", action="store_true", help="显式启用过期原始分区删除（默认关闭）")
    parser.add_argument("--dry-run", action="store_true", help="仅模拟清理校验，不实际删除文件")
    parser.add_argument("--force", action="store_true", help="强制重算已存在的 rollup_1m 分区")
    args = parser.parse_args()

    try:
        os.nice(15)
    except OSError:
        pass

    lock_fd = open(LOCK_FILE, "w")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("[SKIP] Another ETL instance is already running.", flush=True)
        sys.exit(0)

    try:
        print(f"[INIT] ETL running with DATA_DIR={DATA_DIR}, enable_cleanup={args.enable_cleanup}", flush=True)
        con = init_duckdb()
        state_store = EtlStateStore(DATA_DIR)

        hours = discover_completed_hours(DATA_DIR, args.lookback_hours)
        built_count = 0
        failed_count = 0
        for dt_str, hr_str in hours:
            try:
                res = materialize_hour(con, DATA_DIR, state_store, dt_str, hr_str, force=args.force)
                if res == "success":
                    built_count += 1
            except Exception as e:
                failed_count += 1
                notify_discord(f"Failed to materialize dt={dt_str} hr={hr_str}: {e}")

        del_files = 0
        freed_gb = 0.0
        if args.enable_cleanup:
            del_files, freed_gb = cleanup_old_raw_partitions(
                con, DATA_DIR, state_store, args.keep_days, dry_run=args.dry_run
            )

        used_gb, total_gb, used_pct = check_disk_usage(DATA_DIR)
        if used_pct >= DISK_WARN_PCT:
            if args.enable_cleanup:
                em_files, em_gb = cleanup_old_raw_partitions(
                    con, DATA_DIR, state_store, EMERGENCY_RETENTION_DAYS, dry_run=args.dry_run
                )
                del_files += em_files
                freed_gb += em_gb
                used_gb, total_gb, used_pct = check_disk_usage(DATA_DIR)
            notify_discord(
                f"Disk watermark triggered ({used_pct:.1f}% >= {DISK_WARN_PCT}%)! "
                f"Pruned {del_files} verified files ({freed_gb:.2f} GB). Current: {used_gb:.1f}/{total_gb:.1f} GB."
            )

        print(
            f"[DONE] built={built_count}h | failed={failed_count}h | pruned_files={del_files} ({freed_gb:.2f} GB) | "
            f"disk={used_gb:.1f}/{total_gb:.1f} GB ({used_pct:.1f}%)",
            flush=True,
        )
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()


if __name__ == "__main__":
    main()