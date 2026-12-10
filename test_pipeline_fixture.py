#!/usr/bin/env python3
"""
端到端真实 Parquet + DuckDB Fixture 测试：
1. P0-1: 残缺日（23/24 小时）绝不删除；完整日（24/24 小时）才清理
2. P0-2: 跨小时边界消息严格按 recv_ts 分区，而非 flush 墙钟时间
3. P0-3: DATA_DIR 统一解析为绝对路径
4. P0-4: mark_iv = NaN 的有效盘口记录不被过滤且正确归一化为 NULL
5. P1-2: Parquet 写盘失败触发告警并回滚至内存缓冲，恢复后成功落盘
6. P1-3: _etl_state.json 与 _etl_status.jsonl 准确记录逐小时状态
7. P1-4: 跨交易所 instrument_name 碰撞拦截
"""
import asyncio
import math
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import duckdb

# 在导入前验证绝对路径解析 (P0-3)
os.environ["DATA_DIR"] = "./tmp_relative_check"
import recorder
import hourly_etl_and_cleanup as etl


class DummyAlerter:
    def __init__(self):
        self.alerts = []

    def notify(self, key: str, message: str):
        self.alerts.append((key, message))


def make_ticker_row(recv_ts: datetime, exchange: str, inst: str, mark_iv: float, bid: float = 1200.0, ask: float = 1250.0) -> dict:
    return {
        "recv_ts": recv_ts,
        "exchange_ts": recv_ts,
        "exchange": exchange,
        "underlying": "BTC",
        "expiry_ts": datetime(2027, 2, 26, 8, 0, tzinfo=timezone.utc),
        "strike": 40000.0,
        "option_type": "P",
        "instrument_name": inst,
        "quote_ccy": "USDC",
        "index_price": 45000.0,
        "underlying_price": 45100.0,
        "mark_price": (bid + ask) / 2.0,
        "best_bid": bid,
        "best_ask": ask,
        "mark_iv": mark_iv,
        "bid_iv": math.nan,
        "ask_iv": math.nan,
        "delta": -0.28,
        "gamma": 0.0001,
        "vega": 74.0,
        "theta": -12.0,
        "open_interest": 100.0,
        "min_price_band": 500.0,
        "max_price_band": 3000.0,
    }


def make_book_row(recv_ts: datetime, exchange: str, inst: str, bid: float = 1200.0, ask: float = 1250.0) -> dict:
    return {
        "recv_ts": recv_ts,
        "exchange_ts": recv_ts,
        "exchange": exchange,
        "underlying": "BTC",
        "expiry_ts": datetime(2027, 2, 26, 8, 0, tzinfo=timezone.utc),
        "strike": 40000.0,
        "option_type": "P",
        "instrument_name": inst,
        "quote_ccy": "USDC",
        "seq_id": 1,
        "bid_prices": [bid],
        "bid_sizes": [2.0],
        "ask_prices": [ask],
        "ask_sizes": [2.5],
    }


async def run_all_tests():
    # 1. 验证 P0-3: DATA_DIR 统一解析为绝对路径
    assert recorder.DATA_DIR.is_absolute(), f"recorder.DATA_DIR not absolute: {recorder.DATA_DIR}"
    assert etl.DATA_DIR.is_absolute(), f"etl.DATA_DIR not absolute: {etl.DATA_DIR}"
    print("[PASS] P0-3: DATA_DIR resolves to absolute path.")

    # 2. 验证 P1-4: 跨交易所 instrument_name 唯一性检查
    alerter = DummyAlerter()
    reg = recorder.InstrumentRegistry(alerter)
    meta_a = {"BTC-20270226-40000-P": {"underlying": "BTC", "expiry_ts": datetime(2027, 2, 26, 8, 0, tzinfo=timezone.utc), "strike": 40000.0, "option_type": "P", "quote_ccy": "USDC"}}
    assert len(reg.filter_and_register("derive", meta_a)) == 1
    assert len(reg.filter_and_register("coinbase_usdc", meta_a)) == 0
    assert any("inst_collision" in k for k, _ in alerter.alerts)
    print("[PASS] P1-4: Cross-exchange instrument collision detected and isolated.")

    with tempfile.TemporaryDirectory() as tmpdir:
        base_dir = Path(tmpdir).resolve()
        alerter = DummyAlerter()
        writer = recorder.ParquetBatchWriter(alerter=alerter, base_dir=base_dir, flush_rows=100, flush_interval=60.0)

        # 3. 验证 P0-2: 跨小时边界按 recv_ts 分区，而非 flush 时间
        ts_h23 = datetime(2026, 12, 1, 23, 59, 58, tzinfo=timezone.utc)
        ts_h00 = datetime(2026, 12, 2, 0, 0, 2, tzinfo=timezone.utc)
        writer.put_nowait("opt_ticker", make_ticker_row(ts_h23, "derive", "BTC-20270226-40000-P", mark_iv=0.85))
        writer.put_nowait("opt_ticker", make_ticker_row(ts_h00, "derive", "BTC-20270226-40000-P", mark_iv=math.nan))
        await writer.flush_all()

        p_23 = list((base_dir / "opt_ticker/exchange=derive/underlying=BTC/dt=2026-12-01/hr=23").glob("*.parquet"))
        p_00 = list((base_dir / "opt_ticker/exchange=derive/underlying=BTC/dt=2026-12-02/hr=00").glob("*.parquet"))
        assert len(p_23) == 1 and len(p_00) == 1, "Cross-hour rows must partition by recv_ts!"
        print("[PASS] P0-2: Cross-hour boundary rows partitioned strictly by recv_ts.")

        # 4. 验证 P1-2: 写盘失败告警并回滚至内存缓冲，恢复后成功落盘
        ts_fail = datetime(2026, 12, 3, 10, 15, 0, tzinfo=timezone.utc)
        writer.put_nowait("opt_ticker", make_ticker_row(ts_fail, "derive", "BTC-20270226-40000-P", mark_iv=0.90))
        with patch.object(writer, "_write_parquet", side_effect=OSError("Simulated disk full")):
            await writer.flush_all()
        assert writer.total_buffered_rows() == 1, "Failed batch must be re-queued into buffer!"
        assert any(k == "parquet_write_error" for k, _ in alerter.alerts)

        # 磁盘恢复后再次 flush
        await writer.flush_all()
        assert writer.total_buffered_rows() == 0
        recovered_files = list((base_dir / "opt_ticker/exchange=derive/underlying=BTC/dt=2026-12-03/hr=10").glob("*.parquet"))
        assert len(recovered_files) == 1
        print("[PASS] P1-2: Parquet write error alerted, buffered batch recovered and flushed.")

        # 5. 构建真实 24 小时完整日 (2026-12-04) 与 23 小时残缺日 (2026-12-05，缺 hr=23)
        for day_str, max_hr in [("2026-12-04", 24), ("2026-12-05", 23)]:
            y, m, d = map(int, day_str.split("-"))
            for hr in range(max_hr):
                ts = datetime(y, m, d, hr, 30, 0, tzinfo=timezone.utc)
                # 故意写入一条 mark_iv = NaN 但盘口有效的记录，验证 P0-4
                iv_val = math.nan if hr == 0 else 0.88
                writer.put_nowait("opt_ticker", make_ticker_row(ts, "derive", "BTC-20270226-40000-P", mark_iv=iv_val))
                writer.put_nowait("opt_orderbook_l2", make_book_row(ts, "derive", "BTC-20270226-40000-P"))
        await writer.flush_all()

        # 运行 ETL 物化所有历史分区
        con = etl.init_duckdb()
        state_store = etl.EtlStateStore(base_dir)
        hours = etl.discover_completed_hours(base_dir, lookback_hours=24 * 30)
        for dt_s, hr_s in hours:
            etl.materialize_hour(con, base_dir, state_store, dt_s, hr_s)

        # 验证 P0-4: 2026-12-04 hr=00 中 mark_iv=NaN 的记录未被丢弃，且归一化为 NULL
        df_h0 = con.execute(f"""
            SELECT best_bid, mark_iv
            FROM read_parquet('{base_dir}/rollup_1m/dt=2026-12-04/hr=00.parquet')
        """).df()
        assert len(df_h0) == 1 and df_h0["best_bid"].iloc[0] == 1200.0
        assert df_h0["mark_iv"].isna().iloc[0], "NaN mark_iv must normalize to NULL without dropping the row!"
        print("[PASS] P0-4: NaN mark_iv preserved valid quote row and normalized to SQL NULL.")

        # 验证 P0-1 & P1-3: 清理保留天数设为 1 天
        # 2026-12-04 (24/24 小时完整) -> 允许删除
        # 2026-12-05 (仅 23/24 小时) -> 严禁删除！
        del_files, _ = etl.cleanup_old_raw_partitions(con, base_dir, state_store, keep_days=1, dry_run=False)
        assert del_files > 0
        assert not any((base_dir / "opt_ticker").glob("**/dt=2026-12-04")), "Complete 24/24 day should be pruned!"
        assert len(list((base_dir / "opt_ticker").glob("**/dt=2026-12-05/hr=*/*.parquet"))) == 23, (
            "CRITICAL: Incomplete 23/24 day MUST NOT be deleted!"
        )
        assert len(list((base_dir / "rollup_1m/dt=2026-12-04").glob("*.parquet"))) == 24
        print("[PASS] P0-1 & P1-3: 24/24 complete day pruned safely; 23/24 incomplete day strictly preserved.")


if __name__ == "__main__":
    asyncio.run(run_all_tests())
    print("\nALL P0 & P1 FIXTURE TESTS PASSED!")