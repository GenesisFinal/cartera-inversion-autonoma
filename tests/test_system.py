"""Comprehensive test suite covering broker fees, microstructure, BYMA hours, -25% risk floor, and self-evolution."""

from __future__ import annotations

import unittest
from datetime import datetime
import numpy as np
import pandas as pd

from src.agents.adversarial_committee_agent import AdversarialCommitteeAgent
from src.agents.execution_agent import ExecutionAgent
from src.agents.macro_sentiment_agent import MacroSentimentAgent
from src.agents.portfolio_committee_agent import PortfolioCommitteeAgent
from src.agents.self_healing_evolution_agent import SelfHealingEvolutionAgent
from src.broker_simulator import ArgentineBrokerSimulator
from src.data_engine import MarketDataEngine
from src.market_calendar import MarketCalendar
from src.risk_engine import RiskEngine
from src.utils import ART_TZ, PROMPTS_DIR, load_json


class TestArgentinePortfolioSystem(unittest.TestCase):
    def setUp(self) -> None:
        self.broker = ArgentineBrokerSimulator()
        self.calendar = MarketCalendar()
        self.risk = RiskEngine()

    def test_broker_fees_iva_and_fci_exemption(self) -> None:
        # CEDEAR_ETF on Balanz: 0.50% comm + 0.05% BYMA = 0.55% + 21% IVA = 0.6655%
        f_cedear = self.broker.calculate_broker_fees("BALANZ", "CEDEAR_ETF", 10000.0)
        self.assertAlmostEqual(f_cedear["commission_usd"], 50.0, places=2)
        self.assertAlmostEqual(f_cedear["byma_fee_usd"], 5.0, places=2)
        self.assertAlmostEqual(f_cedear["iva_usd"], 11.55, places=2)
        self.assertAlmostEqual(f_cedear["total_cost_usd"], 66.55, places=2)

        # Sovereign Bond: IVA exempt (0% IVA)
        f_bond = self.broker.calculate_broker_fees("BALANZ", "SOVEREIGN_BOND", 10000.0)
        self.assertAlmostEqual(f_bond["iva_usd"], 0.0, places=2)
        self.assertAlmostEqual(f_bond["total_cost_usd"], 51.0, places=2)

        # FCI: 0% subscription/redemption fee
        f_fci = self.broker.calculate_broker_fees("BALANZ", "FCI", 10000.0)
        self.assertAlmostEqual(f_fci["total_cost_usd"], 0.0, places=2)

        # IOL high volume tier (>65k) beats Balanz on CEDEARs
        best, comp = self.broker.compare_all_brokers("SPY", 10000.0, {"BALANZ": 0.0, "IOL": 70000.0, "CONSULTATIO": 0.0})
        self.assertEqual(best, "IOL")
        self.assertLess(comp["IOL"]["total_cost_usd"], comp["BALANZ"]["total_cost_usd"])

    def test_bid_ask_microstructure_and_accounting_conservation(self) -> None:
        state = {
            "initial_capital_usd": 100000.0,
            "cash_usd": 100000.0,
            "positions": {},
            "monthly_volume_by_broker_usd": {"BALANZ": 0.0, "IOL": 0.0, "CONSULTATIO": 0.0},
            "cumulative_fees_usd": 0.0,
            "realized_pnl_usd": 0.0,
        }
        quote = {"mid_usd": 100.0, "bid_usd": 99.80, "ask_usd": 100.20}
        tx_buy, movs_buy = self.broker.execute_order(
            state, "SPY", "BUY", 20000.0, quote, "Compra test inicial en rueda BYMA", ["M01"], "2026-11-27T14:00:00-03:00"
        )
        self.assertIsNotNone(tx_buy)
        self.assertGreaterEqual(tx_buy["execution_price_usd"], quote["mid_usd"])
        self.assertEqual(tx_buy["execution_price_usd"], quote["ask_usd"])
        self.assertGreaterEqual(len(movs_buy), 4)

        self.broker.revalue_portfolio(state, {"SPY": quote}, "2026-11-27T14:05:00-03:00")
        self.assertAlmostEqual(state["cash_usd"] + state["positions_value_usd"], state["nav_usd"], places=2)

        tx_sell, _ = self.broker.execute_order(
            state, "SPY", "SELL", 10000.0, quote, "Venta parcial test en rueda BYMA", ["M01"], "2026-11-27T15:00:00-03:00"
        )
        self.assertIsNotNone(tx_sell)
        self.assertLessEqual(tx_sell["execution_price_usd"], quote["mid_usd"])
        self.assertEqual(tx_sell["execution_price_usd"], quote["bid_usd"])

        self.broker.revalue_portfolio(state, {"SPY": quote}, "2026-11-27T15:05:00-03:00")
        self.assertAlmostEqual(state["cash_usd"] + state["positions_value_usd"], state["nav_usd"], places=2)

    def test_byma_market_calendar_guard(self) -> None:
        # Friday 2026-11-27 14:30 ART -> OPEN
        open_dt = datetime(2026, 11, 27, 14, 30, tzinfo=ART_TZ)
        self.assertTrue(self.calendar.is_byma_open(open_dt))
        # Sunday 2026-11-29 12:00 ART -> CLOSED
        sun_dt = datetime(2026, 11, 29, 12, 0, tzinfo=ART_TZ)
        self.assertFalse(self.calendar.is_byma_open(sun_dt))
        # After-hours Friday 18:00 ART -> CLOSED
        after_dt = datetime(2026, 11, 27, 18, 0, tzinfo=ART_TZ)
        self.assertFalse(self.calendar.is_byma_open(after_dt))
        # Holiday 2026-12-08 14:00 ART -> CLOSED
        hol_dt = datetime(2026, 12, 8, 14, 0, tzinfo=ART_TZ)
        self.assertFalse(self.calendar.is_byma_open(hol_dt))

    def test_cro_hard_25pct_risk_guardrail(self) -> None:
        # Construct volatile synthetic series where 100% NVDA/GGAL breaches -25% stress
        rng = np.random.default_rng(7)
        dates = pd.bdate_range("2025-01-01", periods=300)
        nvda = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.032, size=len(dates))))
        spy = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.011, size=len(dates))))
        qqq = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, size=len(dates))))
        shy = 100.0 * np.exp(np.cumsum(rng.normal(0.00018, 0.001, size=len(dates))))
        gld = 100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.009, size=len(dates))))
        fci = 100.0 * np.exp(np.cumsum(np.full(len(dates), 0.0002)))
        df = pd.DataFrame({
            "NVDA": nvda, "GGAL": nvda * 0.9, "SPY": spy, "QQQ": qqq,
            "SHY": shy, "GLD": gld, "BALANZ_AHORRO_USD": fci,
            "BENCH_SP500": spy, "BENCH_DOW": spy, "BENCH_NASDAQ": qqq,
        }, index=dates)

        aggressive = {"NVDA": 0.60, "GGAL": 0.40}
        safe_w, metrics, notes = self.risk.enforce_risk_budget(df, aggressive, current_drawdown_pct=0.0)
        self.assertGreaterEqual(metrics["worst_case_annual_loss_pct"], -25.0)
        self.assertTrue(metrics["compliant_with_25pct_limit"])
        self.assertGreater(len(notes), 0)
        self.assertLessEqual(safe_w.get("NVDA", 0.0), 0.13)

    def test_self_evolution_deadband_and_priors_conservation(self) -> None:
        ag7 = SelfHealingEvolutionAgent(self.calendar)
        orig_inst = load_json(PROMPTS_DIR / "agent_instructions.json")
        inst_copy = dict(orig_inst)
        inst_copy["execution_hyperparameters"] = dict(orig_inst["execution_hyperparameters"], min_rebalance_drift_pct=7.0)
        fake_bt = {
            "ensemble_metrics": {
                "cagr_pct": 16.5,
                "fee_drag_pct": 5.2,
                "worst_rolling_1y_pct": 5.0,
                "alpha_vs_sp500_pct": 10.0,
                "alpha_vs_dow_pct": 15.0,
                "alpha_vs_nasdaq_pct": 5.0,
            },
            "models": [
                {
                    "model_id": mid,
                    "style": "defensive" if mid in ("M07_ALL_WEATHER_RISK_PARITY", "M10_DEFENSIVE_TAIL_HEDGE") else "offense",
                    "metrics": {
                        "sharpe": 0.8 if mid == "M01_DUAL_MOMENTUM_GEM" else 0.4,
                        "cagr_pct": 17.0 if mid == "M01_DUAL_MOMENTUM_GEM" else 9.0,
                        "worst_rolling_1y_pct": 4.0,
                        "alpha_vs_sp500_pct": 8.0 if mid == "M01_DUAL_MOMENTUM_GEM" else -2.0,
                        "alpha_vs_dow_pct": 14.0 if mid == "M01_DUAL_MOMENTUM_GEM" else 2.0,
                        "alpha_vs_nasdaq_pct": 4.0 if mid == "M01_DUAL_MOMENTUM_GEM" else -5.0,
                    },
                }
                for mid in orig_inst["model_priors"]
            ],
        }
        # Save backup of prompts and restore after test
        hist_backup = load_json(PROMPTS_DIR / "evolution_history.json", default=[])
        try:
            out = ag7.evolve_instructions("weekly_evolve", fake_bt, {"worst_case_annual_loss_pct": -18.0}, inst_copy)
            self.assertTrue(out["evolved"])
            self.assertGreaterEqual(inst_copy["execution_hyperparameters"]["min_rebalance_drift_pct"], 7.0)
            self.assertAlmostEqual(sum(inst_copy["model_priors"].values()), 1.0, places=3)
        finally:
            from src.utils import save_json
            save_json(PROMPTS_DIR / "agent_instructions.json", orig_inst, indent=2)
            save_json(PROMPTS_DIR / "evolution_history.json", hist_backup, indent=2)

    def test_cedear_ratio_mismatch_cannot_corrupt_quotes_or_nav(self) -> None:
        engine = MarketDataEngine()
        df_usd = pd.DataFrame({
            "SPY": [730.0],
            "AAPL": [360.0],
            "YMCHO": [1.04],
        }, index=pd.bdate_range("2026-12-04", periods=1))
        # Simulate raw 1-CEDEAR BYMA quotes (ratio-divided) + corrupted ARS bond quote
        byma_live = {
            "SPY": {"mid_usd": 12.975, "bid_usd": 12.94, "ask_usd": 13.01, "live_half_spread": 0.0027, "source": "BYMA_LIVE_cedears"},
            "AAPL": {"mid_usd": 18.315, "bid_usd": 18.28, "ask_usd": 18.35, "live_half_spread": 0.0019, "source": "BYMA_LIVE_cedears"},
            "YMCHO": {"mid_usd": 231.8, "bid_usd": 230.7, "ask_usd": 232.9, "source": "BYMA_LIVE_negociable-obligations"},
        }
        quotes, blocked = engine.assemble_quotes(df_usd, byma_live, {}, {})
        # CEDEARs must remain anchored to 1 full US share in USD (~730 and ~360) with BYMA % spread applied
        self.assertAlmostEqual(quotes["SPY"]["mid_usd"], 730.0, places=2)
        self.assertLess(quotes["SPY"]["bid_usd"], quotes["SPY"]["mid_usd"])
        self.assertGreater(quotes["SPY"]["ask_usd"], quotes["SPY"]["mid_usd"])
        self.assertAlmostEqual(quotes["AAPL"]["mid_usd"], 360.0, places=2)
        # Corrupted bond scale (> 2.0 USD) must be blocked and fall back to series_mid
        self.assertAlmostEqual(quotes["YMCHO"]["mid_usd"], 1.04, places=2)
        self.assertTrue(any("YMCHO" in b for b in blocked))

        # Verify revalue_portfolio blocks sudden >35% unit-scale collapse
        state = {
            "initial_capital_usd": 100000.0,
            "cash_usd": 27000.0,
            "positions": {
                "SPY": {"quantity": 100.0, "avg_cost_usd": 730.0, "last_price_usd": 730.0, "bid_usd": 729.0, "ask_usd": 731.0}
            },
        }
        bad_quotes = {"SPY": {"mid_usd": 12.97, "bid_usd": 12.94, "ask_usd": 13.00}}
        self.broker.revalue_portfolio(state, bad_quotes, "2026-12-06T09:00:00-03:00")
        self.assertAlmostEqual(state["nav_usd"], 100000.0, places=2)
        self.assertEqual(len(state["price_anomalies_blocked"]), 1)

    def test_no_duplicate_orders_when_pending_and_fresh_overlap(self) -> None:
        # Simulate open BYMA calendar
        class AlwaysOpenCalendar(MarketCalendar):
            def is_byma_open(self, dt=None):
                return True

        exec_agent = ExecutionAgent(calendar=AlwaysOpenCalendar(), broker=self.broker)
        state = {
            "initial_capital_usd": 100000.0,
            "cash_usd": 10000.0,
            "nav_usd": 100000.0,
            "positions_value_usd": 90000.0,
            "monthly_volume_by_broker_usd": {"BALANZ": 0.0, "IOL": 0.0, "CONSULTATIO": 0.0},
            "cumulative_fees_usd": 0.0,
            "realized_pnl_usd": 0.0,
            "positions": {
                "XLF": {"id": "XLF", "name": "XLF", "asset_class": "CEDEAR_ETF", "broker": "IOL", "quantity": 200.0, "avg_cost_usd": 50.0, "last_price_usd": 50.0, "bid_usd": 49.9, "ask_usd": 50.1, "market_value_usd": 10000.0},
            },
            "pending_orders": [
                {"instrument_id": "XLF", "side": "SELL", "notional_usd": 10000.0, "rationale_note": "Orden pendiente vieja en XLF"},
            ],
        }
        fresh_orders = [
            {"instrument_id": "XLF", "side": "SELL", "notional_usd": 10000.0, "rationale_note": "Orden fresca consolidada XLF", "model_attribution": ["M08"]},
        ]
        snapshot = {
            "quotes": {"XLF": {"mid_usd": 50.0, "bid_usd": 49.9, "ask_usd": 50.1}},
            "fx_macro": {},
        }
        txs = []
        movs = []
        res = exec_agent.run("market_run", state, fresh_orders, snapshot, txs, movs)
        self.assertEqual(res["executed_count"], 1)
        self.assertEqual(len(txs), 1)

    def test_anti_whipsaw_cooldown_and_rebalance_cadence(self) -> None:
        cio = PortfolioCommitteeAgent()
        now_dt = datetime(2026, 12, 2, 14, 0, tzinfo=ART_TZ)
        state = {
            "nav_usd": 100000.0,
            "current_drawdown_pct": -1.0,
            "positions": {
                "SPY": {"market_value_usd": 50000.0},
                "EEM": {"market_value_usd": 50000.0},
            },
        }
        cro_out = {
            "approved_weights": {"SPY": 0.90, "EEM": 0.0, "GLD": 0.10},
            "risk_metrics": {"compliant_with_25pct_limit": True},
        }
        comm_prop = {"selected_models": [], "asset_model_sources": {}}
        macro_out = {"regime": "CONSTRUCTIVE", "indicators": {"riesgo_pais": 900, "vix": 16}}
        snap = {"quotes": {"SPY": {"spread_bps": 10}, "EEM": {"spread_bps": 10}, "GLD": {"spread_bps": 10}}}
        inst = {"execution_hyperparameters": {"min_rebalance_drift_pct": 7.0}}

        # 1. Within 7 days without emergency or regime shift -> rebalance paused (0 orders)
        recent_txs = [{"instrument_id": "EEM", "side": "BUY", "timestamp": "2026-12-02T11:28:00-03:00"}]
        out_blocked = cio.generate_trade_orders_with_rationales(
            state, cro_out, comm_prop, macro_out, snap, inst, transactions=recent_txs, now_dt=now_dt
        )
        self.assertEqual(len(out_blocked["orders"]), 0)

        # 2. Macro regime shift CONSTRUCTIVE -> DEFENSIVE bypasses 7d cadence, while STILL blocking same-day EEM opposite trade
        state_shift = dict(state, last_macro_regime="CONSTRUCTIVE")
        macro_def = {"regime": "DEFENSIVE", "indicators": {"riesgo_pais": 900, "vix": 23}}
        out_shift = cio.generate_trade_orders_with_rationales(
            state_shift, cro_out, comm_prop, macro_def, snap, inst, transactions=recent_txs, now_dt=now_dt
        )
        order_ids_shift = {o["instrument_id"] for o in out_shift["orders"]}
        self.assertIn("SPY", order_ids_shift)
        self.assertNotIn("EEM", order_ids_shift)  # blocked by same-day anti-whipsaw lock

        # 3. Emergency override on drawdown <= -17% allows immediate full risk adjustment
        state_emergency = dict(state, current_drawdown_pct=-18.5)
        out_emerg = cio.generate_trade_orders_with_rationales(
            state_emergency, cro_out, comm_prop, macro_out, snap, inst, transactions=recent_txs, now_dt=now_dt
        )
        self.assertGreater(len(out_emerg["orders"]), 0)
        self.assertTrue(all(o["emergency_risk_override"] for o in out_emerg["orders"]))

    def test_delayed_cron_executes_at_valid_byma_close_on_trading_day(self) -> None:
        exec_agent = ExecutionAgent(calendar=self.calendar, broker=self.broker)
        base_state = {
            "initial_capital_usd": 100000.0,
            "cash_usd": 50000.0,
            "nav_usd": 100000.0,
            "positions_value_usd": 50000.0,
            "monthly_volume_by_broker_usd": {"BALANZ": 0.0, "IOL": 0.0, "CONSULTATIO": 0.0},
            "cumulative_fees_usd": 0.0,
            "realized_pnl_usd": 0.0,
            "positions": {},
            "pending_orders": [],
        }
        orders = [
            {"instrument_id": "GLD", "side": "BUY", "notional_usd": 5000.0, "rationale_note": "Cobertura test", "model_attribution": ["M01"]},
        ]
        snap = {"quotes": {"GLD": {"mid_usd": 250.0, "bid_usd": 249.5, "ask_usd": 250.5}}, "fx_macro": {}}

        # Weekday 2026-12-18 19:30 ART (delayed cron after 17:00) -> executes stamped at 2026-12-18 16:45 ART
        txs_wd, movs_wd = [], []
        st_wd = dict(base_state, positions={}, pending_orders=[])
        res_wd = exec_agent.run(
            "market_run", st_wd, orders, snap, txs_wd, movs_wd, now_dt=datetime(2026, 12, 18, 19, 30, tzinfo=ART_TZ)
        )
        self.assertEqual(res_wd["executed_count"], 1)
        self.assertTrue(res_wd["delayed_cron_fill"])
        self.assertEqual(res_wd["execution_timestamp"][:16], "2026-12-18T16:45")
        self.assertTrue(self.calendar.is_byma_open(datetime.fromisoformat(txs_wd[0]["timestamp"])))

        # Sunday 2026-12-20 14:00 ART -> strictly queued, 0 executions
        txs_su, movs_su = [], []
        st_su = dict(base_state, positions={}, pending_orders=[])
        res_su = exec_agent.run(
            "market_run", st_su, orders, snap, txs_su, movs_su, now_dt=datetime(2026, 12, 20, 14, 0, tzinfo=ART_TZ)
        )
        self.assertEqual(res_su["status"], "QUEUED_MARKET_CLOSED")
        self.assertEqual(res_su["executed_count"], 0)
        self.assertEqual(len(st_su["pending_orders"]), 1)

    def test_idle_cash_sweep_deploys_excess_cash_without_selling(self) -> None:
        cio = PortfolioCommitteeAgent()
        now_dt = datetime(2026, 12, 19, 12, 0, tzinfo=ART_TZ)
        state = {
            "nav_usd": 97061.69,
            "cash_usd": 10725.21,  # 11.05% idle cash
            "current_drawdown_pct": -2.94,
            "last_macro_regime": "NEUTRAL",
            "positions": {
                "SPY": {"market_value_usd": 50000.0},
                "XLK": {"market_value_usd": 36336.48},
            },
        }
        cro_out = {
            "approved_weights": {"SPY": 0.50, "XLK": 0.42, "SHY": 0.03, "BALANZ_AHORRO_USD": 0.05},
            "risk_metrics": {"compliant_with_25pct_limit": True},
        }
        comm_prop = {"selected_models": [], "asset_model_sources": {"XLK": ["M08"]}}
        macro_out = {"regime": "NEUTRAL", "indicators": {"riesgo_pais": 805, "vix": 17.4}}
        snap = {"quotes": {"SPY": {"spread_bps": 10}, "XLK": {"spread_bps": 10}, "SHY": {"spread_bps": 10}, "BALANZ_AHORRO_USD": {"spread_bps": 0}}}
        inst = {"execution_hyperparameters": {"min_rebalance_drift_pct": 7.0}}
        # Latest tx was 1 day ago (inside 7-day cadence window) on EEM
        recent_txs = [{"instrument_id": "EEM", "side": "SELL", "timestamp": "2026-12-18T16:51:00-03:00"}]
        out = cio.generate_trade_orders_with_rationales(
            state, cro_out, comm_prop, macro_out, snap, inst, transactions=recent_txs, now_dt=now_dt
        )
        self.assertGreater(len(out["orders"]), 0)
        self.assertTrue(all(o["side"] == "BUY" for o in out["orders"]))
        # Small SHY slice (< $3,500) must NOT incur CEDEAR fees — should roll into BALANZ_AHORRO_USD
        self.assertNotIn("SHY", {o["instrument_id"] for o in out["orders"]})
        self.assertIn("BALANZ_AHORRO_USD", {o["instrument_id"] for o in out["orders"]})
        total_swept = sum(o["notional_usd"] for o in out["orders"])
        self.assertGreater(total_swept, 8500.0)

    def test_monthly_broker_volume_resets_on_new_month(self) -> None:
        state = {
            "initial_capital_usd": 100000.0,
            "cash_usd": 50000.0,
            "positions": {},
            "monthly_volume_month": "2026-12",
            "monthly_volume_by_broker_usd": {"BALANZ": 5000.0, "IOL": 140000.0, "CONSULTATIO": 0.0},
            "cumulative_fees_usd": 0.0,
            "realized_pnl_usd": 0.0,
        }
        quote = {"mid_usd": 100.0, "bid_usd": 99.9, "ask_usd": 100.1}
        tx, _ = self.broker.execute_order(
            state, "SPY", "BUY", 10000.0, quote, "Test reset mensual de volumen", ["M01"], "2027-01-04T14:00:00-03:00"
        )
        self.assertIsNotNone(tx)
        self.assertEqual(state["monthly_volume_month"], "2027-01")
        # After reset, base 0.50% commission applies ($50.00 on $10,000), NOT December's 0.10% tier ($10.00)
        self.assertAlmostEqual(tx["commission_usd"], 50.0, places=2)
        self.assertLess(state["monthly_volume_by_broker_usd"]["IOL"] + state["monthly_volume_by_broker_usd"]["BALANZ"], 15000.0)

    def test_macro_regime_hysteresis_avoids_false_defensive(self) -> None:
        ag3 = MacroSentimentAgent()
        dates = pd.bdate_range("2026-01-01", periods=210)
        # SPY -0.71% below SMA200 with calm VIX 17.4 -> NEUTRAL (not DEFENSIVE)
        spy_vals = np.full(210, 732.0)
        spy_vals[-1] = 727.0
        qqq_vals = np.full(210, 675.0)
        df_calm = pd.DataFrame({"SPY": spy_vals, "QQQ": qqq_vals}, index=dates)
        out_calm = ag3.run(df_calm, {"fx_macro": {"vix": 17.4, "us10y_yield": 4.2, "riesgo_pais": 805, "mep_mid": 1650}})
        self.assertEqual(out_calm["regime"], "NEUTRAL")

        # SPY -3.5% below SMA200 -> DEFENSIVE
        spy_drop = spy_vals.copy()
        spy_drop[-1] = 705.0
        df_drop = pd.DataFrame({"SPY": spy_drop, "QQQ": qqq_vals}, index=dates)
        out_drop = ag3.run(df_drop, {"fx_macro": {"vix": 17.4, "us10y_yield": 4.2, "riesgo_pais": 805, "mep_mid": 1650}})
        self.assertEqual(out_drop["regime"], "DEFENSIVE")

        # High VIX 24.5 -> DEFENSIVE even if SPY > SMA200
        out_vix = ag3.run(df_calm, {"fx_macro": {"vix": 24.5, "us10y_yield": 4.2, "riesgo_pais": 805, "mep_mid": 1650}})
        self.assertEqual(out_vix["regime"], "DEFENSIVE")

    def test_risk_engine_look_through_tech_cap_and_argentina_total_exposure(self) -> None:
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2025-01-01", periods=260)
        cols = ["XLK", "QQQ", "AAPL", "SPY", "XLF", "XLV", "YMCHO", "BALANZ_AHORRO_USD", "GLD", "BENCH_SP500", "BENCH_NASDAQ"]
        data = {c: 100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.008, size=len(dates)))) for c in cols}
        df = pd.DataFrame(data, index=dates)

        raw_w = {"XLK": 0.25, "QQQ": 0.15, "AAPL": 0.10, "SPY": 0.20, "YMCHO": 0.10, "BALANZ_AHORRO_USD": 0.10, "GLD": 0.10}
        lt_pre = self.risk.compute_look_through_exposures(raw_w)
        # Tech = 25 + 15*0.52 + 10 + 0.32*20 = 49.2%
        self.assertAlmostEqual(lt_pre["tech_effective_pct"], 49.2, places=1)
        # Argentina total = YMCHO (10%) + BALANZ_AHORRO_USD (10%) = 20%
        self.assertAlmostEqual(lt_pre["argentina_total_exposure_pct"], 20.0, places=1)

        adj_w, post_metrics, notes = self.risk.enforce_risk_budget(df, raw_w, current_drawdown_pct=0.0)
        lt_post = post_metrics["look_through_exposures"]
        self.assertLessEqual(lt_post["tech_effective_pct"], 45.05)
        self.assertTrue(any("look-through Tech" in n for n in notes))

        # Symmetric Financials cap <= 30%
        fin_w = {"XLF": 0.25, "JPM": 0.10, "V": 0.10, "XLE": 0.35, "XLV": 0.20}
        adj_fin, fin_metrics, fin_notes = self.risk.enforce_risk_budget(df, fin_w, current_drawdown_pct=0.0)
        self.assertLessEqual(fin_metrics["look_through_exposures"]["financials_effective_pct"], 30.05)
        self.assertTrue(any("look-through Financiero" in n for n in fin_notes))
        self.assertGreater(adj_fin.get("BALANZ_AHORRO_USD", 0.0), 0.02)

    def test_adversarial_committee_no_false_macro_stress_at_calm_vix(self) -> None:
        ag8 = AdversarialCommitteeAgent(risk_engine=self.risk)
        portfolio_state = {
            "nav_usd": 100000.0,
            "cash_usd": 10000.0,
            "cumulative_fees_usd": 50.0,
            "monthly_volume_by_broker_usd": {"IOL": 5000.0, "BALANZ": 0.0, "CONSULTATIO": 0.0},
            "positions": {
                "SPY": {"market_value_usd": 30000.0},
                "XLV": {"market_value_usd": 30000.0},
                "XLE": {"market_value_usd": 30000.0},
            },
        }
        orders = [{"instrument_id": "COST", "side": "BUY", "notional_usd": 6000.0, "emergency_risk_override": False}]
        # US10Y = 5.20% with calm VIX 17.7 and NEUTRAL regime must NOT halve equity BUYs
        out_calm = ag8.run(
            portfolio_state=portfolio_state,
            orders=orders,
            cro_out={"risk_metrics": {"worst_case_annual_loss_pct": -18.0}},
            macro_out={"regime": "NEUTRAL", "indicators": {"us10y": 5.20, "vix": 17.7, "riesgo_pais": 800}},
            snapshot={"fx_macro": {"us10y_yield": 5.20, "vix": 17.7, "riesgo_pais": 800, "canje_ccl_mep_pct": 2.0}},
            instructions={"execution_hyperparameters": {"max_effective_tech_weight_pct": 45.0, "max_monthly_turnover_pct": 80.0}},
        )
        self.assertAlmostEqual(out_calm["approved_orders"][0]["notional_usd"], 6000.0, places=2)

        # VIX = 26.0 MUST halve discretionary equity BUYs
        out_stress = ag8.run(
            portfolio_state=portfolio_state,
            orders=orders,
            cro_out={"risk_metrics": {"worst_case_annual_loss_pct": -18.0}},
            macro_out={"regime": "NEUTRAL", "indicators": {"us10y": 5.20, "vix": 26.0, "riesgo_pais": 800}},
            snapshot={"fx_macro": {"us10y_yield": 5.20, "vix": 26.0, "riesgo_pais": 800, "canje_ccl_mep_pct": 2.0}},
            instructions={"execution_hyperparameters": {"max_effective_tech_weight_pct": 45.0, "max_monthly_turnover_pct": 80.0}},
        )
        self.assertAlmostEqual(out_stress["approved_orders"][0]["notional_usd"], 3000.0, places=2)

    def test_anti_zombie_cleanup_and_recency_aware_analyst(self) -> None:
        from src.agents.model_analyst_agent import ModelAnalystAgent

        cio = PortfolioCommitteeAgent()
        now_dt = datetime(2027, 1, 4, 14, 0, tzinfo=ART_TZ)
        state = {
            "nav_usd": 100000.0,
            "current_drawdown_pct": -2.0,
            "positions": {
                "SPY": {"market_value_usd": 96800.0},
                "GLD": {"market_value_usd": 3200.0},  # 3.2% zombie position with target 0%
            },
        }
        cro_out = {
            "approved_weights": {"SPY": 1.0, "GLD": 0.0},
            "risk_metrics": {"compliant_with_25pct_limit": True},
        }
        out = cio.generate_trade_orders_with_rationales(
            state,
            cro_out,
            {"selected_models": [], "asset_model_sources": {}},
            {"regime": "NEUTRAL", "indicators": {"riesgo_pais": 800, "vix": 17.7}},
            {"quotes": {"SPY": {"spread_bps": 10}, "GLD": {"spread_bps": 10}}},
            {"execution_hyperparameters": {"min_rebalance_drift_pct": 6.5}},
            transactions=[],
            now_dt=now_dt,
        )
        gld_sells = [o for o in out["orders"] if o["instrument_id"] == "GLD" and o["side"] == "SELL"]
        self.assertEqual(len(gld_sells), 1)

        # Recency-aware analyst penalizes a model crashing over trailing 3M/6M
        nav_up = [100.0 * (1.001 ** i) for i in range(140)]
        nav_down = [100.0] * 14 + [100.0 * (0.998 ** i) for i in range(126)]
        bt = {
            "backtest_window": {"trading_days": 140},
            "ensemble_metrics": {"cagr_pct": 15.0, "worst_rolling_1y_pct": 5.0},
            "models": [
                {
                    "model_id": "M_STRONG_RECENT", "name": "Strong", "style": "offense",
                    "metrics": {"cagr_pct": 15.0, "sharpe": 0.7, "sortino": 0.9, "worst_rolling_1y_pct": 5.0, "fee_drag_pct": 3.0, "alpha_vs_sp500_pct": 5.0, "alpha_vs_dow_pct": 8.0, "alpha_vs_nasdaq_pct": 3.0},
                    "latest_weights": {},
                },
                {
                    "model_id": "M_WEAK_RECENT", "name": "Weak", "style": "balanced",
                    "metrics": {"cagr_pct": 15.0, "sharpe": 0.7, "sortino": 0.9, "worst_rolling_1y_pct": 5.0, "fee_drag_pct": 3.0, "alpha_vs_sp500_pct": 5.0, "alpha_vs_dow_pct": 8.0, "alpha_vs_nasdaq_pct": 3.0},
                    "latest_weights": {},
                },
            ],
            "model_navs": {"M_STRONG_RECENT": nav_up, "M_WEAK_RECENT": nav_down},
        }
        audited = ModelAnalystAgent().run(bt, {})["audited_models"]
        by_id = {m["model_id"]: m for m in audited}
        self.assertGreater(by_id["M_STRONG_RECENT"]["health_score"], by_id["M_WEAK_RECENT"]["health_score"])
        self.assertGreater(by_id["M_STRONG_RECENT"]["ret_3m_pct"], 0.0)
        self.assertLess(by_id["M_WEAK_RECENT"]["ret_3m_pct"], 0.0)

    def test_adversarial_committee_blocks_overtrading_and_tech_overlap(self) -> None:
        ag8 = AdversarialCommitteeAgent(risk_engine=self.risk)
        portfolio_state = {
            "nav_usd": 100000.0,
            "cash_usd": 12000.0,
            "cumulative_fees_usd": 500.0,
            "monthly_volume_by_broker_usd": {"IOL": 120000.0, "BALANZ": 5000.0, "CONSULTATIO": 0.0},
            "positions": {
                "XLK": {"market_value_usd": 20000.0},
                "QQQ": {"market_value_usd": 10000.0},
                "SPY": {"market_value_usd": 15000.0},
            },
        }
        orders = [
            {"instrument_id": "AAPL", "side": "BUY", "notional_usd": 5000.0, "emergency_risk_override": False},
            {"instrument_id": "BALANZ_AHORRO_USD", "side": "BUY", "notional_usd": 4000.0, "emergency_risk_override": False},
        ]
        out = ag8.run(
            portfolio_state=portfolio_state,
            orders=orders,
            cro_out={"risk_metrics": {"worst_case_annual_loss_pct": -19.0}},
            macro_out={"regime": "NEUTRAL", "indicators": {"us10y": 4.9, "vix": 17.5, "riesgo_pais": 800}},
            snapshot={"fx_macro": {"us10y_yield": 4.9, "vix": 17.5, "riesgo_pais": 800, "canje_ccl_mep_pct": 5.0}},
            instructions={"execution_hyperparameters": {"max_effective_tech_weight_pct": 30.0, "max_monthly_turnover_pct": 80.0}},
        )
        # Overtrading blocks AAPL, allows 0%-fee BALANZ_AHORRO_USD park
        self.assertEqual(len(out["blocked_orders"]), 1)
        self.assertEqual(out["blocked_orders"][0]["instrument_id"], "AAPL")
        self.assertEqual(len(out["approved_orders"]), 1)
        self.assertEqual(out["approved_orders"][0]["instrument_id"], "BALANZ_AHORRO_USD")
        self.assertEqual(out["verdict"], "APROBAR_CON_CONDICIONES")

    def test_adversarial_committee_approves_clean_non_overlapping_trade(self) -> None:
        ag8 = AdversarialCommitteeAgent(risk_engine=self.risk)
        portfolio_state = {
            "nav_usd": 100000.0,
            "cash_usd": 8000.0,
            "cumulative_fees_usd": 40.0,
            "monthly_volume_by_broker_usd": {"IOL": 10000.0, "BALANZ": 0.0, "CONSULTATIO": 0.0},
            "positions": {
                "SPY": {"market_value_usd": 30000.0},
                "XLV": {"market_value_usd": 20000.0},
                "XLF": {"market_value_usd": 20000.0},
                "GLD": {"market_value_usd": 22000.0},
            },
        }
        orders = [
            {"instrument_id": "XLE", "side": "BUY", "notional_usd": 4000.0, "emergency_risk_override": False},
        ]
        out = ag8.run(
            portfolio_state=portfolio_state,
            orders=orders,
            cro_out={"risk_metrics": {"worst_case_annual_loss_pct": -15.0}},
            macro_out={"regime": "CONSTRUCTIVE", "indicators": {"us10y": 4.1, "vix": 14.5, "riesgo_pais": 650}},
            snapshot={"fx_macro": {"us10y_yield": 4.1, "vix": 14.5, "riesgo_pais": 650, "canje_ccl_mep_pct": 2.0}},
            instructions={"execution_hyperparameters": {"max_effective_tech_weight_pct": 30.0, "max_monthly_turnover_pct": 80.0}},
        )
        self.assertEqual(len(out["blocked_orders"]), 0)
        self.assertEqual(len(out["approved_orders"]), 1)
        self.assertEqual(out["verdict"], "APROBAR")

    def test_nan_quote_cannot_poison_valuation_or_execution(self) -> None:
        import json, math, tempfile
        from pathlib import Path
        from src.utils import save_json

        # 1. revalue_portfolio ignores NaN quotes and preserves finite NAV
        state = {
            "initial_capital_usd": 100000.0,
            "cash_usd": 20000.0,
            "positions": {
                "XLV": {"quantity": 100.0, "avg_cost_usd": 180.0, "last_price_usd": 180.0, "bid_usd": 179.5, "ask_usd": 180.5}
            },
        }
        self.broker.revalue_portfolio(
            state,
            {"XLV": {"mid_usd": float("nan"), "bid_usd": float("nan"), "ask_usd": float("nan")}},
            "2026-12-31T22:00:00-03:00",
        )
        self.assertTrue(math.isfinite(state["nav_usd"]))
        self.assertAlmostEqual(state["nav_usd"], 38000.0, places=2)
        self.assertGreater(len(state["price_anomalies_blocked"]), 0)

        # 2. execute_order rejects NaN quote cleanly without touching cash_usd
        tx, movs = self.broker.execute_order(
            state,
            "XLV",
            "SELL",
            10000.0,
            {"mid_usd": float("nan"), "bid_usd": float("nan"), "ask_usd": float("nan")},
            "Venta NaN test",
            ["M01"],
            "2026-12-31T14:00:00-03:00",
        )
        self.assertIsNone(tx)
        self.assertEqual(movs, [])
        self.assertAlmostEqual(state["cash_usd"], 20000.0, places=2)

        # 3. assemble_quotes recovers last finite price when trailing row is NaN
        engine = MarketDataEngine()
        df_usd = pd.DataFrame({"XLV": [178.5, float("nan")]}, index=pd.bdate_range("2026-12-30", periods=2))
        quotes, blocked = engine.assemble_quotes(df_usd, {}, {}, {})
        self.assertAlmostEqual(quotes["XLV"]["mid_usd"], 178.5, places=2)
        self.assertTrue(math.isfinite(quotes["XLV"]["bid_usd"]))
        self.assertTrue(any("XLV" in b for b in blocked))

        # 4. save_json writes strict RFC-8259 JSON without NaN
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "strict.json"
            save_json(fp, {"a": float("nan"), "b": float("inf"), "c": 42.0})
            raw = fp.read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw)
            self.assertNotIn("Infinity", raw)
            parsed = json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            self.assertIsNone(parsed["a"])
            self.assertIsNone(parsed["b"])
            self.assertEqual(parsed["c"], 42.0)

        # 5. Dec 24 & Dec 31 are blocked as BYMA year-end holidays
        self.assertFalse(self.calendar.is_trading_day(datetime(2026, 12, 24, 14, 0, tzinfo=ART_TZ)))
        self.assertFalse(self.calendar.is_trading_day(datetime(2026, 12, 31, 14, 0, tzinfo=ART_TZ)))


if __name__ == "__main__":
    unittest.main()
