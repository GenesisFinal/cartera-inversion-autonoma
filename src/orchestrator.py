"""Main Autonomous Multi-Agent Portfolio Orchestrator."""

from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, List

from src.agents.adversarial_committee_agent import AdversarialCommitteeAgent
from src.agents.execution_agent import ExecutionAgent
from src.agents.llm_client import GeminiCouncilClient
from src.agents.macro_sentiment_agent import MacroSentimentAgent
from src.agents.model_analyst_agent import ModelAnalystAgent
from src.agents.model_selector_agent import ModelSelectorAgent
from src.agents.portfolio_committee_agent import PortfolioCommitteeAgent
from src.agents.risk_officer_agent import RiskOfficerAgent
from src.agents.self_healing_evolution_agent import SelfHealingEvolutionAgent
from src.backtester import WalkForwardBacktester
from src.broker_simulator import ArgentineBrokerSimulator
from src.dashboard_builder import build_dashboard_payload
from src.data_engine import MarketDataEngine
from src.market_calendar import MarketCalendar
from src.risk_engine import RiskEngine
from src.utils import DATA_DIR, PROMPTS_DIR, ensure_dirs, load_config, load_json, now_art, save_json


def _initial_portfolio_state(cfg: Dict[str, Any], init_ts: str) -> Dict[str, Any]:
    cap = float(cfg.get("initial_capital_usd", 100000.0))
    return {
        "portfolio_name": cfg.get("portfolio_name", "Cartera Autónoma USD"),
        "base_currency": "USD",
        "initial_capital_usd": cap,
        "cash_usd": cap,
        "positions_value_usd": 0.0,
        "nav_usd": cap,
        "peak_nav_usd": cap,
        "current_drawdown_pct": 0.0,
        "total_return_pct": 0.0,
        "unrealized_pnl_usd": 0.0,
        "realized_pnl_usd": 0.0,
        "cumulative_fees_usd": 0.0,
        "monthly_volume_by_broker_usd": {"BALANZ": 0.0, "IOL": 0.0, "CONSULTATIO": 0.0},
        "positions": {},
        "pending_orders": [],
        "created_at": init_ts,
        "last_valuation_at": init_ts,
    }


def run_pipeline(mode: str = "market_run") -> Dict[str, Any]:
    ensure_dirs()
    cfg = load_config("portfolio_config.json")
    instructions = load_json(PROMPTS_DIR / "agent_instructions.json", default={})

    calendar = MarketCalendar(cfg)
    data_engine = MarketDataEngine(portfolio_cfg=cfg)
    broker = ArgentineBrokerSimulator()
    risk_engine = RiskEngine(cfg)
    backtester = WalkForwardBacktester(portfolio_cfg=cfg)
    llm = GeminiCouncilClient()

    # 1. Fetch free public market data
    snapshot = data_engine.build_complete_market_snapshot(use_cache_if_recent_min=0 if mode != "health_check" else 60)
    df = data_engine.history_to_dataframe(snapshot)

    state_path = DATA_DIR / "portfolio_state.json"
    tx_path = DATA_DIR / "transactions.json"
    mov_path = DATA_DIR / "movements.json"
    nav_hist_path = DATA_DIR / "nav_history.json"

    init_ts = calendar.last_valid_byma_session().isoformat()
    if mode == "bootstrap" or not state_path.exists():
        portfolio_state = _initial_portfolio_state(cfg, init_ts)
        transactions: List[Dict[str, Any]] = []
        movements: List[Dict[str, Any]] = [
            {
                "mov_id": "MOV-GENESIS-001",
                "tx_id": "DEPOSIT-INIT",
                "timestamp": init_ts,
                "type": "DEPOSITO_INICIAL",
                "instrument_id": "CASH_USD",
                "broker": cfg.get("primary_broker", "BALANZ"),
                "amount_usd": float(cfg.get("initial_capital_usd", 100000.0)),
                "balance_after_usd": float(cfg.get("initial_capital_usd", 100000.0)),
                "detail": "Fondeo inicial simulado en Cuenta Comitente USD (Balanz/IOL/Consultatio).",
            }
        ]
        nav_history: List[Dict[str, Any]] = []
    else:
        portfolio_state = load_json(state_path)
        transactions = load_json(tx_path, default=[])
        movements = load_json(mov_path, default=[])
        nav_history = load_json(nav_hist_path, default=[])

    # Mark-to-market live portfolio before council runs
    broker.revalue_portfolio(portfolio_state, snapshot["quotes"], now_art().isoformat())

    # 2. Run Walk-Forward Backtester (all 10 models + dynamic ensemble)
    backtest_results = backtester.run_all_models_and_ensemble(
        df=df,
        fundamentals=snapshot.get("fundamentals", {}),
        macro=snapshot.get("fx_macro", {}),
        instructions=instructions,
        initial_capital=float(cfg.get("initial_capital_usd", 100000.0)),
    )
    save_json(DATA_DIR / "backtest_results.json", backtest_results, indent=2)

    # 3. Council of 7 Autonomous Agents
    ag1 = ModelSelectorAgent().run(df, snapshot, instructions)
    ag2 = ModelAnalystAgent().run(backtest_results, instructions)
    ag3 = MacroSentimentAgent().run(df, snapshot, llm=llm)
    ag5 = PortfolioCommitteeAgent()
    committee_prop = ag5.propose_target_portfolio(ag2, ag3, instructions)

    ag4 = RiskOfficerAgent(risk_engine).run(
        df=df,
        proposed_weights=committee_prop["proposed_weights"],
        current_drawdown_pct=float(portfolio_state.get("current_drawdown_pct", 0.0)),
        instructions=instructions,
    )

    if mode in ("bootstrap", "market_run") or len(portfolio_state.get("positions", {})) == 0:
        ag5_orders = ag5.generate_trade_orders_with_rationales(
            portfolio_state=portfolio_state,
            cro_out=ag4,
            committee_proposal=committee_prop,
            macro_out=ag3,
            snapshot=snapshot,
            instructions=instructions,
            llm=llm,
            transactions=transactions,
        )
        orders_to_send = ag5_orders["orders"]
    else:
        ag5_orders = {
            "agent_id": ag5.agent_id,
            "role": ag5.role_name,
            "status": "OK",
            "selected_models": committee_prop["selected_models"],
            "orders": [],
            "summary": f"Modo {mode}: revisión/evolución sin generar nuevas órdenes fuera de rueda BYMA.",
        }
        orders_to_send = []

    ag8 = AdversarialCommitteeAgent(cfg, risk_engine).run(
        portfolio_state=portfolio_state,
        orders=orders_to_send,
        cro_out=ag4,
        macro_out=ag3,
        snapshot=snapshot,
        instructions=instructions,
        transactions=transactions,
        llm=llm,
        mode=mode,
    )

    ag6 = ExecutionAgent(calendar, broker).run(
        mode=mode,
        portfolio_state=portfolio_state,
        orders=ag8["approved_orders"],
        snapshot=snapshot,
        transactions=transactions,
        movements=movements,
        routing_mode=cfg.get("broker_routing_mode", "best_execution"),
    )
    portfolio_state["last_macro_regime"] = ag3.get("regime")

    # Compute live risk & Monte Carlo projection on actual post-execution weights
    nav_now = max(float(portfolio_state["nav_usd"]), 1.0)
    live_weights = {
        iid: float(pos["market_value_usd"]) / nav_now
        for iid, pos in portfolio_state.get("positions", {}).items()
    }
    if portfolio_state.get("cash_usd", 0.0) > 1.0:
        live_weights["CAUCION_USD_7D"] = live_weights.get("CAUCION_USD_7D", 0.0) + (float(portfolio_state["cash_usd"]) / nav_now)
    if not live_weights:
        live_weights = ag4["approved_weights"]

    live_risk_metrics = risk_engine.compute_portfolio_risk_metrics(df, live_weights)
    monte_carlo = risk_engine.monte_carlo_forward(df, live_weights, nav_now)

    # Record live NAV snapshot
    today_str = now_art().strftime("%Y-%m-%d")
    spy_last = float(df["BENCH_SP500"].iloc[-1])
    dow_last = float(df["BENCH_DOW"].iloc[-1])
    qqq_last = float(df["BENCH_NASDAQ"].iloc[-1])
    nav_point = {
        "date": today_str,
        "timestamp": now_art().isoformat(),
        "nav_usd": round(float(portfolio_state["nav_usd"]), 2),
        "cash_usd": round(float(portfolio_state["cash_usd"]), 2),
        "cumulative_fees_usd": round(float(portfolio_state["cumulative_fees_usd"]), 2),
        "sp500_level": round(spy_last, 2),
        "dow_level": round(dow_last, 2),
        "nasdaq_level": round(qqq_last, 2),
    }
    if nav_history and nav_history[-1].get("date") == today_str:
        nav_history[-1] = nav_point
    else:
        nav_history.append(nav_point)

    # 4. Agent 7: Self-Healing Audit & Autonomous Evolution
    ag7 = SelfHealingEvolutionAgent(calendar)
    evo_out = ag7.evolve_instructions(
        mode=mode,
        backtest_results=backtest_results,
        risk_metrics=live_risk_metrics,
        instructions=instructions,
        llm=llm,
        backtester=backtester,
        df=df,
        snapshot=snapshot,
    )
    health_log = ag7.run_integrity_checks(
        portfolio_state=portfolio_state,
        transactions=transactions,
        movements=movements,
        risk_metrics=live_risk_metrics,
        backtest_results=backtest_results,
        snapshot=snapshot,
        instructions=instructions,
    )

    # Hard abort guard: never persist NaN/non-positive NAV or corrupted cash to GitHub Pages
    import math
    if not (
        math.isfinite(float(portfolio_state.get("nav_usd", float("nan"))))
        and float(portfolio_state["nav_usd"]) > 0
        and math.isfinite(float(portfolio_state.get("cash_usd", float("nan"))))
    ):
        raise RuntimeError(
            f"Abortando persistencia: estado contable inválido (nav={portfolio_state.get('nav_usd')}, cash={portfolio_state.get('cash_usd')})"
        )

    # Persist all core artifacts
    save_json(state_path, portfolio_state, indent=2)
    save_json(tx_path, transactions, indent=2)
    save_json(mov_path, movements, indent=2)
    save_json(nav_hist_path, nav_history[-750:], indent=2)
    save_json(DATA_DIR / "health_log.json", health_log, indent=2)

    council_log = {
        "run_at": now_art().isoformat(),
        "mode": mode,
        "llm_active": llm.is_available,
        "agents": [
            {"id": ag1["agent_id"], "role": ag1["role"], "status": ag1["status"], "summary": ag1["summary"]},
            {"id": ag2["agent_id"], "role": ag2["role"], "status": ag2["status"], "summary": ag2["summary"]},
            {"id": ag3["agent_id"], "role": ag3["role"], "status": ag3["status"], "summary": ag3["summary"], "regime": ag3["regime"], "narrative_es": ag3["narrative_es"], "key_risks": ag3["key_risks"], "opportunity_sectors": ag3["opportunity_sectors"]},
            {"id": ag4["agent_id"], "role": ag4["role"], "status": ag4["status"], "summary": ag4["summary"], "decision": ag4["decision"], "notes": ag4["intervention_notes"]},
            {"id": ag5_orders["agent_id"], "role": ag5_orders["role"], "status": ag5_orders["status"], "summary": ag5_orders["summary"], "selected_models": ag5_orders["selected_models"]},
            {"id": ag6["agent_id"], "role": ag6["role"], "status": ag6["status"], "summary": ag6["summary"]},
            {"id": evo_out["agent_id"], "role": evo_out["role"], "status": "OK", "summary": evo_out["summary"], "evolved": evo_out["evolved"], "version": evo_out["version"]},
            {"id": ag8["agent_id"], "role": ag8["role"], "status": ag8["status"], "summary": ag8["summary"], "verdict": ag8["verdict"]},
        ],
    }
    save_json(DATA_DIR / "council_log.json", council_log, indent=2)

    # 5. Build unified dashboard payload (JSON + JS for instant file:// and GitHub Pages loading)
    dashboard_payload = build_dashboard_payload(
        cfg=cfg,
        portfolio_state=portfolio_state,
        transactions=transactions,
        movements=movements,
        nav_history=nav_history,
        backtest_results=backtest_results,
        live_risk_metrics=live_risk_metrics,
        monte_carlo=monte_carlo,
        council_log=council_log,
        health_log=health_log,
        snapshot=snapshot,
        calendar_status=calendar.status_summary(),
        instructions=instructions,
        evolution_history=load_json(PROMPTS_DIR / "evolution_history.json", default=[]),
        analyst_out=ag2,
        adversarial_committee=ag8,
    )
    save_json(DATA_DIR / "dashboard_data.json", dashboard_payload, indent=2)
    js_path = DATA_DIR / "dashboard_data.js"
    import json
    from src.utils import sanitize_json_value
    js_path.write_text(
        "window.__DASHBOARD_DATA__ = " + json.dumps(sanitize_json_value(dashboard_payload), ensure_ascii=False, allow_nan=False, default=str) + ";\n",
        encoding="utf-8",
    )

    return {
        "mode": mode,
        "nav_usd": portfolio_state["nav_usd"],
        "positions": len(portfolio_state["positions"]),
        "executed_txs": ag6["executed_count"],
        "health_passed": f"{health_log['passed_count']}/{health_log['total_checks']}",
        "ensemble_cagr_pct": backtest_results["ensemble_metrics"].get("cagr_pct"),
        "worst_case_annual_loss_pct": live_risk_metrics["worst_case_annual_loss_pct"],
        "adversarial_verdict": ag8["verdict"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Autonomous Argentine USD Multi-Agent Portfolio Orchestrator")
    parser.add_argument(
        "--mode",
        choices=["bootstrap", "market_run", "eod_review", "weekly_evolve", "health_check"],
        default="market_run",
    )
    args = parser.parse_args()
    summary = run_pipeline(mode=args.mode)
    print("=== PIPELINE EXECUTION SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
