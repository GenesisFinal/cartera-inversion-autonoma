"""Dashboard Payload Aggregator for HTML Monitor."""

from __future__ import annotations

from typing import Any, Dict, List

from src.utils import now_art


def build_dashboard_payload(
    cfg: Dict[str, Any],
    portfolio_state: Dict[str, Any],
    transactions: List[Dict[str, Any]],
    movements: List[Dict[str, Any]],
    nav_history: List[Dict[str, Any]],
    backtest_results: Dict[str, Any],
    live_risk_metrics: Dict[str, Any],
    monte_carlo: Dict[str, Any],
    council_log: Dict[str, Any],
    health_log: Dict[str, Any],
    snapshot: Dict[str, Any],
    calendar_status: Dict[str, Any],
    instructions: Dict[str, Any],
    evolution_history: List[Dict[str, Any]],
    analyst_out: Dict[str, Any],
    adversarial_committee: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Assemble compact, self-contained JSON payload powering index.html."""
    positions = sorted(
        portfolio_state.get("positions", {}).values(),
        key=lambda p: float(p.get("market_value_usd", 0.0)),
        reverse=True,
    )

    nav = max(float(portfolio_state.get("nav_usd", 1.0)), 1.0)
    by_asset_class: Dict[str, float] = {}
    by_broker: Dict[str, float] = {}
    for p in positions:
        ac = p.get("asset_class", "OTRO")
        br = p.get("broker", "BALANZ")
        mv = float(p.get("market_value_usd", 0.0))
        by_asset_class[ac] = round(by_asset_class.get(ac, 0.0) + mv, 2)
        by_broker[br] = round(by_broker.get(br, 0.0) + mv, 2)

    cash = float(portfolio_state.get("cash_usd", 0.0))
    if cash > 0:
        by_asset_class["CASH_USD"] = round(cash, 2)
        prim = cfg.get("primary_broker", "BALANZ")
        by_broker[prim] = round(by_broker.get(prim, 0.0) + cash, 2)

    # Compute total counterfactual cost comparison across all transactions
    counterfactual_totals = {"BALANZ": 0.0, "IOL": 0.0, "CONSULTATIO": 0.0, "ACTUAL_BEST_EXEC": 0.0}
    for tx in transactions:
        counterfactual_totals["ACTUAL_BEST_EXEC"] += float(tx.get("total_cost_usd", 0.0))
        comp = tx.get("broker_cost_comparison", {})
        for bname in ("BALANZ", "IOL", "CONSULTATIO"):
            counterfactual_totals[bname] += float(comp.get(bname, {}).get("total_cost_usd", tx.get("total_cost_usd", 0.0)))
    counterfactual_totals = {k: round(v, 2) for k, v in counterfactual_totals.items()}

    return {
        "generated_at_art": now_art().isoformat(),
        "portfolio_name": cfg.get("portfolio_name"),
        "prompt_version": instructions.get("version", "1.0.0"),
        "calendar_status": calendar_status,
        "fx_macro": snapshot.get("fx_macro", {}),
        "portfolio_summary": {
            "initial_capital_usd": portfolio_state.get("initial_capital_usd", 100000.0),
            "nav_usd": portfolio_state.get("nav_usd", 100000.0),
            "cash_usd": portfolio_state.get("cash_usd", 0.0),
            "positions_value_usd": portfolio_state.get("positions_value_usd", 0.0),
            "total_return_pct": portfolio_state.get("total_return_pct", 0.0),
            "unrealized_pnl_usd": portfolio_state.get("unrealized_pnl_usd", 0.0),
            "realized_pnl_usd": portfolio_state.get("realized_pnl_usd", 0.0),
            "cumulative_fees_usd": portfolio_state.get("cumulative_fees_usd", 0.0),
            "current_drawdown_pct": portfolio_state.get("current_drawdown_pct", 0.0),
            "positions_count": len(positions),
            "pending_orders_count": len(portfolio_state.get("pending_orders", [])),
        },
        "allocations": {
            "by_asset_class": by_asset_class,
            "by_broker": by_broker,
            "nav_usd": round(nav, 2),
        },
        "positions": positions,
        "pending_orders": portfolio_state.get("pending_orders", []),
        "performance_backtest": {
            "window": backtest_results.get("backtest_window", {}),
            "ensemble_metrics": backtest_results.get("ensemble_metrics", {}),
            "equity_curves": backtest_results.get("equity_curves", {}),
            "drawdown_curves": backtest_results.get("drawdown_curves", {}),
        },
        "models_leaderboard": [
            {
                "model_id": m["model_id"],
                "name": m["name"],
                "style": m["style"],
                "health_score": m["health_score"],
                "verdict": m["verdict"],
                "cagr_pct": m["cagr_pct"],
                "sharpe": m["sharpe"],
                "sortino": m["sortino"],
                "max_drawdown_pct": m["metrics"].get("max_drawdown_pct", 0.0),
                "worst_rolling_1y_pct": m["worst_rolling_1y_pct"],
                "fee_drag_pct": m["fee_drag_pct"],
                "alpha_vs_sp500_pct": m["metrics"].get("alpha_vs_sp500_pct", 0.0),
                "alpha_vs_dow_pct": m["metrics"].get("alpha_vs_dow_pct", 0.0),
                "alpha_vs_nasdaq_pct": m["metrics"].get("alpha_vs_nasdaq_pct", 0.0),
                "top_weights": sorted(
                    [{"id": k, "pct": round(v * 100.0, 1)} for k, v in m.get("latest_weights", {}).items()],
                    key=lambda x: x["pct"],
                    reverse=True,
                )[:4],
            }
            for m in analyst_out.get("audited_models", [])
        ],
        "risk_metrics": live_risk_metrics,
        "monte_carlo": monte_carlo,
        "council_log": council_log,
        "adversarial_committee": adversarial_committee or {},
        "transactions": list(reversed(transactions))[:250],
        "broker_cost_comparison_totals": counterfactual_totals,
        "movements": list(reversed(movements))[:400],
        "nav_history": nav_history,
        "health_log": health_log,
        "data_sources_audit": snapshot.get("source_audit", []),
        "headlines": snapshot.get("headlines", [])[:10],
        "instructions": {
            "version": instructions.get("version"),
            "last_updated": instructions.get("last_updated"),
            "tactical_directives": instructions.get("tactical_directives", []),
            "execution_hyperparameters": instructions.get("execution_hyperparameters", {}),
            "model_priors": instructions.get("model_priors", {}),
        },
        "evolution_history": list(reversed(evolution_history))[:20],
    }
