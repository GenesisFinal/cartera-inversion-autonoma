"""Agente 2: Analista Cuantitativo y Auditor de Modelos."""

from __future__ import annotations

from typing import Any, Dict, List


class ModelAnalystAgent:
    """Audits walk-forward backtests, net-of-cost alpha vs S&P500/Dow/Nasdaq, and model health."""

    agent_id = "AGENT_2_MODEL_ANALYST"
    role_name = "Analista y Auditor de Modelos"

    def run(self, backtest_results: Dict[str, Any], instructions: Dict[str, Any]) -> Dict[str, Any]:
        models = backtest_results.get("models", [])
        ens = backtest_results.get("ensemble_metrics", {})
        audited: List[Dict[str, Any]] = []

        for m in models:
            mt = m.get("metrics", {})
            cagr = float(mt.get("cagr_pct", 0.0))
            sharpe = float(mt.get("sharpe", 0.0))
            sortino = float(mt.get("sortino", 0.0))
            worst_1y = float(mt.get("worst_rolling_1y_pct", -25.0))
            fee_drag = float(mt.get("fee_drag_pct", 0.0))
            avg_alpha = (
                float(mt.get("alpha_vs_sp500_pct", 0.0))
                + float(mt.get("alpha_vs_dow_pct", 0.0))
                + float(mt.get("alpha_vs_nasdaq_pct", 0.0))
            ) / 3.0

            # Composite Health Score (0 - 100)
            score = 50.0 + min(25.0, max(-20.0, cagr * 0.7)) + min(18.0, max(-10.0, sharpe * 9.0))
            if worst_1y < -25.0:
                score -= 20.0
            if avg_alpha > 0:
                score += min(10.0, avg_alpha * 0.2)
            score -= min(8.0, fee_drag * 1.2)
            health_score = round(max(10.0, min(99.0, score)), 1)

            verdict = "APROBADO_CORE" if (health_score >= 70 and worst_1y >= -25.0) else (
                "APROBADO_TACTICO" if worst_1y >= -25.0 else "RESTRINGIDO_RIESGO"
            )

            audited.append({
                "model_id": m["model_id"],
                "name": m["name"],
                "style": m["style"],
                "health_score": health_score,
                "verdict": verdict,
                "cagr_pct": cagr,
                "sharpe": sharpe,
                "sortino": sortino,
                "worst_rolling_1y_pct": worst_1y,
                "fee_drag_pct": fee_drag,
                "avg_alpha_vs_3bench_pct": round(avg_alpha, 2),
                "metrics": mt,
                "latest_weights": m.get("latest_weights", {}),
            })

        audited.sort(key=lambda x: x["health_score"], reverse=True)
        top_names = ", ".join(x["model_id"].split("_")[0] for x in audited[:3])

        return {
            "agent_id": self.agent_id,
            "role": self.role_name,
            "status": "OK",
            "audited_models": audited,
            "ensemble_audit": ens,
            "summary": (
                f"Auditoría neta de costos completada ({backtest_results.get('backtest_window', {}).get('trading_days', 0)} ruedas). "
                f"Líderes por Health Score: {top_names}. Ensemble CAGR: {ens.get('cagr_pct', 0):.2f}% | "
                f"Peor 1Y: {ens.get('worst_rolling_1y_pct', 0):.2f}%."
            ),
        }
