"""Agente 4: Chief Risk Officer (CRO) con Poder de Veto (-25% Hard Floor)."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from src.risk_engine import RiskEngine


class RiskOfficerAgent:
    """Enforces the -25% worst-case annual loss guardrail, concentration caps, and stress limits."""

    agent_id = "AGENT_4_RISK_OFFICER"
    role_name = "Chief Risk Officer (CRO)"

    def __init__(self, risk_engine: RiskEngine | None = None) -> None:
        self.risk = risk_engine or RiskEngine()

    def run(
        self,
        df: pd.DataFrame,
        proposed_weights: Dict[str, float],
        current_drawdown_pct: float,
        instructions: Dict[str, Any],
    ) -> Dict[str, Any]:
        hp = instructions.get("execution_hyperparameters", {})
        pre_metrics = self.risk.compute_portfolio_risk_metrics(df, proposed_weights)
        approved_weights, post_metrics, intervention_notes = self.risk.enforce_risk_budget(
            df,
            proposed_weights,
            current_drawdown_pct=current_drawdown_pct,
            hyperparams=hp,
        )

        vetoed_or_adjusted = len(intervention_notes) > 0
        decision = "VETO_AJUSTADO" if vetoed_or_adjusted else "APROBADO"

        return {
            "agent_id": self.agent_id,
            "role": self.role_name,
            "status": "OK",
            "decision": decision,
            "pre_check_worst_annual_loss_pct": pre_metrics["worst_case_annual_loss_pct"],
            "post_check_worst_annual_loss_pct": post_metrics["worst_case_annual_loss_pct"],
            "approved_weights": approved_weights,
            "risk_metrics": post_metrics,
            "intervention_notes": intervention_notes,
            "summary": (
                f"Dictamen CRO: {decision}. Pérdida máxima proyectada (peor escenario anual): "
                f"{post_metrics['worst_case_annual_loss_pct']:.2f}% (límite -25.0%). "
                f"Volatilidad anualizada: {post_metrics['annualized_vol_pct']:.2f}% | "
                f"Riesgo Argentina: {post_metrics['argentina_risk_weight_pct']:.1f}%."
            ),
        }
