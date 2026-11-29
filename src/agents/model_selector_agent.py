"""Agente 1: Selector de Top 10 Modelos de Inversión."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from src.models.investment_models import TOP_10_MODELS


class ModelSelectorAgent:
    """Evaluates live signals from the Top 10 investment models and ranks conviction."""

    agent_id = "AGENT_1_MODEL_SELECTOR"
    role_name = "Selector de Top 10 Modelos"

    def run(self, df: pd.DataFrame, snapshot: Dict[str, Any], instructions: Dict[str, Any]) -> Dict[str, Any]:
        idx = len(df) - 1
        fundamentals = snapshot.get("fundamentals", {})
        macro = snapshot.get("fx_macro", {})
        priors = instructions.get("model_priors", {})

        proposals: List[Dict[str, Any]] = []
        for m in TOP_10_MODELS:
            weights = m.fn(df, idx, fundamentals, macro)
            top_holdings = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)[:4]
            cash_like = sum(w for k, w in weights.items() if k in ("BALANZ_AHORRO_USD", "CAUCION_USD_7D", "SHY"))
            proposals.append({
                "model_id": m.model_id,
                "name": m.name,
                "style": m.style,
                "description": m.description,
                "prior_weight": round(float(priors.get(m.model_id, 0.10)), 4),
                "cash_defensive_pct": round(cash_like * 100.0, 1),
                "top_holdings": [{"id": k, "weight_pct": round(v * 100.0, 1)} for k, v in top_holdings],
                "weights": weights,
            })

        return {
            "agent_id": self.agent_id,
            "role": self.role_name,
            "status": "OK",
            "total_models_evaluated": len(proposals),
            "proposals": proposals,
            "summary": f"Evaluados los {len(proposals)} modelos institucionales sobre precios reales al {df.index[-1].strftime('%Y-%m-%d')}.",
        }
