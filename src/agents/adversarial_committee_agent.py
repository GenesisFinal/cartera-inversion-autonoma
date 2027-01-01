"""Agente 8: Comité de Inversión Adversarial (4 Mandatos & Filtro Rendimiento/Riesgo)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from src.agents.llm_client import GeminiCouncilClient
from src.risk_engine import RiskEngine
from src.utils import ROOT_DIR, load_config


class AdversarialCommitteeAgent:
    """Filters discretionary orders using 4 opposing mandates to improve return/risk and curb behavioral biases."""

    agent_id = "AGENT_8_ADVERSARIAL_COMMITTEE"
    role_name = "Comité Adversarial (4 Mandatos & Anti-Sesgos)"

    def __init__(self, portfolio_cfg: Dict[str, Any] | None = None, risk_engine: RiskEngine | None = None) -> None:
        self.cfg = portfolio_cfg or load_config("portfolio_config.json")
        self.risk = risk_engine or RiskEngine(self.cfg)
        self.guardrails = self.cfg.get("risk_guardrails", {})

    def _load_workspace_bridge(self) -> Dict[str, Any]:
        """Load links and latest synthesis from committee/ if available locally (safe on GitHub Actions)."""
        bridge: Dict[str, Any] = {}
        ws_path = ROOT_DIR / "committee" / "workspace_ids.json"
        if ws_path.exists():
            try:
                ws = json.loads(ws_path.read_text(encoding="utf-8"))
                bridge["doc_url"] = ws.get("last_doc_url", "")
                bridge["sheet_url"] = ws.get("spreadsheet_url", "")
                bridge["last_committee_date"] = ws.get("last_committee_date", "")
            except Exception:
                pass
        memos_dir = ROOT_DIR / "committee" / "memos"
        if memos_dir.exists():
            try:
                memo_files = sorted(memos_dir.glob("*_comite.json"))
                if memo_files:
                    latest = json.loads(memo_files[-1].read_text(encoding="utf-8"))
                    syn = latest.get("synthesis", {})
                    bridge["last_deep_verdict"] = syn.get("veredicto", "")
                    bridge["last_deep_bias"] = syn.get("sesgo_principal_detectado", "")
                    bridge["last_deep_premortem"] = syn.get("premortem_resumen", "")
            except Exception:
                pass
        return bridge

    def run(
        self,
        portfolio_state: Dict[str, Any],
        orders: List[Dict[str, Any]],
        cro_out: Dict[str, Any],
        macro_out: Dict[str, Any],
        snapshot: Dict[str, Any],
        instructions: Dict[str, Any],
        transactions: List[Dict[str, Any]] | None = None,
        llm: GeminiCouncilClient | None = None,
        mode: str = "market_run",
    ) -> Dict[str, Any]:
        nav = max(float(portfolio_state.get("nav_usd", 100000.0)), 1.0)
        cash_usd = float(portfolio_state.get("cash_usd", 0.0))
        cash_pct = (cash_usd / nav) * 100.0

        vol_by_broker = portfolio_state.get("monthly_volume_by_broker_usd", {})
        monthly_vol = sum(float(v) for v in vol_by_broker.values())
        monthly_turnover_pct = (monthly_vol / nav) * 100.0

        hp = instructions.get("execution_hyperparameters", {})
        max_eff_tech_pct = float(hp.get("max_effective_tech_weight_pct", self.guardrails.get("max_effective_tech_weight_pct", 45.0)))
        max_turnover_pct = float(hp.get("max_monthly_turnover_pct", self.guardrails.get("max_monthly_turnover_pct", 80.0)))

        # Pre-trade weights and look-through exposures
        curr_weights = {
            iid: float(pos.get("market_value_usd", 0.0)) / nav
            for iid, pos in portfolio_state.get("positions", {}).items()
            if float(pos.get("market_value_usd", 0.0)) > 0
        }
        lt = self.risk.compute_look_through_exposures(curr_weights)

        fx = snapshot.get("fx_macro", {})
        us10y = float(fx.get("us10y_yield", macro_out.get("indicators", {}).get("us10y", 4.5)))
        vix = float(fx.get("vix", macro_out.get("indicators", {}).get("vix", 18.0)))
        rp = float(fx.get("riesgo_pais", macro_out.get("indicators", {}).get("riesgo_pais", 800.0)))
        canje_pct = float(fx.get("canje_ccl_mep_pct", 0.0))
        regime = str(macro_out.get("regime", "NEUTRAL"))

        worst_loss = float(cro_out.get("risk_metrics", {}).get("worst_case_annual_loss_pct", 0.0))
        cum_fees = float(portfolio_state.get("cumulative_fees_usd", 0.0))

        # Active return/risk order filter
        approved_orders: List[Dict[str, Any]] = []
        blocked_orders: List[Dict[str, Any]] = []
        filter_notes: List[str] = []

        overtrading_active = monthly_turnover_pct > max_turnover_pct
        macro_stress = (vix >= 25.0) or (us10y >= 5.50 and vix >= 21.0) or (regime in ("DEFENSIVE", "CRISIS"))
        tech_room_pct = max(0.0, max_eff_tech_pct - lt["tech_effective_pct"])
        running_tech_pct = lt["tech_effective_pct"]

        for ord_in in orders:
            order = dict(ord_in)
            iid = str(order.get("instrument_id", ""))
            side = str(order.get("side", "BUY")).upper()
            notional = float(order.get("notional_usd", 0.0))
            is_emergency = bool(order.get("emergency_risk_override", False))

            # Never block or reduce emergency CRO risk cuts
            if is_emergency:
                approved_orders.append(order)
                continue

            # Rule 1: Overtrading brake (monthly turnover > max_turnover_pct)
            if overtrading_active:
                is_zero_fee_park = (side == "BUY" and iid == "BALANZ_AHORRO_USD" and cash_pct > 4.0)
                if not is_zero_fee_park:
                    blocked_orders.append({
                        **order,
                        "blocked_reason": f"Freno anti-overtrading: rotación mensual {monthly_turnover_pct:.1f}% > tope {max_turnover_pct:.0f}%.",
                    })
                    filter_notes.append(
                        f"Diferida {side} {iid} (${notional:,.0f}): rotación mensual {monthly_turnover_pct:.1f}% supera el tope {max_turnover_pct:.0f}%."
                    )
                    continue

            # Rule 2: Look-through Tech cap on discretionary BUYs (using real TECH_WEIGHT_MAP factors)
            tech_factor = RiskEngine.TECH_WEIGHT_MAP.get(iid, 0.0)
            if side == "BUY" and tech_factor > 0.0:
                delta_pct = (notional / nav) * 100.0 * tech_factor
                if running_tech_pct >= max_eff_tech_pct:
                    blocked_orders.append({
                        **order,
                        "blocked_reason": f"Tope look-through Tech alcanzado ({running_tech_pct:.1f}% >= {max_eff_tech_pct:.0f}%).",
                    })
                    filter_notes.append(
                        f"Bloqueada BUY {iid} (${notional:,.0f}): Tech efectivo ya está en {running_tech_pct:.1f}% (tope {max_eff_tech_pct:.0f}%)."
                    )
                    continue
                if running_tech_pct + delta_pct > max_eff_tech_pct:
                    allowed_eff_pct = max_eff_tech_pct - running_tech_pct
                    allowed_notional = round((allowed_eff_pct / (100.0 * tech_factor)) * nav, 2)
                    if allowed_notional < 250.0:
                        blocked_orders.append({
                            **order,
                            "blocked_reason": f"Margen Tech insuficiente (${allowed_notional:,.0f} < $250).",
                        })
                        filter_notes.append(f"Bloqueada BUY {iid}: margen Tech look-through < $250.")
                        continue
                    filter_notes.append(
                        f"Recortada BUY {iid} de ${notional:,.0f} a ${allowed_notional:,.0f} para respetar tope Tech {max_eff_tech_pct:.0f}%."
                    )
                    order["notional_usd"] = allowed_notional
                    notional = allowed_notional
                    delta_pct = allowed_eff_pct
                running_tech_pct += delta_pct

            # Rule 3: Macro caution scaling when US10Y >= 5.10% or VIX >= 25.0
            if macro_stress and side == "BUY" and iid not in {"BALANZ_AHORRO_USD", "CAUCION_USD_7D", "SHY", "GLD"}:
                scaled = round(notional * 0.5, 2)
                if scaled >= 250.0:
                    filter_notes.append(
                        f"Escalada 50% BUY {iid} (${notional:,.0f} → ${scaled:,.0f}) por estrés macro (US10Y {us10y:.2f}% / VIX {vix:.1f})."
                    )
                    order["notional_usd"] = scaled
                    notional = scaled

            approved_orders.append(order)

        # Build 4 opposing mandate votes
        if macro_stress:
            macro_vote = "DIFERIR"
            macro_reason = f"Tasas/volatilidad exigentes (US10Y {us10y:.2f}%, VIX {vix:.1f}, RP {rp:.0f} pb, canje {canje_pct:.2f}%)."
        elif regime in ("RISK_ON", "CONSTRUCTIVE"):
            macro_vote = "APROBAR"
            macro_reason = f"Régimen {regime} favorable con VIX {vix:.1f} y US10Y {us10y:.2f}%."
        else:
            macro_vote = "APROBAR_CON_CONDICIONES"
            macro_reason = f"Régimen {regime}: despliegue gradual cuidando tasas ({us10y:.2f}%) y RP ({rp:.0f} pb)."

        if cash_pct > 6.0 and not overtrading_active:
            fund_vote = "APROBAR_CON_CONDICIONES"
            fund_reason = f"Caja ociosa {cash_pct:.1f}% genera costo de oportunidad; priorizar activos de calidad fuera de Tech si supera costos."
        elif overtrading_active:
            fund_vote = "DIFERIR"
            fund_reason = f"Sin ventaja fundamental clara que compense rotación acumulada de {monthly_turnover_pct:.1f}%."
        else:
            fund_vote = "APROBAR"
            fund_reason = f"Asignación balanceada sin arrastre excesivo de caja ({cash_pct:.1f}%)."

        if lt["tech_effective_pct"] > max_eff_tech_pct or overtrading_active:
            risk_vote = "DIFERIR"
            risk_reason = (
                f"Tech look-through {lt['tech_effective_pct']:.1f}% (tope {max_eff_tech_pct:.0f}%), "
                f"Argentina total {lt['argentina_total_exposure_pct']:.1f}% (crédito {lt['argentina_credit_pct']:.1f}% + liq. local {lt['argentina_local_liquidity_pct']:.1f}%), "
                f"rotación {monthly_turnover_pct:.1f}%."
            )
        elif worst_loss <= -22.5:
            risk_vote = "APROBAR_CON_CONDICIONES"
            risk_reason = f"Peor escenario anual {worst_loss:.2f}% cerca del límite -25.0%; mantener margen defensivo."
        else:
            risk_vote = "APROBAR"
            risk_reason = (
                f"Riesgo controlado (peor 1Y {worst_loss:.2f}%, Tech {lt['tech_effective_pct']:.1f}%, "
                f"Arg total {lt['argentina_total_exposure_pct']:.1f}%)."
            )

        if overtrading_active:
            devil_vote = "RECHAZAR"
            devil_reason = f"Action bias activo: rotación {monthly_turnover_pct:.1f}% y USD {cum_fees:,.2f} en comisiones sin mejora neta garantizada."
            sesgo_principal = f"Action Bias / Overtrading (rotación mensual {monthly_turnover_pct:.1f}%, comisiones USD {cum_fees:,.2f})"
        elif lt["tech_effective_pct"] > max_eff_tech_pct:
            devil_vote = "RECHAZAR"
            devil_reason = f"Ilusión de diversificación: {lt['tech_effective_pct']:.1f}% efectivo concentrado en Tech vía ETFs + acciones."
            sesgo_principal = f"Ilusión de Diversificación Tech ({lt['tech_effective_pct']:.1f}% efectivo vs tope {max_eff_tech_pct:.0f}%)"
        elif lt["argentina_total_exposure_pct"] >= 30.0:
            devil_vote = "DIFERIR"
            devil_reason = f"Home bias elevado: exposición total Argentina {lt['argentina_total_exposure_pct']:.1f}%."
            sesgo_principal = f"Home Bias Argentina ({lt['argentina_total_exposure_pct']:.1f}% exposición total)"
        else:
            devil_vote = "APROBAR_CON_CONDICIONES"
            devil_reason = "Sin sesgo extremo bloqueante; exigir trigger claro de invalidación antes de ampliar riesgo."
            sesgo_principal = "Riesgo de complacencia (sin sesgo crítico activo)"

        votes = [
            {"mandato": "Macro AR / EE.UU.", "postura": macro_vote, "razon": macro_reason},
            {"mandato": "Fundamental", "postura": fund_vote, "razon": fund_reason},
            {"mandato": "Riesgo y Costos", "postura": risk_vote, "razon": risk_reason},
            {"mandato": "Abogado del Diablo", "postura": devil_vote, "razon": devil_reason},
        ]

        # Overall verdict
        if orders and len(approved_orders) == 0 and len(blocked_orders) > 0:
            verdict = "DIFERIR"
        elif len(blocked_orders) > 0 or len(filter_notes) > 0:
            verdict = "APROBAR_CON_CONDICIONES"
        elif overtrading_active or lt["tech_effective_pct"] > max_eff_tech_pct:
            verdict = "DIFERIR"
        elif macro_stress or worst_loss <= -22.5:
            verdict = "APROBAR_CON_CONDICIONES"
        else:
            verdict = "APROBAR"

        premortem = (
            f"Pre-Mortem 12m: si un alza de tasas (desde US10Y {us10y:.2f}%) golpea Tech "
            f"({lt['tech_effective_pct']:.1f}% efectivo) junto con estrés local (RP {rp:.0f} pb, "
            f"Arg total {lt['argentina_total_exposure_pct']:.1f}%) y rotación elevada ({monthly_turnover_pct:.1f}%), "
            f"el drawdown podría acercarse al piso duro de -21%/-25%."
        )

        # Optional LLM polish (never overrides deterministic order filters)
        if llm and llm.is_available and mode in ("market_run", "weekly_evolve"):
            try:
                enriched = llm.generate_json(
                    "Sos el Presidente del Comité Adversarial de una cartera USD personal. Devolvé JSON con 'sesgo_principal' y 'premortem_resumen' concisos en español.",
                    {
                        "verdict": verdict,
                        "turnover_pct": round(monthly_turnover_pct, 1),
                        "look_through": lt,
                        "us10y": us10y,
                        "vix": vix,
                        "riesgo_pais": rp,
                    },
                )
                if enriched and isinstance(enriched.get("premortem_resumen"), str) and enriched["premortem_resumen"].strip():
                    premortem = enriched["premortem_resumen"].strip()
            except Exception:
                pass

        bridge = self._load_workspace_bridge()
        summary = (
            f"Veredicto {verdict} | Tech efectivo {lt['tech_effective_pct']:.1f}% (tope {max_eff_tech_pct:.0f}%) | "
            f"Arg total {lt['argentina_total_exposure_pct']:.1f}% | Rotación {monthly_turnover_pct:.1f}% (tope {max_turnover_pct:.0f}%) | "
            f"Órdenes aprobadas: {len(approved_orders)}/{len(orders)}."
        )

        return {
            "agent_id": self.agent_id,
            "role": self.role_name,
            "status": "OK",
            "verdict": verdict,
            "votes": votes,
            "look_through_exposures": lt,
            "monthly_turnover_pct": round(monthly_turnover_pct, 2),
            "max_effective_tech_weight_pct": max_eff_tech_pct,
            "max_monthly_turnover_pct": max_turnover_pct,
            "cash_pct": round(cash_pct, 2),
            "sesgo_principal": sesgo_principal,
            "premortem_resumen": premortem,
            "approved_orders": approved_orders,
            "blocked_orders": blocked_orders,
            "filter_notes": filter_notes,
            "workspace_links": bridge,
            "summary": summary,
        }
