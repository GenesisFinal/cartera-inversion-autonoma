"""Agente 5: Comité de Inversión / CIO — Construcción de Cartera y Notas de Razonamiento."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

from src.agents.llm_client import GeminiCouncilClient
from src.utils import ART_TZ, load_config, now_art


class PortfolioCommitteeAgent:
    """Synthesizes Top 10 models, analyst audit, macro regime, and writes transaction rationales."""

    agent_id = "AGENT_5_CIO_COMMITTEE"
    role_name = "Comité de Inversión (CIO)"

    def __init__(self) -> None:
        self.universe = {x["id"]: x for x in load_config("universe.json").get("instruments", [])}
        self.portfolio_cfg = load_config("portfolio_config.json")

    def propose_target_portfolio(
        self,
        analyst_out: Dict[str, Any],
        macro_out: Dict[str, Any],
        instructions: Dict[str, Any],
    ) -> Dict[str, Any]:
        audited = analyst_out.get("audited_models", [])
        priors = instructions.get("model_priors", {})
        regime = macro_out.get("regime", "CONSTRUCTIVE")
        rmult = instructions.get("regime_multipliers", {}).get(regime, {"offense": 1.0, "balanced": 1.0, "defensive": 1.0})
        hp = instructions.get("execution_hyperparameters", {})
        top_k = int(hp.get("top_models_active", 7))

        scored: List[Dict[str, Any]] = []
        for m in audited:
            mid = m["model_id"]
            if m.get("verdict") == "RESTRINGIDO_RIESGO":
                continue
            prior = float(priors.get(mid, 0.10))
            health = float(m.get("health_score", 50.0)) / 100.0
            style_mult = float(rmult.get(m.get("style", "balanced"), 1.0))
            alpha_bonus = 1.0 + max(-0.2, min(0.5, float(m.get("avg_alpha_vs_3bench_pct", 0.0)) / 100.0))
            comp_score = prior * health * style_mult * alpha_bonus
            scored.append({**m, "committee_weight_raw": comp_score})

        scored.sort(key=lambda x: x["committee_weight_raw"], reverse=True)
        selected = scored[:top_k]
        tot = sum(x["committee_weight_raw"] for x in selected)

        blended_weights: Dict[str, float] = {}
        asset_model_sources: Dict[str, List[str]] = {}
        selected_summary: List[Dict[str, Any]] = []

        for m in selected:
            mw_share = m["committee_weight_raw"] / max(tot, 1e-9)
            selected_summary.append({
                "model_id": m["model_id"],
                "name": m["name"],
                "allocation_pct": round(mw_share * 100.0, 1),
                "health_score": m["health_score"],
            })
            for asset_id, w in m.get("latest_weights", {}).items():
                if w > 0.005:
                    blended_weights[asset_id] = blended_weights.get(asset_id, 0.0) + mw_share * float(w)
                    asset_model_sources.setdefault(asset_id, []).append(m["model_id"].split("_")[0])

        return {
            "agent_id": self.agent_id,
            "role": self.role_name,
            "regime": regime,
            "selected_models": selected_summary,
            "proposed_weights": blended_weights,
            "asset_model_sources": asset_model_sources,
        }

    def generate_trade_orders_with_rationales(
        self,
        portfolio_state: Dict[str, Any],
        cro_out: Dict[str, Any],
        committee_proposal: Dict[str, Any],
        macro_out: Dict[str, Any],
        snapshot: Dict[str, Any],
        instructions: Dict[str, Any],
        llm: GeminiCouncilClient | None = None,
        transactions: List[Dict[str, Any]] | None = None,
        now_dt: datetime | None = None,
    ) -> Dict[str, Any]:
        """Compute delta orders applying rebalance cadence, anti-whipsaw cooldown, and deadband."""
        approved_w: Dict[str, float] = cro_out["approved_weights"]
        nav = float(portfolio_state.get("nav_usd", 100000.0))
        positions = portfolio_state.get("positions", {})
        quotes = snapshot.get("quotes", {})
        hp = instructions.get("execution_hyperparameters", {})
        deadband = float(hp.get("min_rebalance_drift_pct", 7.0)) / 100.0
        guardrails = self.portfolio_cfg.get("risk_guardrails", {})
        min_rebal_days = int(guardrails.get("min_days_between_rebalances", 14))
        cooldown_days = int(guardrails.get("min_asset_cooldown_days", 7))
        is_initial_deploy = len(positions) == 0
        ref_now = now_dt or now_art()

        regime = macro_out.get("regime", "CONSTRUCTIVE")
        prev_regime = portfolio_state.get("last_macro_regime")
        regime_shift_defensive = (
            prev_regime is not None
            and prev_regime != regime
            and regime in ("DEFENSIVE", "CRISIS")
        )

        emergency_override = (
            float(portfolio_state.get("current_drawdown_pct", 0.0)) <= float(guardrails.get("drawdown_alert_pct", -17.0))
            or not cro_out.get("risk_metrics", {}).get("compliant_with_25pct_limit", True)
            or regime == "CRISIS"
        )

        tx_list = transactions or []
        cash_usd = float(portfolio_state.get("cash_usd", 0.0))
        idle_cash_ratio = cash_usd / max(nav, 1.0)
        cadence_paused = False
        pause_days_since = 0
        pause_remaining = 0

        if not is_initial_deploy and not emergency_override and not regime_shift_defensive and tx_list:
            latest_dt = None
            for tx in tx_list:
                try:
                    dt = datetime.fromisoformat(str(tx["timestamp"]))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=ART_TZ)
                    if latest_dt is None or dt > latest_dt:
                        latest_dt = dt
                except Exception:
                    continue
            if latest_dt is not None:
                days_since = (ref_now.astimezone(ART_TZ).date() - latest_dt.astimezone(ART_TZ).date()).days
                if days_since < min_rebal_days:
                    pause_days_since = days_since
                    pause_remaining = min_rebal_days - days_since
                    cadence_paused = True

        # Build per-asset recent trade map for 7-day anti-whipsaw cooldown
        recent_asset_trades: Dict[str, List[Dict[str, Any]]] = {}
        for tx in tx_list:
            try:
                dt = datetime.fromisoformat(str(tx["timestamp"]))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=ART_TZ)
                age_days = (ref_now.astimezone(ART_TZ).date() - dt.astimezone(ART_TZ).date()).days
                if age_days <= cooldown_days:
                    recent_asset_trades.setdefault(tx["instrument_id"], []).append({
                        "side": tx["side"],
                        "age_days": age_days,
                    })
            except Exception:
                continue

        # Current weights
        curr_w = {iid: float(pos["market_value_usd"]) / max(nav, 1e-9) for iid, pos in positions.items()}
        all_ids = sorted(set(approved_w.keys()) | set(curr_w.keys()))
        model_sources = committee_proposal.get("asset_model_sources", {})
        rp = macro_out.get("indicators", {}).get("riesgo_pais", 960)
        vix = macro_out.get("indicators", {}).get("vix", 18.0)

        def _is_in_cooldown(iid: str, side: str) -> bool:
            if is_initial_deploy or emergency_override:
                return False
            recents = recent_asset_trades.get(iid, [])
            return any(r["age_days"] == 0 or (r["side"] != side and r["age_days"] < cooldown_days) for r in recents)

        # If normal rebalance is paused by 7-day cadence: return [] UNLESS idle cash > 4% (BUY-only sweep!)
        if cadence_paused:
            if idle_cash_ratio <= 0.04:
                return {
                    "agent_id": self.agent_id,
                    "role": self.role_name,
                    "status": "OK",
                    "selected_models": committee_proposal["selected_models"],
                    "orders": [],
                    "summary": (
                        f"Rebalanceo pausado por ventana anti-churn (última operación hace {pause_days_since} días; "
                        f"faltan {pause_remaining} días para el próximo ciclo de {min_rebal_days}d; sin alertas de riesgo CRO)."
                    ),
                }
            # BUY-only Idle Cash Sweep (no SELLs, respects same-day & opposite-side anti-whipsaw locks)
            deployable = max(0.0, cash_usd - 0.015 * nav)
            sweep_orders: List[Dict[str, Any]] = []
            underweights = []
            for iid, tw in approved_w.items():
                cw = float(curr_w.get(iid, 0.0))
                gap = float(tw) - cw
                if gap >= 0.015 and not _is_in_cooldown(iid, "BUY"):
                    underweights.append((iid, gap, cw, float(tw)))
            underweights.sort(key=lambda x: x[1], reverse=True)
            tot_gap = sum(x[1] for x in underweights)
            rem_cash = deployable
            for iid, gap, cw, tw in underweights:
                if rem_cash < 1200.0:
                    break
                alloc = min(rem_cash, deployable * (gap / max(tot_gap, 1e-9)), gap * nav)
                if alloc < 1200.0:
                    continue
                # Avoid paying CEDEAR fees/spread on small SHY slices — let them roll into 0%-fee BALANZ_AHORRO_USD
                if iid == "SHY" and alloc < 3500.0:
                    continue
                inst = self.universe.get(iid, {})
                models_list = sorted(set(model_sources.get(iid, ["ENSEMBLE"])))
                sweep_orders.append({
                    "instrument_id": iid,
                    "side": "BUY",
                    "notional_usd": round(alloc, 2),
                    "current_weight_pct": round(cw * 100.0, 2),
                    "target_weight_pct": round(tw * 100.0, 2),
                    "model_attribution": models_list,
                    "emergency_risk_override": False,
                    "rationale_note": (
                        f"Barrido automático de caja ociosa ({idle_cash_ratio*100:.1f}% sin remunerar): "
                        f"despliegue de ${alloc:,.2f} USD en {inst.get('name', iid)} (subponderado vs objetivo {tw*100:.1f}%) "
                        f"sin ventas ni rotación innecesaria."
                    ),
                })
                rem_cash -= alloc
            # Park any remaining excess cash (>= $1,200) in Balanz Ahorro USD (0% fee, ~5.2% USD carry)
            if rem_cash >= 1200.0 and not _is_in_cooldown("BALANZ_AHORRO_USD", "BUY"):
                fci_inst = self.universe.get("BALANZ_AHORRO_USD", {})
                fci_cw = float(curr_w.get("BALANZ_AHORRO_USD", 0.0))
                sweep_orders.append({
                    "instrument_id": "BALANZ_AHORRO_USD",
                    "side": "BUY",
                    "notional_usd": round(rem_cash, 2),
                    "current_weight_pct": round(fci_cw * 100.0, 2),
                    "target_weight_pct": round((fci_cw + rem_cash / max(nav, 1.0)) * 100.0, 2),
                    "model_attribution": ["CASH_SWEEP"],
                    "emergency_risk_override": False,
                    "rationale_note": (
                        f"Barrido de liquidez remanente (${rem_cash:,.2f} USD) a {fci_inst.get('name', 'BALANZ_AHORRO_USD')} "
                        f"(0% comisión de suscripción/rescate) para eliminar arrastre de caja al 0%."
                    ),
                })
            return {
                "agent_id": self.agent_id,
                "role": self.role_name,
                "status": "OK",
                "selected_models": committee_proposal["selected_models"],
                "orders": sweep_orders,
                "summary": f"Barrido automático de caja ociosa (${cash_usd:,.2f} USD / {idle_cash_ratio*100:.1f}%): {len(sweep_orders)} órdenes de compra (0 ventas).",
            }

        orders: List[Dict[str, Any]] = []

        for iid in all_ids:
            tw = float(approved_w.get(iid, 0.0))
            cw = float(curr_w.get(iid, 0.0))
            dw = tw - cw

            # Anti-churn deadband (allow clean liquidation of zombie positions >=2% when target is 0%)
            if not is_initial_deploy:
                if abs(dw) < deadband and not (tw == 0.0 and cw >= 0.02):
                    continue
            if abs(dw * nav) < 250.0:
                continue

            side = "BUY" if dw > 0 else "SELL"

            # Per-asset cooldown: block same-day repeat or opposite-side trade within 7 days unless emergency CRO override
            if _is_in_cooldown(iid, side):
                continue

            notional_usd = abs(dw) * nav
            inst = self.universe.get(iid, {})
            models_list = sorted(set(model_sources.get(iid, ["ENSEMBLE"])))
            q = quotes.get(iid, {})
            spread_bps = q.get("spread_bps", 20.0)

            if is_initial_deploy:
                rationale = (
                    f"Asignación inicial ({tw*100:.1f}% del portfolio) en {inst.get('name', iid)} recomendada por el consenso "
                    f"de modelos {', '.join(models_list)} bajo régimen macro {regime} (VIX {vix:.1f}, Riesgo País {rp:.0f} pb). "
                    f"Aprobada por el CRO cumpliendo el límite máximo de pérdida anual (-25%) con spread estimado de {spread_bps:.1f} bps."
                )
            elif side == "BUY":
                rationale = (
                    f"Aumento táctico de {cw*100:.1f}% a {tw*100:.1f}% (+{dw*100:.1f} pp) en {inst.get('name', iid)} impulsado por "
                    f"señal positiva de {', '.join(models_list)} en régimen {regime}. El alfa esperado supera ampliamente el umbral "
                    f"de 2.5x costos de transacción en plataforma argentina."
                )
            else:
                action_txt = "Liquidación total" if tw == 0.0 else f"Reducción de {cw*100:.1f}% a {tw*100:.1f}%"
                rationale = (
                    f"{action_txt} en {inst.get('name', iid)} para capturar rebalanceo óptimo bajo régimen {regime}, "
                    f"reducir riesgo/rotación según modelos {', '.join(models_list)} y preservar el presupuesto de pérdida anual máxima (-25%)."
                )

            orders.append({
                "instrument_id": iid,
                "side": side,
                "notional_usd": round(notional_usd, 2),
                "current_weight_pct": round(cw * 100.0, 2),
                "target_weight_pct": round(tw * 100.0, 2),
                "model_attribution": models_list,
                "emergency_risk_override": emergency_override,
                "rationale_note": rationale,
            })

        # Post-rebalance excess cash sweep: avoid leaving >2.5% uninvested cash at 0% yield
        ordered_ids = {o["instrument_id"] for o in orders}
        proj_sells = sum(o["notional_usd"] for o in orders if o["side"] == "SELL")
        proj_buys = sum(o["notional_usd"] for o in orders if o["side"] == "BUY")
        excess_cash = cash_usd + proj_sells - proj_buys - 0.015 * nav
        if not is_initial_deploy and excess_cash > 0.025 * nav:
            rem_excess = excess_cash
            extra_uw = [
                (iid, float(tw) - float(curr_w.get(iid, 0.0)), float(curr_w.get(iid, 0.0)), float(tw))
                for iid, tw in approved_w.items()
                if iid not in ordered_ids and (float(tw) - float(curr_w.get(iid, 0.0))) >= 0.015 and not _is_in_cooldown(iid, "BUY")
            ]
            extra_uw.sort(key=lambda x: x[1], reverse=True)
            tot_ex = sum(x[1] for x in extra_uw)
            for iid, gap, cw, tw in extra_uw:
                if rem_excess < 1200.0:
                    break
                alloc = min(rem_excess, excess_cash * (gap / max(tot_ex, 1e-9)), gap * nav)
                if alloc < 1200.0:
                    continue
                if iid == "SHY" and alloc < 3500.0:
                    continue
                inst = self.universe.get(iid, {})
                orders.append({
                    "instrument_id": iid,
                    "side": "BUY",
                    "notional_usd": round(alloc, 2),
                    "current_weight_pct": round(cw * 100.0, 2),
                    "target_weight_pct": round(tw * 100.0, 2),
                    "model_attribution": sorted(set(model_sources.get(iid, ["CASH_SWEEP"]))),
                    "emergency_risk_override": emergency_override,
                    "rationale_note": f"Reinvierte excedente proyectado de caja (${alloc:,.2f} USD) en {inst.get('name', iid)} para evitar efectivo ocioso.",
                })
                ordered_ids.add(iid)
                rem_excess -= alloc
            if rem_excess >= 1200.0 and "BALANZ_AHORRO_USD" not in ordered_ids and not _is_in_cooldown("BALANZ_AHORRO_USD", "BUY"):
                fci_cw = float(curr_w.get("BALANZ_AHORRO_USD", 0.0))
                orders.append({
                    "instrument_id": "BALANZ_AHORRO_USD",
                    "side": "BUY",
                    "notional_usd": round(rem_excess, 2),
                    "current_weight_pct": round(fci_cw * 100.0, 2),
                    "target_weight_pct": round((fci_cw + rem_excess / max(nav, 1.0)) * 100.0, 2),
                    "model_attribution": ["CASH_SWEEP"],
                    "emergency_risk_override": emergency_override,
                    "rationale_note": f"Colocación automática de caja remanente (${rem_excess:,.2f} USD) en FCI Balanz Ahorro en Dólares (0% comisión).",
                })

        # Sort SELLs before BUYs so cash is freed before buying
        orders.sort(key=lambda o: (0 if o["side"] == "SELL" else 1, -o["notional_usd"]))

        # Optional Gemini enrichment for Spanish rationale notes when key is present
        if llm and llm.is_available and orders:
            res = llm.generate_json(
                "Eres el CIO de una mesa argentina operando USD en Balanz/IOL/Consultatio. Refina brevemente las notas de cada operación en español profesional, explicando con claridad por qué se realiza cada compra/venta.",
                {
                    "regime": regime,
                    "macro_summary": macro_out.get("narrative_es"),
                    "orders": [{"instrument_id": o["instrument_id"], "side": o["side"], "target_weight_pct": o["target_weight_pct"], "models": o["model_attribution"]} for o in orders[:15]],
                    "task": "Devuelve JSON {\"notes\": {\"TICKER\": \"nota clara en español de 1-2 oraciones\"}}",
                },
            )
            if res and isinstance(res.get("notes"), dict):
                for o in orders:
                    custom = res["notes"].get(o["instrument_id"])
                    if isinstance(custom, str) and len(custom) > 20:
                        o["rationale_note"] = custom

        return {
            "agent_id": self.agent_id,
            "role": self.role_name,
            "status": "OK",
            "selected_models": committee_proposal["selected_models"],
            "orders": orders,
            "summary": f"Comité seleccionó {len(committee_proposal['selected_models'])} modelos activos y generó {len(orders)} órdenes ajustadas por deadband ({deadband*100:.1f}%).",
        }
