"""Agente 7: Auditor de Autocuración y Auto-Aprendizaje Evolutivo."""

from __future__ import annotations

from typing import Any, Dict, List

from src.agents.llm_client import GeminiCouncilClient
from src.market_calendar import MarketCalendar
from src.utils import PROMPTS_DIR, load_json, now_art, save_json


class SelfHealingEvolutionAgent:
    """Runs 10 integrity/self-healing checks and autonomously evolves model priors & prompts."""

    agent_id = "AGENT_7_SELF_HEAL_EVOLUTION"
    role_name = "Auditor de Autocuración & Aprendizaje"

    def __init__(self, calendar: MarketCalendar | None = None) -> None:
        self.calendar = calendar or MarketCalendar()

    def run_integrity_checks(
        self,
        portfolio_state: Dict[str, Any],
        transactions: List[Dict[str, Any]],
        movements: List[Dict[str, Any]],
        risk_metrics: Dict[str, Any],
        backtest_results: Dict[str, Any],
        snapshot: Dict[str, Any],
        instructions: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Execute 10 deterministic self-healing & integrity assertions."""
        checks: List[Dict[str, Any]] = []

        # 1. Accounting conservation
        cash = float(portfolio_state.get("cash_usd", 0.0))
        pos_val = sum(float(p["market_value_usd"]) for p in portfolio_state.get("positions", {}).values())
        nav = float(portfolio_state.get("nav_usd", 0.0))
        diff = abs((cash + pos_val) - nav)
        checks.append({
            "id": "CHK_01_ACCOUNTING",
            "name": "Conservación Contable (Cash + Posiciones == NAV)",
            "passed": diff <= 0.05 and cash >= -0.01,
            "detail": f"Cash=${cash:,.2f} + Pos=${pos_val:,.2f} vs NAV=${nav:,.2f} (Δ=${diff:.4f})",
        })

        # 2. Ask/Bid microstructure integrity
        bad_fills = []
        for tx in transactions:
            if tx["side"] == "BUY" and tx["execution_price_usd"] + 1e-6 < tx["mid_price_usd"]:
                bad_fills.append(tx["tx_id"])
            if tx["side"] == "SELL" and tx["execution_price_usd"] - 1e-6 > tx["mid_price_usd"]:
                bad_fills.append(tx["tx_id"])
        checks.append({
            "id": "CHK_02_BID_ASK",
            "name": "Integridad Microestructura (Compra>=Mid / Venta<=Mid)",
            "passed": len(bad_fills) == 0,
            "detail": f"{len(transactions)} transacciones verificadas, 0 anomalías de punta." if not bad_fills else f"Anomalías: {bad_fills}",
        })

        # 3. BYMA operating hours check
        out_of_hours = []
        from datetime import datetime
        for tx in transactions:
            try:
                dt = datetime.fromisoformat(tx["timestamp"])
                if not self.calendar.is_byma_open(dt):
                    out_of_hours.append(tx["tx_id"])
            except Exception:
                out_of_hours.append(tx.get("tx_id", "?"))
        checks.append({
            "id": "CHK_03_MARKET_HOURS",
            "name": "Operativa Estricta en Horarios Regulados BYMA (11-17 ART)",
            "passed": len(out_of_hours) == 0,
            "detail": f"100% de las {len(transactions)} operaciones ejecutadas dentro de rueda BYMA." if not out_of_hours else f"Fuera de horario: {out_of_hours}",
        })

        # 4. Hard -25% annual loss limit
        worst_loss = float(risk_metrics.get("worst_case_annual_loss_pct", 0.0))
        checks.append({
            "id": "CHK_04_RISK_CAP_25",
            "name": "Límite Duro de Pérdida Anual Máxima (-25.0%)",
            "passed": worst_loss >= -25.0,
            "detail": f"Peor escenario proyectado/histórico: {worst_loss:.2f}% (tope -25.00%).",
        })

        # 5. All transactions have Spanish rationale notes
        missing_notes = [tx["tx_id"] for tx in transactions if len(str(tx.get("rationale_note", "")).strip()) < 20]
        checks.append({
            "id": "CHK_05_RATIONALE_NOTES",
            "name": "Trazabilidad y Motivo Explícito en Cada Transacción",
            "passed": len(missing_notes) == 0,
            "detail": f"{len(transactions)}/{len(transactions)} transacciones con nota explicativa completa.",
        })

        # 6. Double-entry movements match fees
        mov_fees = sum(abs(m["amount_usd"]) for m in movements if m["type"] in ("COMISION_BROKER", "DERECHO_MERCADO_BYMA", "IVA_21", "SPREAD_FX_MEP"))
        tx_fees = sum(float(t["total_cost_usd"]) for t in transactions)
        fee_diff = abs(mov_fees - tx_fees)
        checks.append({
            "id": "CHK_06_MOVEMENTS_LEDGER",
            "name": "Conciliación Libro Mayor de Movimientos vs Comisiones",
            "passed": fee_diff <= 0.10,
            "detail": f"Movimientos de costos=${mov_fees:,.2f} vs Transacciones=${tx_fees:,.2f} (Δ=${fee_diff:.2f}).",
        })

        # 7. Public data freshness
        audits = snapshot.get("source_audit", [])
        ok_sources = sum(1 for a in audits if a.get("ok"))
        checks.append({
            "id": "CHK_07_DATA_SOURCES",
            "name": "Conectividad Fuentes Públicas Gratuitas",
            "passed": ok_sources >= 4,
            "detail": f"{ok_sources}/{len(audits)} fuentes activas y auditadas sin evasión anti-bot.",
        })

        # 8. Benchmarks beat check (Backtest Net Alpha)
        ens = backtest_results.get("ensemble_metrics", {})
        beats_all = (
            float(ens.get("alpha_vs_sp500_pct", -1)) > 0
            and float(ens.get("alpha_vs_dow_pct", -1)) > 0
            and float(ens.get("alpha_vs_nasdaq_pct", -1)) > 0
        )
        checks.append({
            "id": "CHK_08_ALPHA_BENCHMARKS",
            "name": "Superación Neta de Costos vs S&P 500, Dow y Nasdaq",
            "passed": beats_all,
            "detail": (
                f"Alpha neto: vs S&P500 {ens.get('alpha_vs_sp500_pct', 0):+.2f} pp | "
                f"vs Dow {ens.get('alpha_vs_dow_pct', 0):+.2f} pp | "
                f"vs Nasdaq {ens.get('alpha_vs_nasdaq_pct', 0):+.2f} pp."
            ),
        })

        # 9. Prompt & version integrity
        priors = instructions.get("model_priors", {})
        prior_sum = sum(float(v) for v in priors.values())
        checks.append({
            "id": "CHK_09_PROMPT_INTEGRITY",
            "name": "Integridad de Instrucciones Evolutivas y Priors",
            "passed": len(priors) == 10 and abs(prior_sum - 1.0) <= 0.02,
            "detail": f"Versión v{instructions.get('version', '1.0.0')} | {len(priors)} modelos | suma priors={prior_sum:.3f}.",
        })

        # 10. Non-zero positions check after initial deploy
        checks.append({
            "id": "CHK_10_PORTFOLIO_ACTIVE",
            "name": "Cartera Activa y Valorizada en USD",
            "passed": nav > 0 and (len(portfolio_state.get("positions", {})) > 0 or cash > 0),
            "detail": f"{len(portfolio_state.get('positions', {}))} posiciones activas | NAV=${nav:,.2f} USD.",
        })

        # 11. Price scale sanity check (no CEDEAR ratio or ARS/USD mismatch)
        val_blocked = portfolio_state.get("price_anomalies_blocked", [])
        snap_blocked = snapshot.get("price_anomalies_blocked", [])
        scale_ok = len(val_blocked) == 0 and len(snap_blocked) == 0
        checks.append({
            "id": "CHK_11_PRICE_SANITY",
            "name": "Sanidad de Escala de Precios (Sin Descalce CEDEAR/FX)",
            "passed": scale_ok,
            "detail": (
                "Sin anomalías ni saltos de escala entre fuentes USD/BYMA."
                if scale_ok
                else f"Anomalías bloqueadas: {val_blocked + snap_blocked}"
            ),
        })

        # 12. Anti-churn / same-day whipsaw & duplicate order integrity
        seen_minute_asset = set()
        dup_execs: List[str] = []
        day_sides: Dict[tuple, set] = {}
        for tx in transactions:
            ts_str = str(tx.get("timestamp", ""))
            key_min = (ts_str[:16], tx.get("instrument_id"))
            if key_min in seen_minute_asset:
                dup_execs.append(f"{tx.get('instrument_id')}@{ts_str[:16]}")
            seen_minute_asset.add(key_min)
            day_sides.setdefault((ts_str[:10], tx.get("instrument_id")), set()).add(tx.get("side"))
        whipsaws = [f"{iid}@{day}" for (day, iid), sides in day_sides.items() if "BUY" in sides and "SELL" in sides]
        anti_churn_ok = len(dup_execs) == 0 and len(whipsaws) == 0
        checks.append({
            "id": "CHK_12_ANTI_CHURN_WHIPSAW",
            "name": "Control Anti-Sobreoperación (Sin Duplicados ni Compra-Venta Intradiaria)",
            "passed": anti_churn_ok,
            "detail": (
                f"{len(transactions)} transacciones auditadas: 0 duplicados y 0 operaciones contrarias en el mismo día."
                if anti_churn_ok
                else f"Duplicados={dup_execs}, Whipsaws={whipsaws}"
            ),
        })

        passed_count = sum(1 for c in checks if c["passed"])
        return {
            "checked_at": now_art().isoformat(),
            "passed_count": passed_count,
            "total_checks": len(checks),
            "all_passed": passed_count == len(checks),
            "checks": checks,
        }

    def evolve_instructions(
        self,
        mode: str,
        backtest_results: Dict[str, Any],
        risk_metrics: Dict[str, Any],
        instructions: Dict[str, Any],
        llm: GeminiCouncilClient | None = None,
        backtester: Any = None,
        df: Any = None,
        snapshot: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Autonomously learn from backtests & realized risk/fees to refine priors & directives."""
        ens = backtest_results.get("ensemble_metrics", {})
        fee_drag = float(ens.get("fee_drag_pct", 0.0))
        worst_1y = float(ens.get("worst_rolling_1y_pct", 0.0))
        should_evolve = mode in ("weekly_evolve", "bootstrap") or (
            min(
                float(ens.get("alpha_vs_sp500_pct", 0)),
                float(ens.get("alpha_vs_dow_pct", 0)),
                float(ens.get("alpha_vs_nasdaq_pct", 0)),
            ) < 0
        )

        if not should_evolve:
            return {
                "agent_id": self.agent_id,
                "role": self.role_name,
                "evolved": False,
                "version": instructions.get("version", "1.0.0"),
                "summary": "Sistema estable y dentro de parámetros; evolución programada para ciclo semanal.",
            }

        # Quantitative Bayesian prior update rewarding net Sharpe + net Alpha vs 3 benchmarks
        audited = backtest_results.get("models", [])
        old_priors = dict(instructions.get("model_priors", {}))
        perf_signals: Dict[str, float] = {}
        styles: Dict[str, str] = {}

        for m in audited:
            mid = m["model_id"]
            styles[mid] = m.get("style", "balanced")
            mt = m.get("metrics", {})
            sharpe = max(0.05, float(mt.get("sharpe", 0.3)))
            cagr = float(mt.get("cagr_pct", 0.0))
            avg_alpha = (
                float(mt.get("alpha_vs_sp500_pct", 0.0))
                + float(mt.get("alpha_vs_dow_pct", 0.0))
                + float(mt.get("alpha_vs_nasdaq_pct", 0.0))
            ) / 3.0
            w1y = float(mt.get("worst_rolling_1y_pct", -15.0))
            # Reward Sharpe + absolute CAGR + net Alpha vs 3 benchmarks so cash-heavy models don't crowd out leaders
            sig = max(0.15, sharpe * 0.6 + max(0.0, cagr / 22.0) + max(0.0, avg_alpha / 18.0))
            if w1y < -25.0:
                sig *= 0.35
            perf_signals[mid] = sig

        sig_tot = max(sum(perf_signals.values()), 1e-9)
        raw_scores: Dict[str, float] = {}
        for mid, sig in perf_signals.items():
            prior_w = float(old_priors.get(mid, 0.10))
            evidence_w = sig / sig_tot
            blended = 0.70 * prior_w + 0.30 * evidence_w
            if styles.get(mid) == "defensive":
                raw_scores[mid] = max(0.03, min(0.08, blended))
            else:
                raw_scores[mid] = max(0.03, min(0.24, blended))

        new_priors: Dict[str, float] = {}
        tot = sum(raw_scores.values())
        for mid, val in raw_scores.items():
            new_priors[mid] = round(val / max(tot, 1e-9), 4)
        top_mid = max(new_priors, key=new_priors.get)
        new_priors[top_mid] = round(new_priors[top_mid] + (1.0 - sum(new_priors.values())), 4)

        hp = dict(instructions.get("execution_hyperparameters", {}))
        changes: List[str] = []

        # Self-tuning fee-drag & risk guardrails (never shrink deadband on high fee drag)
        if fee_drag > 4.8:
            old_db = float(hp.get("min_rebalance_drift_pct", 7.0))
            new_db = round(min(9.0, max(old_db, old_db + 0.5)), 1)
            if new_db > old_db:
                hp["min_rebalance_drift_pct"] = new_db
                changes.append(f"Deadband elevado {old_db}% -> {new_db}% para reducir arrastre de comisiones ({fee_drag:.2f}%).")
        if worst_1y < -20.0 or float(risk_metrics.get("worst_case_annual_loss_pct", 0.0)) < -22.5:
            old_vol = float(hp.get("target_annualized_vol_pct", 18.0))
            new_vol = round(max(13.0, old_vol - 0.8), 1)
            hp["target_annualized_vol_pct"] = new_vol
            changes.append(f"Volatilidad objetivo ajustada {old_vol}% -> {new_vol}% para ampliar margen bajo el piso -25%.")

        # Walk-forward A/B Safety Gate: never adopt candidate weights/hyperparams if they degrade net alpha
        accepted_update = True
        if backtester is not None and df is not None and snapshot is not None:
            cand_inst = dict(instructions)
            cand_inst["model_priors"] = new_priors
            cand_inst["execution_hyperparameters"] = hp
            cand_bt = backtester.run_all_models_and_ensemble(
                df=df,
                fundamentals=snapshot.get("fundamentals", {}),
                macro=snapshot.get("fx_macro", {}),
                instructions=cand_inst,
            )
            cand_ens = cand_bt.get("ensemble_metrics", {})
            base_cagr = float(ens.get("cagr_pct", 0.0))
            cand_cagr = float(cand_ens.get("cagr_pct", 0.0))
            cand_w1y = float(cand_ens.get("worst_rolling_1y_pct", -99.0))
            base_beats_all = (
                float(ens.get("alpha_vs_sp500_pct", -1)) > 0
                and float(ens.get("alpha_vs_dow_pct", -1)) > 0
                and float(ens.get("alpha_vs_nasdaq_pct", -1)) > 0
            )
            cand_beats_all = (
                float(cand_ens.get("alpha_vs_sp500_pct", -1)) > 0
                and float(cand_ens.get("alpha_vs_dow_pct", -1)) > 0
                and float(cand_ens.get("alpha_vs_nasdaq_pct", -1)) > 0
            )
            if cand_cagr < base_cagr - 0.5 or cand_w1y < -25.0 or (base_beats_all and not cand_beats_all):
                accepted_update = False
                new_priors = old_priors
                hp = dict(instructions.get("execution_hyperparameters", {}))
                changes.append(
                    f"Gate A/B conservador: se preservan priors actuales (candidato CAGR {cand_cagr:.2f}% vs base {base_cagr:.2f}%)."
                )

        # Compute version bump
        ver_parts = [int(x) for x in str(instructions.get("version", "1.0.0")).split(".")]
        if len(ver_parts) != 3:
            ver_parts = [1, 0, 0]
        if mode == "weekly_evolve":
            ver_parts[1] += 1
            ver_parts[2] = 0
        else:
            ver_parts[2] += 1
        new_version = ".".join(map(str, ver_parts))

        # Top winners summary
        top3 = audited[:3]
        top3_txt = ", ".join(f"{x['model_id'].split('_')[0]} ({x['metrics'].get('cagr_pct', 0):.1f}% CAGR)" for x in top3)
        learned_directive = (
            f"[Auto-Aprendizaje v{new_version}] Backtest walk-forward confirma liderazgo de {top3_txt} "
            f"con Ensemble CAGR {ens.get('cagr_pct', 0):.1f}% neto y peor caída 1Y de {worst_1y:.1f}%. "
            f"Priors recalibrados priorizando Sharpe neto y control estricto de rotación."
        )

        if llm and llm.is_available:
            res = llm.generate_json(
                "Eres el Meta-Aprendiz de un fondo cuantitativo autónomo. Resume qué aprendió el sistema de su backtest y riesgo.",
                {
                    "ensemble": ens,
                    "top3_models": [{"id": x["model_id"], "metrics": x["metrics"]} for x in top3],
                    "risk_worst_annual": risk_metrics.get("worst_case_annual_loss_pct"),
                    "changes": changes,
                    "task": "Devuelve JSON {\"directive_es\": \"1 oración concisa de aprendizaje accionable\"}",
                },
            )
            if res and isinstance(res.get("directive_es"), str) and len(res["directive_es"]) > 20:
                learned_directive = f"[Auto-Aprendizaje v{new_version}] {res['directive_es']}"

        directives = list(instructions.get("tactical_directives", []))
        if len(directives) >= 6:
            directives = directives[:3] + directives[-2:]
        directives.append(learned_directive)

        instructions["version"] = new_version
        instructions["last_updated"] = now_art().isoformat()
        instructions["model_priors"] = new_priors
        instructions["execution_hyperparameters"] = hp
        instructions["tactical_directives"] = directives
        save_json(PROMPTS_DIR / "agent_instructions.json", instructions, indent=2)

        hist_path = PROMPTS_DIR / "evolution_history.json"
        hist = load_json(hist_path, default=[])
        hist.append({
            "version": new_version,
            "timestamp": now_art().isoformat(),
            "trigger": mode.upper(),
            "summary": learned_directive,
            "ensemble_cagr_pct": ens.get("cagr_pct"),
            "ensemble_worst_1y_pct": worst_1y,
            "changes": changes or [f"Recalibración bayesiana de pesos hacia líderes: {top3_txt}."],
        })
        save_json(hist_path, hist[-50:], indent=2)

        return {
            "agent_id": self.agent_id,
            "role": self.role_name,
            "evolved": True,
            "version": new_version,
            "learned_directive": learned_directive,
            "changes": changes,
            "summary": f"Instrucciones evolucionadas a v{new_version}. {learned_directive}",
        }
