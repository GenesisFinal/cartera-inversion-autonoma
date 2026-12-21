#!/usr/bin/env python3
"""Diagnóstico cuantitativo determinista para el Comité de Inversión Adversarial."""
import argparse
import json
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CONFIG_DIR = BASE_DIR / "config"
PROMPTS_DIR = BASE_DIR / "prompts"
OUT_DIR = Path(__file__).resolve().parent

DEFAULT_PROPOSAL = (
    "Revisión semanal integral: qué hacer con el 11,05% de caja ociosa, "
    "el solapamiento en Big Tech (XLK+QQQ+AAPL+SPY) y el nivel de rotación/costos de diciembre."
)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def build_dossier(proposal: str) -> dict:
    ps = load_json(DATA_DIR / "portfolio_state.json")
    dd = load_json(DATA_DIR / "dashboard_data.json")
    cl = load_json(DATA_DIR / "council_log.json")
    txs = load_json(DATA_DIR / "transactions.json")
    cfg = load_json(CONFIG_DIR / "portfolio_config.json")
    instr = load_json(PROMPTS_DIR / "agent_instructions.json")

    nav = float(ps["nav_usd"])
    cash = float(ps["cash_usd"])
    cash_pct = (cash / nav * 100.0) if nav > 0 else 0.0
    vol_by_broker = ps.get("monthly_volume_by_broker_usd", {})
    total_monthly_vol = sum(float(v) for v in vol_by_broker.values())
    turnover_pct = (total_monthly_vol / nav * 100.0) if nav > 0 else 0.0

    positions = []
    pos_map = ps.get("positions", {})
    for pid, p in pos_map.items():
        positions.append({
            "id": pid,
            "name": p.get("name", pid),
            "asset_class": p.get("asset_class", ""),
            "broker": p.get("broker", ""),
            "market_value_usd": round(float(p.get("market_value_usd", 0.0)), 2),
            "weight_pct": round(float(p.get("weight_pct", 0.0)), 2),
            "unrealized_pnl_usd": round(float(p.get("unrealized_pnl_usd", 0.0)), 2),
            "unrealized_pnl_pct": round(float(p.get("unrealized_pnl_pct", 0.0)), 2),
            "models": p.get("models", []),
        })
    positions.sort(key=lambda x: x["weight_pct"], reverse=True)

    def w(tid: str) -> float:
        return float(pos_map.get(tid, {}).get("weight_pct", 0.0))

    # Look-through sector & Argentina exposure
    tech_effective_pct = round(w("XLK") + w("QQQ") + w("AAPL") + 0.32 * w("SPY"), 2)
    fin_effective_pct = round(w("XLF") + w("JPM") + w("V") + 0.13 * w("SPY"), 2)
    health_effective_pct = round(w("XLV") + w("LLY") + 0.11 * w("SPY"), 2)
    arg_real_pct = round(w("YMCHO") + w("BALANZ_AHORRO_USD"), 2)

    rm = dd.get("risk_metrics", {})
    arg_risk_metrics_pct = float(rm.get("argentina_risk_weight_pct", 0.0))
    cro_agent = next((a for a in cl.get("agents", []) if a.get("id") == "AGENT_4_RISK_OFFICER"), {})
    macro_agent = next((a for a in cl.get("agents", []) if a.get("id") == "AGENT_3_MACRO_SENTIMENT"), {})

    # Extract recent transactions summary
    recent_txs = []
    for tx in (txs[-8:] if isinstance(txs, list) else []):
        recent_txs.append({
            "date": str(tx.get("timestamp", ""))[:10],
            "side": tx.get("side"),
            "instrument": tx.get("instrument_id"),
            "broker": tx.get("broker"),
            "gross_usd": round(float(tx.get("gross_usd", 0.0)), 2),
        })

    fx = dd.get("fx_macro", {})
    guardrails = cfg.get("risk_guardrails", {})
    exec_hp = instr.get("execution_hyperparameters", {})

    # Check deadband / sweep rules
    cash_sweep_threshold_pct = 4.0
    excess_cash_pct = round(max(0.0, cash_pct - cash_sweep_threshold_pct), 2)

    dossier = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "date": datetime.now().strftime("%Y-%m-%d"),
        "portfolio_name": ps.get("portfolio_name", ""),
        "proposal": proposal,
        "summary": {
            "initial_capital_usd": round(float(ps.get("initial_capital_usd", 100000.0)), 2),
            "nav_usd": round(nav, 2),
            "positions_value_usd": round(float(ps.get("positions_value_usd", 0.0)), 2),
            "cash_usd": round(cash, 2),
            "cash_pct": round(cash_pct, 2),
            "cash_sweep_rule_pct": cash_sweep_threshold_pct,
            "excess_cash_pct": excess_cash_pct,
            "total_return_pct": round(float(ps.get("total_return_pct", 0.0)), 2),
            "current_drawdown_pct": round(float(ps.get("current_drawdown_pct", 0.0)), 2),
            "unrealized_pnl_usd": round(float(ps.get("unrealized_pnl_usd", 0.0)), 2),
            "realized_pnl_usd": round(float(ps.get("realized_pnl_usd", 0.0)), 2),
            "cumulative_fees_usd": round(float(ps.get("cumulative_fees_usd", 0.0)), 2),
            "monthly_volume_usd": round(total_monthly_vol, 2),
            "monthly_volume_by_broker_usd": vol_by_broker,
            "monthly_turnover_pct": round(turnover_pct, 2),
            "positions_count": len(positions),
            "tx_count_total": len(txs) if isinstance(txs, list) else 0,
            "last_macro_regime": ps.get("last_macro_regime", macro_agent.get("regime", "UNKNOWN")),
        },
        "positions": positions,
        "look_through_overlap": {
            "tech_effective_pct": tech_effective_pct,
            "tech_components": "XLK + QQQ + AAPL + 0.32 * SPY",
            "financials_payments_effective_pct": fin_effective_pct,
            "financials_components": "XLF + JPM + V + 0.13 * SPY",
            "healthcare_effective_pct": health_effective_pct,
            "healthcare_components": "XLV + LLY + 0.11 * SPY",
            "argentina_real_pct": arg_real_pct,
            "argentina_components": "YMCHO + BALANZ_AHORRO_USD",
            "argentina_risk_metrics_pct": round(arg_risk_metrics_pct, 2),
            "argentina_council_log_note": cro_agent.get("summary", ""),
            "discrepancy_alert": (
                f"Discrepancia de medición en Riesgo Argentina: real (YMCHO + BALANZ_AHORRO_USD) = {arg_real_pct:.2f}% "
                f"vs risk_metrics.argentina_risk_weight_pct = {arg_risk_metrics_pct:.2f}% "
                f"vs council_log CRO = 0.0%."
            ),
        },
        "fx_macro": fx,
        "macro_council_snapshot": {
            "regime": macro_agent.get("regime", ""),
            "summary": macro_agent.get("summary", ""),
            "narrative_es": macro_agent.get("narrative_es", ""),
            "key_risks": macro_agent.get("key_risks", []),
            "opportunity_sectors": macro_agent.get("opportunity_sectors", []),
        },
        "risk_metrics": {
            k: rm.get(k) for k in (
                "annualized_vol_pct", "downside_vol_pct", "expected_ann_return_hist_pct",
                "var_95_daily_pct", "var_99_daily_pct", "cvar_99_annual_est_pct",
                "worst_case_annual_loss_pct", "limit_max_annual_loss_pct",
                "risk_budget_utilization_pct", "compliant_with_25pct_limit",
                "beta_sp500", "beta_nasdaq", "argentina_risk_weight_pct", "top_concentration",
            )
        },
        "stress_tests": rm.get("stress_tests", []),
        "guardrails": guardrails,
        "execution_hyperparameters": exec_hp,
        "prompt_version": instr.get("version", ""),
        "recent_transactions": recent_txs,
    }
    return dossier


def render_markdown(d: dict) -> str:
    s = d["summary"]
    lt = d["look_through_overlap"]
    fx = d["fx_macro"]
    rm = d["risk_metrics"]
    lines = [
        f"# Dossier Cuantitativo — Comité Adversarial ({d['date']})",
        "",
        f"**Cartera:** {d['portfolio_name']}",
        f"**Propuesta bajo evaluación:** {d['proposal']}",
        "",
        "## 1. Resumen de Estado",
        f"- **NAV:** USD {s['nav_usd']:,.2f} (retorno acumulado: {s['total_return_pct']:+.2f}%, drawdown: {s['current_drawdown_pct']:.2f}%)",
        f"- **Caja USD:** USD {s['cash_usd']:,.2f} (**{s['cash_pct']:.2f}%** vs regla de barrido {s['cash_sweep_rule_pct']:.1f}% → exceso: {s['excess_cash_pct']:.2f}%)",
        f"- **PnL no realizado:** USD {s['unrealized_pnl_usd']:+,.2f} | **PnL realizado:** USD {s['realized_pnl_usd']:+,.2f}",
        f"- **Comisiones acumuladas:** USD {s['cumulative_fees_usd']:,.2f}",
        f"- **Volumen operado del mes:** USD {s['monthly_volume_usd']:,.2f} (**{s['monthly_turnover_pct']:.1f}% rotación sobre NAV**)",
        f"- **Régimen macro vigente:** {s['last_macro_regime']}",
        "",
        "## 2. Solapamiento Look-Through y Discrepancias",
        f"- **Tech efectivo:** **{lt['tech_effective_pct']:.2f}%** ({lt['tech_components']})",
        f"- **Financiero / Pagos efectivo:** **{lt['financials_payments_effective_pct']:.2f}%** ({lt['financials_components']})",
        f"- **Salud efectivo:** **{lt['healthcare_effective_pct']:.2f}%** ({lt['healthcare_components']})",
        f"- **Alerta Riesgo Argentina:** {lt['discrepancy_alert']}",
        "",
        "## 3. Macro y Riesgo",
        f"- **US10Y:** {fx.get('us10y_yield')}% | **VIX:** {fx.get('vix')} | **Riesgo País:** {fx.get('riesgo_pais')} pb",
        f"- **MEP:** {fx.get('mep_mid')} | **CCL:** {fx.get('ccl_mid')} | **Canje CCL/MEP:** {fx.get('canje_ccl_mep_pct')}% | **Brecha MEP:** {fx.get('brecha_mep_pct')}%",
        f"- **Volatilidad anualizada:** {rm.get('annualized_vol_pct')}% | **Peor escenario anual:** {rm.get('worst_case_annual_loss_pct')}% (límite {rm.get('limit_max_annual_loss_pct')}%)",
        f"- **Presupuesto de riesgo usado:** {rm.get('risk_budget_utilization_pct')}% | **Beta S&P 500:** {rm.get('beta_sp500')} | **Beta Nasdaq:** {rm.get('beta_nasdaq')}",
        "",
        "## 4. Posiciones Actuales (13)",
        "| Ticker | Clase | Broker | Valor USD | Peso % | PnL % |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for p in d["positions"]:
        lines.append(
            f"| {p['id']} | {p['asset_class']} | {p['broker']} | {p['market_value_usd']:,.2f} | {p['weight_pct']:.2f}% | {p['unrealized_pnl_pct']:+.2f}% |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Prepara dossier cuantitativo para Comité Adversarial.")
    parser.add_argument("--proposal", type=str, default=DEFAULT_PROPOSAL, help="Propuesta de cambio o revisión semanal.")
    args = parser.parse_args()

    dossier = build_dossier(args.proposal)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "latest_dossier.json"
    md_path = OUT_DIR / "latest_dossier.md"
    json_path.write_text(json.dumps(dossier, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(dossier), encoding="utf-8")

    print(json.dumps({
        "status": "OK",
        "json_path": str(json_path),
        "md_path": str(md_path),
        "nav_usd": dossier["summary"]["nav_usd"],
        "cash_pct": dossier["summary"]["cash_pct"],
        "monthly_turnover_pct": dossier["summary"]["monthly_turnover_pct"],
        "tech_effective_pct": dossier["look_through_overlap"]["tech_effective_pct"],
        "argentina_real_pct": dossier["look_through_overlap"]["argentina_real_pct"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
