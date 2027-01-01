"""Quantitative Risk, Stress Testing, Guardrail Enforcement & Monte Carlo Engine."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.utils import load_config


class RiskEngine:
    """Enforces the hard -25.0% worst-case annual loss limit and projects forward scenarios."""

    PURE_TECH_IDS = {"XLK", "QQQ", "AAPL", "NVDA", "MSFT", "AVGO", "GOOGL", "META", "AMZN"}
    TECH_WEIGHT_MAP = {
        "XLK": 1.00, "AAPL": 1.00, "NVDA": 1.00, "MSFT": 1.00, "AVGO": 1.00,
        "QQQ": 0.52, "GOOGL": 0.50, "META": 0.50, "AMZN": 0.40, "SPY": 0.32,
    }
    PURE_FIN_IDS = {"XLF", "JPM", "V", "MA", "BRK-B"}
    PURE_HEALTH_IDS = {"XLV", "LLY", "UNH", "JNJ"}
    ARG_LOCAL_LIQ_IDS = {"BALANZ_AHORRO_USD", "CAUCION_USD_7D"}

    def __init__(self, portfolio_cfg: Dict[str, Any] | None = None, universe_cfg: Dict[str, Any] | None = None) -> None:
        self.cfg = portfolio_cfg or load_config("portfolio_config.json")
        self.universe = universe_cfg or load_config("universe.json")
        self.inst_by_id = {x["id"]: x for x in self.universe.get("instruments", [])}
        self.guardrails = self.cfg.get("risk_guardrails", {})
        self.max_loss_pct = float(self.cfg.get("max_worst_case_annual_loss_pct", -25.0))
        self.safety_target_pct = float(self.cfg.get("safety_target_annual_loss_pct", -23.5))

    def compute_look_through_exposures(self, weights: Dict[str, float]) -> Dict[str, float]:
        """Compute effective look-through sector exposures and total Argentina exposure (credit + local liquidity)."""
        spy_w = float(weights.get("SPY", 0.0))
        tech = sum(float(w) * self.TECH_WEIGHT_MAP.get(iid, 0.0) for iid, w in weights.items() if w > 0)
        fin = sum(float(w) for iid, w in weights.items() if iid in self.PURE_FIN_IDS and w > 0) + 0.13 * max(0.0, spy_w)
        health = sum(float(w) for iid, w in weights.items() if iid in self.PURE_HEALTH_IDS and w > 0) + 0.11 * max(0.0, spy_w)
        arg_credit = sum(float(w) for iid, w in weights.items() if w > 0 and self.inst_by_id.get(iid, {}).get("argentina_risk", False))
        arg_local_liq = sum(float(w) for iid, w in weights.items() if w > 0 and iid in self.ARG_LOCAL_LIQ_IDS)
        arg_total = arg_credit + arg_local_liq
        return {
            "tech_effective_pct": round(tech * 100.0, 2),
            "financials_effective_pct": round(fin * 100.0, 2),
            "healthcare_effective_pct": round(health * 100.0, 2),
            "argentina_credit_pct": round(arg_credit * 100.0, 2),
            "argentina_local_liquidity_pct": round(arg_local_liq * 100.0, 2),
            "argentina_total_exposure_pct": round(arg_total * 100.0, 2),
        }

    def portfolio_daily_returns(self, df: pd.DataFrame, weights: Dict[str, float], lookback: int = 504) -> pd.Series:
        """Compute historical daily USD returns of a weighted portfolio over trailing `lookback` days."""
        cols = [c for c, w in weights.items() if w > 0 and c in df.columns]
        if not cols:
            return pd.Series(0.0, index=df.index[-min(len(df), lookback):])
        sub = df[cols].iloc[-min(len(df), lookback + 1):].pct_change().dropna(how="all").fillna(0.0)
        w_vec = np.array([weights[c] for c in cols], dtype=float)
        w_vec = w_vec / max(w_vec.sum(), 1e-9)
        ret = pd.Series(sub.values @ w_vec, index=sub.index)
        return ret

    def run_stress_scenarios(self, weights: Dict[str, float]) -> List[Dict[str, Any]]:
        """Evaluate 4 historical/hypothetical tail-risk scenarios on current portfolio weights."""
        scenarios = [
            {
                "id": "TECH_BEAR_2022",
                "name": "Bear Market Tecnológico (Estilo 2022)",
                "description": "Caída S&P 500 -22%, Nasdaq -33%, suba de tasas US +150 pb.",
                "shocks": {"eq": -0.22, "arg": -0.10, "rates": 0.15},
            },
            {
                "id": "GLOBAL_LIQUIDITY_CRASH",
                "name": "Shock Sistémico Global (Estilo COVID 2020)",
                "description": "Pánico de liquidez global -28% en renta variable, compresión parcial vía refugios.",
                "shocks": {"eq": -0.26, "arg": -0.22, "rates": -0.05},
            },
            {
                "id": "ARGENTINA_SOVEREIGN_SHOCK",
                "name": "Crisis Soberana & Brecha Argentina",
                "description": "Suba abrupta de Riesgo País +600 pb y caída de activos locales -32%.",
                "shocks": {"eq": -0.04, "arg": -0.32, "rates": 0.05},
            },
            {
                "id": "STAGFLATION_RATE_SPIKE",
                "name": "Estanflación & Repunte Inflacionario",
                "description": "Caída acciones -15%, bonos largos -18%, oro defensivo.",
                "shocks": {"eq": -0.15, "arg": -0.12, "rates": 0.22},
            },
        ]

        results: List[Dict[str, Any]] = []
        for sc in scenarios:
            sh = sc["shocks"]
            impact = 0.0
            for iid, w in weights.items():
                if w <= 0:
                    continue
                inst = self.inst_by_id.get(iid, {})
                b_eq = float(inst.get("stress_beta_eq", 0.5))
                b_arg = float(inst.get("stress_beta_arg", 0.0))
                b_rt = float(inst.get("stress_beta_rates", 0.0))
                asset_shock = max(-0.65, min(0.25, b_eq * sh["eq"] + b_arg * sh["arg"] + b_rt * sh["rates"]))
                impact += w * asset_shock
            results.append({
                "id": sc["id"],
                "name": sc["name"],
                "description": sc["description"],
                "estimated_portfolio_impact_pct": round(impact * 100.0, 2),
                "within_25pct_limit": (impact * 100.0) >= self.max_loss_pct,
            })
        return results

    def compute_portfolio_risk_metrics(self, df: pd.DataFrame, weights: Dict[str, float]) -> Dict[str, Any]:
        """Compute full quantitative risk dashboard metrics for a target or live portfolio."""
        ret = self.portfolio_daily_returns(df, weights, lookback=504)
        spy_ret = df["BENCH_SP500"].iloc[-len(ret) - 1:].pct_change().dropna() if "BENCH_SP500" in df.columns else ret
        qqq_ret = df["BENCH_NASDAQ"].iloc[-len(ret) - 1:].pct_change().dropna() if "BENCH_NASDAQ" in df.columns else ret

        aligned = pd.concat([ret.rename("p"), spy_ret.rename("spy"), qqq_ret.rename("qqq")], axis=1).dropna()
        p = aligned["p"]

        ann_vol = float(p.std() * np.sqrt(252.0)) if len(p) > 5 else 0.10
        downside = p[p < 0]
        downside_vol = float(downside.std() * np.sqrt(252.0)) if len(downside) > 3 else ann_vol
        mean_ann = float(p.mean() * 252.0)

        var_95_daily = float(np.percentile(p, 5)) if len(p) > 10 else -0.015
        var_99_daily = float(np.percentile(p, 1)) if len(p) > 10 else -0.025
        tail_99 = p[p <= var_99_daily]
        cvar_99_daily = float(tail_99.mean()) if len(tail_99) > 0 else var_99_daily * 1.25

        # Institutional 1-year 99% tail loss estimate (annualized drift - 2.326 * ann_vol)
        param_99_1y_pct = (mean_ann - 2.326 * ann_vol) * 100.0
        cvar_99_annual_pct = max(-60.0, param_99_1y_pct)

        # Historical rolling 252-day worst return
        if len(p) >= 252:
            cum = (1.0 + p).cumprod()
            roll_1y = (cum / cum.shift(252) - 1.0).dropna()
            worst_hist_1y_pct = float(roll_1y.min() * 100.0) if not roll_1y.empty else -10.0
        else:
            worst_hist_1y_pct = -10.0

        # Beta vs S&P 500 & Nasdaq
        cov_spy = np.cov(aligned["p"], aligned["spy"])[0, 1] if len(aligned) > 10 else 0.0
        var_spy = np.var(aligned["spy"]) if len(aligned) > 10 else 1e-6
        beta_sp500 = float(cov_spy / max(var_spy, 1e-9))

        cov_qqq = np.cov(aligned["p"], aligned["qqq"])[0, 1] if len(aligned) > 10 else 0.0
        var_qqq = np.var(aligned["qqq"]) if len(aligned) > 10 else 1e-6
        beta_nasdaq = float(cov_qqq / max(var_qqq, 1e-9))

        stress_tests = self.run_stress_scenarios(weights)
        worst_stress_pct = min(s["estimated_portfolio_impact_pct"] for s in stress_tests)

        # Conservative composite worst-case annual loss metric
        worst_case_annual_loss_pct = round(min(worst_stress_pct, cvar_99_annual_pct, worst_hist_1y_pct), 2)

        # Aggregate Argentina risk weight & look-through exposures
        arg_weight = sum(w for iid, w in weights.items() if self.inst_by_id.get(iid, {}).get("argentina_risk", False))
        look_through = self.compute_look_through_exposures(weights)

        # Concentration check
        top_pos = max(weights.items(), key=lambda kv: kv[1]) if weights else ("CASH_USD", 1.0)

        return {
            "annualized_vol_pct": round(ann_vol * 100.0, 2),
            "downside_vol_pct": round(downside_vol * 100.0, 2),
            "expected_ann_return_hist_pct": round(mean_ann * 100.0, 2),
            "var_95_daily_pct": round(var_95_daily * 100.0, 2),
            "var_99_daily_pct": round(var_99_daily * 100.0, 2),
            "cvar_99_annual_est_pct": round(cvar_99_annual_pct, 2),
            "worst_hist_1y_pct": round(worst_hist_1y_pct, 2),
            "worst_stress_pct": round(worst_stress_pct, 2),
            "worst_case_annual_loss_pct": worst_case_annual_loss_pct,
            "limit_max_annual_loss_pct": self.max_loss_pct,
            "risk_budget_utilization_pct": round(min(100.0, (abs(worst_case_annual_loss_pct) / abs(self.max_loss_pct)) * 100.0), 1),
            "compliant_with_25pct_limit": worst_case_annual_loss_pct >= self.max_loss_pct,
            "beta_sp500": round(beta_sp500, 2),
            "beta_nasdaq": round(beta_nasdaq, 2),
            "argentina_risk_weight_pct": round(arg_weight * 100.0, 2),
            "argentina_total_exposure_pct": look_through["argentina_total_exposure_pct"],
            "look_through_exposures": look_through,
            "top_concentration": {"id": top_pos[0], "weight_pct": round(top_pos[1] * 100.0, 2)},
            "stress_tests": stress_tests,
        }

    def enforce_risk_budget(
        self,
        df: pd.DataFrame,
        proposed_weights: Dict[str, float],
        current_drawdown_pct: float = 0.0,
        hyperparams: Dict[str, Any] | None = None,
    ) -> Tuple[Dict[str, float], Dict[str, Any], List[str]]:
        """Enforce concentration caps, Argentina risk cap, drawdown brake, and hard -25% annual loss limit."""
        hp = hyperparams or {}
        max_stock = float(hp.get("max_single_stock_weight_pct", self.guardrails.get("max_single_stock_weight_pct", 12.0))) / 100.0
        max_etf = float(hp.get("max_single_etf_weight_pct", self.guardrails.get("max_single_etf_weight_pct", 28.0))) / 100.0
        max_arg = float(hp.get("max_argentina_risk_weight_pct", self.guardrails.get("max_argentina_risk_weight_pct", 35.0))) / 100.0
        min_mm = float(self.guardrails.get("min_cash_and_mm_floor_pct", 3.0)) / 100.0

        w = {k: max(0.0, float(v)) for k, v in proposed_weights.items() if v > 1e-4}
        s = sum(w.values())
        w = {k: v / s for k, v in w.items()} if s > 0 else {"BALANZ_AHORRO_USD": 1.0}
        notes: List[str] = []

        # 1. Single-asset concentration caps (reallocate excess proportionally to uncapped active assets)
        defensive_ids = {"BALANZ_AHORRO_USD", "CAUCION_USD_7D", "SHY", "GLD"}
        excess = 0.0
        capped_ids = set()
        for iid in list(w.keys()):
            if iid in defensive_ids:
                continue
            cls = self.inst_by_id.get(iid, {}).get("asset_class", "CEDEAR_ETF")
            cap = max_stock if cls in ("CEDEAR_STOCK", "ARG_STOCK") else max_etf
            if w[iid] > cap:
                excess += w[iid] - cap
                w[iid] = cap
                capped_ids.add(iid)
                notes.append(f"Tope de concentración aplicado en {iid} ({cap*100:.0f}%).")
        if excess > 1e-6:
            elig = [k for k in w if k not in capped_ids and k not in defensive_ids]
            if elig:
                esum = sum(w[k] for k in elig)
                for k in elig:
                    w[k] += excess * (w[k] / max(esum, 1e-9))
            else:
                w["BALANZ_AHORRO_USD"] = w.get("BALANZ_AHORRO_USD", 0.0) + excess

        # 1b. Symmetric look-through sector caps (Tech <= 45%, Financials <= 30%, Healthcare <= 30%)
        max_eff_tech = float(hp.get("max_effective_tech_weight_pct", self.guardrails.get("max_effective_tech_weight_pct", 45.0))) / 100.0
        max_eff_sector = float(hp.get("max_effective_non_tech_sector_pct", self.guardrails.get("max_effective_non_tech_sector_pct", 30.0))) / 100.0

        def _cap_sector(label: str, weight_map: Dict[str, float], cap_val: float, member_set: set[str]) -> None:
            eff = sum(w.get(k, 0.0) * weight_map.get(k, 0.0) for k in w)
            if eff <= cap_val + 1e-6:
                return
            direct_ids = [k for k in w if k in member_set and w[k] > 0]
            direct_contrib = sum(w[k] * weight_map.get(k, 1.0) for k in direct_ids)
            if direct_contrib <= 1e-6:
                return
            excess_eff = eff - cap_val
            scale = max(0.0, (direct_contrib - excess_eff) / direct_contrib)
            freed = 0.0
            for k in direct_ids:
                old = w[k]
                w[k] = old * scale
                freed += old - w[k]
            if freed > 1e-6:
                other_eq = [k for k in w if k not in member_set and k not in defensive_ids and k != "SPY"]
                if other_eq and current_drawdown_pct > -10.0:
                    osum = sum(w[k] for k in other_eq)
                    for k in other_eq:
                        w[k] += freed * 0.75 * (w[k] / max(osum, 1e-9))
                    w["BALANZ_AHORRO_USD"] = w.get("BALANZ_AHORRO_USD", 0.0) + freed * 0.25
                    notes.append(
                        f"Tope look-through {label} aplicado: {eff*100:.1f}% → {cap_val*100:.1f}% "
                        f"(reasignado 75% renta variable / 25% carry USD)."
                    )
                else:
                    w["BALANZ_AHORRO_USD"] = w.get("BALANZ_AHORRO_USD", 0.0) + freed * 0.70
                    w["GLD"] = w.get("GLD", 0.0) + freed * 0.30
                    notes.append(
                        f"Tope look-through {label} aplicado: {eff*100:.1f}% → {cap_val*100:.1f}% "
                        f"(reasignado 70% carry USD / 30% GLD)."
                    )

        _cap_sector("Tech", self.TECH_WEIGHT_MAP, max_eff_tech, self.PURE_TECH_IDS)
        fin_map = {**{k: 1.0 for k in self.PURE_FIN_IDS}, "SPY": 0.13}
        _cap_sector("Financiero", fin_map, max_eff_sector, self.PURE_FIN_IDS)
        hlth_map = {**{k: 1.0 for k in self.PURE_HEALTH_IDS}, "SPY": 0.11}
        _cap_sector("Salud", hlth_map, max_eff_sector, self.PURE_HEALTH_IDS)

        # 2. Argentina risk aggregate cap
        arg_sum = sum(v for k, v in w.items() if self.inst_by_id.get(k, {}).get("argentina_risk", False))
        if arg_sum > max_arg:
            scale = max_arg / arg_sum
            freed = 0.0
            for k in list(w.keys()):
                if self.inst_by_id.get(k, {}).get("argentina_risk", False):
                    old = w[k]
                    w[k] = old * scale
                    freed += old - w[k]
            w["BALANZ_AHORRO_USD"] = w.get("BALANZ_AHORRO_USD", 0.0) + freed
            notes.append(f"Riesgo Argentina acotado de {arg_sum*100:.1f}% a {max_arg*100:.1f}%.")

        # 3. Minimum USD liquidity/money-market floor
        mm_now = w.get("BALANZ_AHORRO_USD", 0.0) + w.get("CAUCION_USD_7D", 0.0) + w.get("SHY", 0.0)
        if mm_now < min_mm:
            need = min_mm - mm_now
            risk_sum = sum(v for k, v in w.items() if k not in defensive_ids)
            if risk_sum > need:
                for k in list(w.keys()):
                    if k not in defensive_ids:
                        w[k] *= (risk_sum - need) / risk_sum
                w["BALANZ_AHORRO_USD"] = w.get("BALANZ_AHORRO_USD", 0.0) + need

        # 4. Drawdown brake
        dd_warn = float(self.guardrails.get("drawdown_warning_pct", -12.0))
        dd_alert = float(self.guardrails.get("drawdown_alert_pct", -17.0))
        dd_hard = float(self.guardrails.get("drawdown_hard_floor_pct", -21.0))
        if current_drawdown_pct <= dd_hard:
            scale_factor = 0.20
            notes.append(f"Freno de emergencia por Drawdown ({current_drawdown_pct:.1f}% <= {dd_hard}%): exposición riesgosa reducida al 20%.")
        elif current_drawdown_pct <= dd_alert:
            scale_factor = 0.50
            notes.append(f"Alerta de Drawdown ({current_drawdown_pct:.1f}%): exposición riesgosa escalada al 50%.")
        elif current_drawdown_pct <= dd_warn:
            scale_factor = 0.75
            notes.append(f"Advertencia de Drawdown ({current_drawdown_pct:.1f}%): exposición riesgosa escalada al 75%.")
        else:
            scale_factor = 1.0

        if scale_factor < 1.0:
            freed = 0.0
            for k in list(w.keys()):
                if k not in defensive_ids:
                    old = w[k]
                    w[k] = old * scale_factor
                    freed += old - w[k]
            w["BALANZ_AHORRO_USD"] = w.get("BALANZ_AHORRO_USD", 0.0) + freed * 0.65
            w["SHY"] = w.get("SHY", 0.0) + freed * 0.20
            w["GLD"] = w.get("GLD", 0.0) + freed * 0.15

        # 5. Iterative Worst-Case Annual Loss <= -25.0% (targeting <= -23.5% safety buffer)
        metrics = self.compute_portfolio_risk_metrics(df, w)
        iter_count = 0
        while metrics["worst_case_annual_loss_pct"] < self.safety_target_pct and iter_count < 12:
            iter_count += 1
            freed = 0.0
            for k in list(w.keys()):
                if k not in defensive_ids:
                    old = w[k]
                    w[k] = old * 0.85
                    freed += old - w[k]
            if freed <= 1e-4:
                break
            w["BALANZ_AHORRO_USD"] = w.get("BALANZ_AHORRO_USD", 0.0) + freed * 0.65
            w["SHY"] = w.get("SHY", 0.0) + freed * 0.20
            w["GLD"] = w.get("GLD", 0.0) + freed * 0.15
            metrics = self.compute_portfolio_risk_metrics(df, w)

        if iter_count > 0:
            notes.append(
                f"CRO desescaló riesgo en {iter_count} paso(s) para garantizar pérdida máxima proyectada "
                f"({metrics['worst_case_annual_loss_pct']:.2f}%) dentro del límite -25.0%."
            )

        # Clean rounding, prune <2.5% noise positions to avoid fragmentation, & renormalize
        w = {k: round(v, 4) for k, v in w.items() if v >= 0.025}
        tot = sum(w.values())
        w = {k: round(v / tot, 4) for k, v in w.items()} if tot > 0 else {"BALANZ_AHORRO_USD": 1.0}
        # Recompute final metrics after rounding
        metrics = self.compute_portfolio_risk_metrics(df, w)
        return w, metrics, notes

    def monte_carlo_forward(
        self,
        df: pd.DataFrame,
        weights: Dict[str, float],
        current_nav_usd: float,
        n_sims: int = 4000,
        horizon_days: int = 252,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Project 12-month forward NAV paths via block bootstrap preserving cross-asset correlations."""
        rng = np.random.default_rng(seed)
        p_ret = self.portfolio_daily_returns(df, weights, lookback=504)
        spy_ret = df["BENCH_SP500"].iloc[-len(p_ret) - 1:].pct_change().dropna() if "BENCH_SP500" in df.columns else p_ret
        dow_ret = df["BENCH_DOW"].iloc[-len(p_ret) - 1:].pct_change().dropna() if "BENCH_DOW" in df.columns else p_ret
        qqq_ret = df["BENCH_NASDAQ"].iloc[-len(p_ret) - 1:].pct_change().dropna() if "BENCH_NASDAQ" in df.columns else p_ret

        aligned = pd.concat([
            p_ret.rename("p"),
            spy_ret.rename("spy"),
            dow_ret.rename("dow"),
            qqq_ret.rename("qqq"),
        ], axis=1).dropna()

        mat = aligned.values
        n_hist = len(mat)
        if n_hist < 30:
            return {"months": list(range(13)), "p50": [current_nav_usd] * 13}

        # Stationary block bootstrap (block=10 trading days) to capture volatility clustering
        block_len = 10
        n_blocks = int(np.ceil(horizon_days / block_len))
        starts = rng.integers(0, max(1, n_hist - block_len), size=(n_sims, n_blocks))
        offsets = np.arange(block_len)[None, None, :]
        idx_mat = (starts[:, :, None] + offsets).reshape(n_sims, -1)[:, :horizon_days]

        sampled = mat[idx_mat]  # shape (n_sims, horizon_days, 4)
        cum_paths = np.cumprod(1.0 + sampled, axis=1)  # (n_sims, horizon_days, 4)

        # Monthly checkpoints (every 21 trading days)
        checkpoints = [0] + [min(horizon_days - 1, m * 21 - 1) for m in range(1, 13)]
        p_paths = np.column_stack([np.ones(n_sims), cum_paths[:, checkpoints[1:], 0]]) * current_nav_usd
        spy_end = cum_paths[:, -1, 1] * current_nav_usd
        dow_end = cum_paths[:, -1, 2] * current_nav_usd
        qqq_end = cum_paths[:, -1, 3] * current_nav_usd
        p_end = p_paths[:, -1]

        p_end_ret = (p_end / current_nav_usd) - 1.0

        return {
            "months": [f"M{i}" for i in range(13)],
            "p10": [round(float(x), 2) for x in np.percentile(p_paths, 10, axis=0)],
            "p25": [round(float(x), 2) for x in np.percentile(p_paths, 25, axis=0)],
            "p50": [round(float(x), 2) for x in np.percentile(p_paths, 50, axis=0)],
            "p75": [round(float(x), 2) for x in np.percentile(p_paths, 75, axis=0)],
            "p90": [round(float(x), 2) for x in np.percentile(p_paths, 90, axis=0)],
            "spy_p50": [round(float(current_nav_usd), 2)] + [round(float(np.percentile(cum_paths[:, c, 1] * current_nav_usd, 50)), 2) for c in checkpoints[1:]],
            "qqq_p50": [round(float(current_nav_usd), 2)] + [round(float(np.percentile(cum_paths[:, c, 3] * current_nav_usd, 50)), 2) for c in checkpoints[1:]],
            "expected_12m_return_pct": round(float(np.median(p_end_ret) * 100.0), 2),
            "mean_12m_return_pct": round(float(np.mean(p_end_ret) * 100.0), 2),
            "p10_12m_return_pct": round(float(np.percentile(p_end_ret, 10) * 100.0), 2),
            "p90_12m_return_pct": round(float(np.percentile(p_end_ret, 90) * 100.0), 2),
            "prob_positive_pct": round(float(np.mean(p_end_ret > 0) * 100.0), 1),
            "prob_beat_sp500_pct": round(float(np.mean(p_end > spy_end) * 100.0), 1),
            "prob_beat_dow_pct": round(float(np.mean(p_end > dow_end) * 100.0), 1),
            "prob_beat_nasdaq_pct": round(float(np.mean(p_end > qqq_end) * 100.0), 1),
            "prob_breach_minus25_pct": round(float(np.mean(p_end_ret < -0.25) * 100.0), 2),
        }
