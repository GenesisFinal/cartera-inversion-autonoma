"""Walk-Forward Backtesting Engine with Realistic Argentine Market Costs."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.broker_simulator import ArgentineBrokerSimulator
from src.models.investment_models import MODEL_MAP, TOP_10_MODELS
from src.risk_engine import RiskEngine
from src.utils import load_config


def _compute_perf_metrics(
    nav_series: pd.Series,
    bench_series: Dict[str, pd.Series],
    total_fees_usd: float = 0.0,
    total_turnover_pct: float = 0.0,
) -> Dict[str, Any]:
    """Compute CAGR, Sharpe, Sortino, MaxDD, Worst Rolling 1Y, and Net Alpha vs benchmarks."""
    if len(nav_series) < 20:
        return {}
    rets = nav_series.pct_change().dropna()
    n_days = len(rets)
    years = max(n_days / 252.0, 0.1)
    total_ret = (float(nav_series.iloc[-1]) / float(nav_series.iloc[0])) - 1.0
    cagr = (1.0 + total_ret) ** (1.0 / years) - 1.0
    vol = float(rets.std() * np.sqrt(252.0))
    down = rets[rets < 0]
    down_vol = float(down.std() * np.sqrt(252.0)) if len(down) > 2 else vol
    rf = 0.042
    sharpe = (cagr - rf) / max(vol, 1e-6)
    sortino = (cagr - rf) / max(down_vol, 1e-6)

    roll_max = nav_series.cummax()
    dd = (nav_series / roll_max) - 1.0
    max_dd = float(dd.min())
    calmar = cagr / max(abs(max_dd), 1e-6)

    if len(nav_series) >= 252:
        roll_1y = (nav_series / nav_series.shift(252) - 1.0).dropna()
        worst_1y = float(roll_1y.min())
    else:
        worst_1y = max_dd

    alphas = {}
    bench_rets = {}
    for bkey, bser in bench_series.items():
        b_aligned = bser.reindex(nav_series.index).ffill().bfill()
        b_tot = (float(b_aligned.iloc[-1]) / float(b_aligned.iloc[0])) - 1.0
        b_cagr = (1.0 + b_tot) ** (1.0 / years) - 1.0
        bench_rets[bkey] = round(b_tot * 100.0, 2)
        alphas[bkey] = round((total_ret - b_tot) * 100.0, 2)
        alphas[f"{bkey}_CAGR"] = round((cagr - b_cagr) * 100.0, 2)

    return {
        "total_return_pct": round(total_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "volatility_pct": round(vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "worst_rolling_1y_pct": round(worst_1y * 100.0, 2),
        "compliant_25pct_cap": (worst_1y * 100.0) >= -25.0,
        "total_fees_usd": round(total_fees_usd, 2),
        "fee_drag_pct": round((total_fees_usd / float(nav_series.iloc[0])) * 100.0, 2),
        "turnover_pct": round(total_turnover_pct, 1),
        "alpha_vs_sp500_pct": alphas.get("SP500", 0.0),
        "alpha_vs_dow_pct": alphas.get("DOW", 0.0),
        "alpha_vs_nasdaq_pct": alphas.get("NASDAQ", 0.0),
        "benchmark_total_returns_pct": bench_rets,
    }


class WalkForwardBacktester:
    """Walk-forward backtester incorporating Argentine brokerage fees, BYMA fees, IVA, and spreads."""

    def __init__(
        self,
        universe_cfg: Dict[str, Any] | None = None,
        portfolio_cfg: Dict[str, Any] | None = None,
        fee_cfg: Dict[str, Any] | None = None,
    ) -> None:
        self.universe = universe_cfg or load_config("universe.json")
        self.cfg = portfolio_cfg or load_config("portfolio_config.json")
        self.fee_cfg = fee_cfg or load_config("broker_fees.json")
        self.broker = ArgentineBrokerSimulator(self.fee_cfg, self.universe)
        self.risk = RiskEngine(self.cfg, self.universe)
        self.inst_by_id = {x["id"]: x for x in self.universe.get("instruments", [])}

    def _estimate_rebalance_cost_ratio(self, old_w: Dict[str, float], new_w: Dict[str, float]) -> Tuple[float, float]:
        """Compute turnover (one-way) and total transaction cost fraction of NAV (comm + BYMA + IVA + half-spread)."""
        keys = set(old_w.keys()) | set(new_w.keys())
        half_spreads = self.fee_cfg.get("half_spread_bps_fallback", {})
        total_cost_frac = 0.0
        one_way_turnover = 0.0

        for k in keys:
            dw = abs(new_w.get(k, 0.0) - old_w.get(k, 0.0))
            if dw < 0.015:
                continue
            one_way_turnover += dw / 2.0
            inst = self.inst_by_id.get(k, {})
            cls = inst.get("asset_class", "CEDEAR_ETF")
            pref = inst.get("preferred_broker", "BALANZ")
            # Simulate realistic IOL volume discount when rotating equities
            sim_vol = 25000.0 if pref == "IOL" else 0.0
            fee_info = self.broker.calculate_broker_fees(pref, cls, gross_usd=10000.0 * dw, monthly_volume_usd=sim_vol)
            fee_frac = fee_info["total_cost_usd"] / max(10000.0 * dw, 1e-6)
            hs_frac = float(half_spreads.get(cls, 15.0)) / 10000.0
            total_cost_frac += dw * (fee_frac + hs_frac)

        return one_way_turnover, total_cost_frac

    def simulate_weight_schedule(
        self,
        df: pd.DataFrame,
        rebal_indices: List[int],
        weight_fn: Any,
        initial_capital: float = 100000.0,
        deadband: float = 0.03,
    ) -> Tuple[pd.Series, float, float]:
        """Simulate daily NAV of a dynamic strategy with realistic periodic rebalancing and costs."""
        start_idx = rebal_indices[0]
        dates = df.index[start_idx:]
        nav = initial_capital
        nav_vals = [nav]
        current_w: Dict[str, float] = {"BALANZ_AHORRO_USD": 1.0}
        total_fees = 0.0
        total_turnover = 0.0
        rebal_set = set(rebal_indices)

        # Daily return matrix
        rets_df = df.pct_change().fillna(0.0)

        for i in range(start_idx, len(df)):
            if i in rebal_set:
                target_w = weight_fn(i, current_w, nav)
                is_first = (i == start_idx)
                if is_first:
                    filtered_w = {k: v for k, v in target_w.items() if v >= 0.015}
                    s = sum(filtered_w.values())
                    filtered_w = {k: v / s for k, v in filtered_w.items()}
                    changed = True
                else:
                    # Anti-churn filter: ignore sub-deadband noise to preserve net alpha in Argentina
                    filtered_w = dict(current_w)
                    changed = False
                    for k in set(current_w.keys()) | set(target_w.keys()):
                        tw = target_w.get(k, 0.0)
                        cw = current_w.get(k, 0.0)
                        if abs(tw - cw) >= deadband or (tw == 0.0 and cw > 0.05) or (cw == 0.0 and tw >= 0.06):
                            filtered_w[k] = tw
                            changed = True
                if changed:
                    s = sum(v for v in filtered_w.values() if v > 0)
                    if s > 0:
                        filtered_w = {k: v / s for k, v in filtered_w.items() if v > 0.01}
                    to, cost_frac = self._estimate_rebalance_cost_ratio(current_w, filtered_w)
                    fee_usd = nav * cost_frac
                    nav -= fee_usd
                    total_fees += fee_usd
                    total_turnover += to * 100.0
                    current_w = filtered_w

            if i > start_idx:
                day_ret = 0.0
                for k, w in current_w.items():
                    if k in rets_df.columns:
                        day_ret += w * float(rets_df[k].iloc[i])
                nav *= (1.0 + day_ret)
                nav_vals.append(nav)

        # Ensure alignment with dates
        if len(nav_vals) != len(dates):
            nav_vals = nav_vals[: len(dates)]
        return pd.Series(nav_vals, index=dates), total_fees, total_turnover

    def run_all_models_and_ensemble(
        self,
        df: pd.DataFrame,
        fundamentals: Dict[str, Any],
        macro: Dict[str, Any],
        instructions: Dict[str, Any],
        initial_capital: float = 100000.0,
    ) -> Dict[str, Any]:
        """Run 2+ year walk-forward backtests for all 10 models + Multi-Agent Dynamic Ensemble."""
        start_idx = min(252, max(60, len(df) - 260))
        if len(df) - start_idx < 60:
            start_idx = 30
        # Quarterly (every 63 trading days) rebalancing slashes Argentine commission churn
        rebal_indices = list(range(start_idx, len(df), 63))
        if (len(df) - 1) not in rebal_indices and (len(df) - 1 - rebal_indices[-1]) >= 20:
            rebal_indices.append(len(df) - 1)

        bench_series = {}
        for bkey in ["SP500", "DOW", "NASDAQ"]:
            col = f"BENCH_{bkey}"
            if col in df.columns:
                sub = df[col].iloc[start_idx:]
                bench_series[bkey] = initial_capital * (sub / float(sub.iloc[0]))

        # 1. Backtest each of the Top 10 models individually
        model_results: List[Dict[str, Any]] = []
        model_navs: Dict[str, pd.Series] = {}
        model_weights_at_rebal: Dict[int, Dict[str, Dict[str, float]]] = {ri: {} for ri in rebal_indices}

        for m in TOP_10_MODELS:
            def _make_fn(model_spec):
                def _fn(idx: int, _cw: Dict[str, float], _nav: float) -> Dict[str, float]:
                    w = model_spec.fn(df, idx, fundamentals, macro)
                    if idx in model_weights_at_rebal:
                        model_weights_at_rebal[idx][model_spec.model_id] = w
                    return w
                return _fn

            nav_ser, fees_usd, to_pct = self.simulate_weight_schedule(
                df, rebal_indices, _make_fn(m), initial_capital=initial_capital, deadband=0.055
            )
            perf = _compute_perf_metrics(nav_ser, bench_series, fees_usd, to_pct)
            model_navs[m.model_id] = nav_ser
            latest_w = m.fn(df, len(df) - 1, fundamentals, macro)
            model_results.append({
                "model_id": m.model_id,
                "name": m.name,
                "style": m.style,
                "description": m.description,
                "latest_weights": latest_w,
                "metrics": perf,
            })

        # 2. Walk-Forward Dynamic Multi-Agent Ensemble (out-of-sample trailing attribution + regime + CRO cap)
        priors = instructions.get("model_priors", {})
        regime_mults = instructions.get("regime_multipliers", {})
        hp = instructions.get("execution_hyperparameters", {})
        top_k = int(hp.get("top_models_active", 3))
        deadband = float(hp.get("min_rebalance_drift_pct", 7.0)) / 100.0

        ens_peak_nav = initial_capital

        def _ensemble_fn(idx: int, _cw: Dict[str, float], curr_nav: float) -> Dict[str, float]:
            nonlocal ens_peak_nav
            ens_peak_nav = max(ens_peak_nav, curr_nav)
            curr_dd_pct = ((curr_nav / ens_peak_nav) - 1.0) * 100.0

            # Classify regime strictly from trailing data up to `idx` (with 2.5% SMA200 hysteresis)
            spy_px = float(df["SPY"].iloc[idx])
            spy_sma200 = float(df["SPY"].iloc[max(0, idx - 200) : idx + 1].mean())
            vix_val = float(df["^VIX"].iloc[idx]) if "^VIX" in df.columns else 18.0
            if vix_val > 28 or spy_px < spy_sma200 * 0.94:
                reg = "CRISIS"
            elif vix_val > 23 or spy_px < spy_sma200 * 0.975:
                reg = "DEFENSIVE"
            elif spy_px > spy_sma200 * 1.03 and vix_val < 18.5:
                reg = "RISK_ON"
            elif spy_px >= spy_sma200 * 0.995 and vix_val < 21:
                reg = "CONSTRUCTIVE"
            else:
                reg = "NEUTRAL"

            rmult = regime_mults.get(reg, {"offense": 1.0, "balanced": 1.0, "defensive": 1.0})

            # Score each model on trailing out-of-sample NAV up to `idx` (or trailing 126d pre-start)
            dt = df.index[idx]
            scored_models: List[Tuple[str, float]] = []
            for m in TOP_10_MODELS:
                ser = model_navs[m.model_id]
                sub = ser.loc[:dt]
                if len(sub) >= 64:
                    r63 = (float(sub.iloc[-1]) / float(sub.iloc[-63])) - 1.0
                    r126 = (float(sub.iloc[-1]) / float(sub.iloc[-min(len(sub), 126)])) - 1.0
                    r_tot = (float(sub.iloc[-1]) / float(sub.iloc[0])) - 1.0
                    vol63 = float(sub.pct_change().iloc[-63:].std() * np.sqrt(252.0))
                    sub_dd = float(((sub / sub.cummax()) - 1.0).min())
                    dd_pen = 0.15 if sub_dd < -0.26 else 1.0
                    perf_boost = max(0.05, 1.0 + 4.0 * (0.3 * r63 + 0.35 * r126 + 0.35 * r_tot) / max(vol63, 0.08))
                    dyn_score = perf_boost * dd_pen
                else:
                    # Initial deploy uses model priors favoring proven low-turnover momentum/sector/barbell
                    dyn_score = 1.0
                base_prior = float(priors.get(m.model_id, 0.10))
                style_m = float(rmult.get(m.style, 1.0))
                scored_models.append((m.model_id, base_prior * dyn_score * style_m))

            scored_models.sort(key=lambda x: x[1], reverse=True)
            active = scored_models[:top_k]
            tot_s = sum(s for _, s in active)
            blended: Dict[str, float] = {}
            for mid, sc in active:
                mw = model_weights_at_rebal.get(idx, {}).get(mid) or MODEL_MAP[mid].fn(df, idx, fundamentals, macro)
                m_share = sc / max(tot_s, 1e-9)
                for asset, aw in mw.items():
                    blended[asset] = blended.get(asset, 0.0) + m_share * aw

            # Enforce risk budget (-25% cap, concentration limits, drawdown brake) using trailing data up to `idx`
            safe_w, _, _ = self.risk.enforce_risk_budget(df.iloc[: idx + 1], blended, current_drawdown_pct=curr_dd_pct, hyperparams=hp)
            return safe_w

        ens_nav, ens_fees, ens_to = self.simulate_weight_schedule(
            df, rebal_indices, _ensemble_fn, initial_capital=initial_capital, deadband=deadband
        )
        ens_metrics = _compute_perf_metrics(ens_nav, bench_series, ens_fees, ens_to)

        # Build compact equity curve series for dashboard charts
        dates_str = [d.strftime("%Y-%m-%d") for d in ens_nav.index]
        equity_curves = {
            "dates": dates_str,
            "ENSEMBLE": [round(float(x), 2) for x in ens_nav.values],
            "SP500": [round(float(x), 2) for x in bench_series["SP500"].values],
            "DOW": [round(float(x), 2) for x in bench_series["DOW"].values],
            "NASDAQ": [round(float(x), 2) for x in bench_series["NASDAQ"].values],
        }
        # Drawdown series
        ens_dd = ((ens_nav / ens_nav.cummax()) - 1.0) * 100.0
        spy_dd = ((bench_series["SP500"] / bench_series["SP500"].cummax()) - 1.0) * 100.0
        qqq_dd = ((bench_series["NASDAQ"] / bench_series["NASDAQ"].cummax()) - 1.0) * 100.0
        drawdown_curves = {
            "dates": dates_str,
            "ENSEMBLE": [round(float(x), 2) for x in ens_dd.values],
            "SP500": [round(float(x), 2) for x in spy_dd.values],
            "NASDAQ": [round(float(x), 2) for x in qqq_dd.values],
        }

        return {
            "backtest_window": {"start": dates_str[0], "end": dates_str[-1], "trading_days": len(dates_str)},
            "models": sorted(model_results, key=lambda x: x["metrics"].get("cagr_pct", -99), reverse=True),
            "ensemble_metrics": ens_metrics,
            "equity_curves": equity_curves,
            "drawdown_curves": drawdown_curves,
            "model_navs": {k: [round(float(v), 2) for v in ser.values] for k, ser in model_navs.items()},
        }
