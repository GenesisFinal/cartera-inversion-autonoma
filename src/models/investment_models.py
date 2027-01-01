"""Top 10 Distinct Institutional Investment Models for Argentine-Regulated USD Portfolios.

All models operate strictly on trailing prices/indicators up to date index `idx` (zero lookahead bias)
and emit normalized target weight dicts summing to 1.0 across universe.json instruments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    name: str
    style: str  # offense | balanced | defensive
    description: str
    fn: Callable[[pd.DataFrame, int, Dict[str, Any], Dict[str, Any]], Dict[str, float]]


def _ret(df: pd.DataFrame, col: str, idx: int, lb: int) -> float:
    if col not in df.columns or idx - lb < 0:
        return 0.0
    p0 = float(df[col].iloc[idx - lb])
    p1 = float(df[col].iloc[idx])
    if p0 <= 0 or not np.isfinite(p0) or not np.isfinite(p1):
        return 0.0
    return (p1 / p0) - 1.0


def _vol(df: pd.DataFrame, col: str, idx: int, lb: int = 63) -> float:
    if col not in df.columns or idx < 10:
        return 0.20
    start = max(0, idx - lb)
    ser = df[col].iloc[start : idx + 1].pct_change().dropna()
    if len(ser) < 5:
        return 0.20
    v = float(ser.std() * np.sqrt(252.0))
    return max(v, 0.03) if np.isfinite(v) else 0.20


def _sma(df: pd.DataFrame, col: str, idx: int, win: int) -> float:
    if col not in df.columns or idx < 5:
        return 1.0
    start = max(0, idx - win + 1)
    return float(df[col].iloc[start : idx + 1].mean())


def _normalize(weights: Dict[str, float]) -> Dict[str, float]:
    clean = {k: max(0.0, float(v)) for k, v in weights.items() if v > 1e-6}
    s = sum(clean.values())
    if s <= 0:
        return {"BALANZ_AHORRO_USD": 1.0}
    return {k: round(v / s, 6) for k, v in clean.items()}


def _mh_mom(df: pd.DataFrame, col: str, idx: int, w3: float = 0.40, w6: float = 0.35, w12: float = 0.25) -> float:
    return w3 * _ret(df, col, idx, 63) + w6 * _ret(df, col, idx, 126) + w12 * _ret(df, col, idx, 252)


def _score_momentum_vol_adj(df: pd.DataFrame, col: str, idx: int) -> float:
    r1 = _ret(df, col, idx, 21)
    r3 = _ret(df, col, idx, 63)
    r6 = _ret(df, col, idx, 126)
    r12 = _ret(df, col, idx, 252)
    vol = _vol(df, col, idx, 63)
    raw = 0.20 * r1 + 0.35 * r3 + 0.30 * r6 + 0.15 * r12
    return raw / max(vol, 0.08)


# ---------------------------------------------------------------------------
# MODEL 1: Global Dual Momentum (Antonacci GEM adapted for BYMA CEDEARs)
# ---------------------------------------------------------------------------
def m01_dual_momentum(df: pd.DataFrame, idx: int, fundamentals: Dict[str, Any], macro: Dict[str, Any]) -> Dict[str, float]:
    risk_assets = ["XLK", "QQQ", "SPY", "DIA", "EEM", "GLD"]
    cash_proxy = _ret(df, "SHY", idx, 126)
    scores: Dict[str, float] = {}
    for a in risk_assets:
        if a not in df.columns:
            continue
        sc = _mh_mom(df, a, idx, 0.20, 0.40, 0.40)
        if float(df[a].iloc[idx]) < _sma(df, a, idx, 200) * 0.96 and _ret(df, a, idx, 63) < -0.06:
            sc -= 0.15
        scores[a] = sc
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best, best_sc = ranked[0]
    second, sec_sc = ranked[1]
    third, third_sc = ranked[2]
    if best_sc > max(cash_proxy - 0.01, -0.01):
        out = {best: 0.45}
        k2 = second if sec_sc > cash_proxy - 0.02 else "BALANZ_AHORRO_USD"
        out[k2] = out.get(k2, 0.0) + 0.35
        k3 = third if third_sc > cash_proxy else "BALANZ_AHORRO_USD"
        out[k3] = out.get(k3, 0.0) + 0.20
        return _normalize(out)
    return _normalize({"GLD": 0.30, "BALANZ_AHORRO_USD": 0.50, "SHY": 0.20})


# ---------------------------------------------------------------------------
# MODEL 2: Quality Growth Compounders (US Tech & Secular Winners via CEDEARs)
# ---------------------------------------------------------------------------
def m02_quality_growth(df: pd.DataFrame, idx: int, fundamentals: Dict[str, Any], macro: Dict[str, Any]) -> Dict[str, float]:
    pool = ["AVGO", "GOOGL", "AAPL", "LLY", "V", "MSFT", "COST", "AMZN", "NVDA", "META", "BRK-B"]
    ranked = []
    for sym in pool:
        if sym not in df.columns:
            continue
        px = float(df[sym].iloc[idx])
        sma200 = _sma(df, sym, idx, 200)
        if px <= 0:
            continue
        mom = _mh_mom(df, sym, idx, 0.40, 0.35, 0.25)
        mom_adj = mom / max(_vol(df, sym, idx, 75), 0.14)
        f = fundamentals.get(sym, {})
        roe = float(f.get("roe") or 0.22)
        margin = float(f.get("profit_margin") or 0.18)
        rev_g = float(f.get("revenue_growth") or 0.12)
        qual_bonus = 0.25 * min(roe, 0.6) + 0.25 * min(margin, 0.45) + 0.20 * min(rev_g, 0.5)
        if px > sma200 * 0.94 and mom > 0:
            ranked.append((sym, mom_adj + qual_bonus))
    ranked.sort(key=lambda x: x[1], reverse=True)
    if not ranked:
        return _normalize({"BALANZ_AHORRO_USD": 0.55, "BRK-B": 0.25, "GLD": 0.20})
    top = ranked[:5]
    inv_vols = {sym: 1.0 / max(_vol(df, sym, idx, 75), 0.15) for sym, _ in top}
    weights = {sym: inv_vols[sym] * (1.35 if i < 2 else 1.0) for i, (sym, _) in enumerate(top)}
    total_risk = sum(weights.values())
    qqq_up = (
        float(df["QQQ"].iloc[idx]) > _sma(df, "QQQ", idx, 200) * 0.98
        and _ret(df, "QQQ", idx, 63) > -0.02
    )
    if qqq_up:
        out = {k: 0.74 * v / total_risk for k, v in weights.items()}
        out["XLK"] = out.get("XLK", 0.0) + 0.12
        out["QQQ"] = out.get("QQQ", 0.0) + 0.10
        out["BALANZ_AHORRO_USD"] = 0.04
    else:
        out = {k: 0.94 * v / total_risk for k, v in weights.items()}
        out["BALANZ_AHORRO_USD"] = 0.06
    return _normalize(out)


# ---------------------------------------------------------------------------
# MODEL 3: Nasdaq Adaptive Volatility-Targeted Momentum
# ---------------------------------------------------------------------------
def m03_nasdaq_adaptive(df: pd.DataFrame, idx: int, fundamentals: Dict[str, Any], macro: Dict[str, Any]) -> Dict[str, float]:
    leaders = ["XLK", "QQQ", "AVGO", "GOOGL", "AAPL", "MSFT", "NVDA", "AMZN"]
    qqq_px = float(df["QQQ"].iloc[idx])
    sma200 = _sma(df, "QQQ", idx, 200)
    vol_qqq = _vol(df, "QQQ", idx, 63)
    target_vol = 0.24
    raw_expo = min(1.0, target_vol / max(vol_qqq, 0.12))
    if qqq_px < sma200 * 0.90:
        raw_expo *= 0.50

    scored = [(s, (0.4 * _ret(df, s, idx, 126) + 0.6 * _ret(df, s, idx, 252)) / max(_vol(df, s, idx, 90), 0.12)) for s in leaders]
    scored.sort(key=lambda x: x[1], reverse=True)
    top = scored[:4]
    eq_w = raw_expo / len(top)
    w = {s: eq_w for s, _ in top}
    rem = max(0.0, 1.0 - raw_expo)
    if rem > 0.01:
        w["GLD"] = rem * 0.60
        w["BALANZ_AHORRO_USD"] = rem * 0.40
    return _normalize(w)


# ---------------------------------------------------------------------------
# MODEL 4: Value, Financials & Dividend Compounders (Dow/Cyclical Alpha)
# ---------------------------------------------------------------------------
def m04_value_dividend(df: pd.DataFrame, idx: int, fundamentals: Dict[str, Any], macro: Dict[str, Any]) -> Dict[str, float]:
    pool = ["JPM", "V", "XLE", "XLV", "BRK-B", "COST", "DIA", "XLF"]
    ranked = []
    for sym in pool:
        mom = (0.45 * _ret(df, sym, idx, 126) + 0.55 * _ret(df, sym, idx, 252)) / max(_vol(df, sym, idx, 90), 0.10)
        if float(df[sym].iloc[idx]) > _sma(df, sym, idx, 200) * 0.90:
            ranked.append((sym, mom))
    ranked.sort(key=lambda x: x[1], reverse=True)
    if not ranked:
        return _normalize({"DIA": 0.30, "BRK-B": 0.30, "GLD": 0.20, "BALANZ_AHORRO_USD": 0.20})
    top = ranked[:4]
    w = {s: 0.92 / len(top) for s, _ in top}
    w["BALANZ_AHORRO_USD"] = 0.08
    return _normalize(w)


# ---------------------------------------------------------------------------
# MODEL 5: Argentina Sovereign & Corporate ON USD Carry
# ---------------------------------------------------------------------------
def m05_argentina_sovereign_carry(df: pd.DataFrame, idx: int, fundamentals: Dict[str, Any], macro: Dict[str, Any]) -> Dict[str, float]:
    rp = float(macro.get("riesgo_pais", 960.0))
    bonds = ["GD30D", "AL30D", "GD35D", "AE38D"]
    pos_bonds = [
        b for b in bonds
        if b in df.columns and float(df[b].iloc[idx]) > _sma(df, b, idx, 60) and _ret(df, b, idx, 63) > 0.01
    ]
    if rp < 1150 and pos_bonds:
        scored = sorted([(b, _score_momentum_vol_adj(df, b, idx)) for b in pos_bonds], key=lambda x: x[1], reverse=True)
        top_b = [b for b, _ in scored[:2]]
        w = {b: 0.45 / len(top_b) for b in top_b}
        w["YMCHO"] = 0.25
        w["PNDCD"] = 0.15
        w["BALANZ_AHORRO_USD"] = 0.15
        return _normalize(w)
    # High stress or weak sovereign trend: stick to corporate ONs + USD FCI carry
    return _normalize({"YMCHO": 0.30, "PNDCD": 0.25, "BALANZ_AHORRO_USD": 0.45})


# ---------------------------------------------------------------------------
# MODEL 6: Merval / Argentine ADR Momentum Alpha (USD)
# ---------------------------------------------------------------------------
def m06_merval_adr_alpha(df: pd.DataFrame, idx: int, fundamentals: Dict[str, Any], macro: Dict[str, Any]) -> Dict[str, float]:
    adrs = ["YPF", "GGAL", "PAM", "BMA", "VIST", "TGS", "CEPU"]
    spy_r6 = _ret(df, "SPY", idx, 126)
    qualified = []
    for sym in adrs:
        if sym not in df.columns:
            continue
        px = float(df[sym].iloc[idx])
        sma50 = _sma(df, sym, idx, 50)
        sma200 = _sma(df, sym, idx, 200)
        r3 = _ret(df, sym, idx, 63)
        r6 = _ret(df, sym, idx, 126)
        peak_90 = float(df[sym].iloc[max(0, idx - 90) : idx + 1].max())
        dd_from_peak = (px / max(peak_90, 1e-6)) - 1.0
        # Strict trend + relative strength vs SPY + 14% trailing stop
        if px > sma50 and px > sma200 and r3 > 0.03 and r6 > max(0.05, spy_r6 + 0.05) and dd_from_peak > -0.14:
            qualified.append((sym, _score_momentum_vol_adj(df, sym, idx)))
    qualified.sort(key=lambda x: x[1], reverse=True)
    if not qualified:
        return _normalize({"BALANZ_AHORRO_USD": 0.55, "YMCHO": 0.25, "PNDCD": 0.20})
    top = qualified[:3]
    expo = 0.65 if len(top) >= 2 else 0.35
    w = {s: expo / len(top) for s, _ in top}
    w["BALANZ_AHORRO_USD"] = 1.0 - expo
    return _normalize(w)


# ---------------------------------------------------------------------------
# MODEL 7: All-Weather Multi-Asset Risk Parity
# ---------------------------------------------------------------------------
def m07_all_weather_risk_parity(df: pd.DataFrame, idx: int, fundamentals: Dict[str, Any], macro: Dict[str, Any]) -> Dict[str, float]:
    buckets = {
        "SPY": 1.0 / _vol(df, "SPY", idx, 90),
        "QQQ": 0.8 / _vol(df, "QQQ", idx, 90),
        "GLD": 1.1 / _vol(df, "GLD", idx, 90),
        "TLT": 0.6 / _vol(df, "TLT", idx, 90),
        "SHY": 0.9 / max(_vol(df, "SHY", idx, 90), 0.04),
        "GD30D": 0.5 / _vol(df, "GD30D", idx, 90) if "GD30D" in df.columns else 0.5,
    }
    return _normalize(buckets)


# ---------------------------------------------------------------------------
# MODEL 8: US Sector & Theme Relative Strength Rotation
# ---------------------------------------------------------------------------
def m08_sector_rotation(df: pd.DataFrame, idx: int, fundamentals: Dict[str, Any], macro: Dict[str, Any]) -> Dict[str, float]:
    sectors = ["XLK", "XLF", "XLE", "XLV", "IWM", "GLD", "EEM"]
    scored = []
    for s in sectors:
        if s not in df.columns:
            continue
        px = float(df[s].iloc[idx])
        sc = _mh_mom(df, s, idx, 0.45, 0.35, 0.20)
        if px > _sma(df, s, idx, 150) * 0.95 and sc > 0:
            scored.append((s, sc / max(_vol(df, s, idx, 75), 0.10)))
    scored.sort(key=lambda x: x[1], reverse=True)
    if not scored:
        return _normalize({"BALANZ_AHORRO_USD": 0.60, "GLD": 0.25, "SHY": 0.15})
    top = scored[:3]
    w = {s: 0.94 / len(top) for s, _ in top}
    w["BALANZ_AHORRO_USD"] = 0.06
    return _normalize(w)


# ---------------------------------------------------------------------------
# MODEL 9: Asymmetric Barbell (Defensive USD Core + Convex Growth/LatAm Alpha)
# ---------------------------------------------------------------------------
def m09_barbell_asymmetric(df: pd.DataFrame, idx: int, fundamentals: Dict[str, Any], macro: Dict[str, Any]) -> Dict[str, float]:
    core = {"BALANZ_AHORRO_USD": 0.15, "YMCHO": 0.15, "BRK-B": 0.15}
    convex_pool = ["AVGO", "GOOGL", "LLY", "V", "JPM", "AAPL", "QQQ", "VIST", "NVDA", "META", "AMZN", "COST"]
    scored = []
    for s in convex_pool:
        if s not in df.columns:
            continue
        px = float(df[s].iloc[idx])
        sc = _mh_mom(df, s, idx, 0.40, 0.35, 0.25)
        if px > _sma(df, s, idx, 150) * 0.95 and sc > 0:
            scored.append((s, sc / max(_vol(df, s, idx, 75), 0.14)))
    scored.sort(key=lambda x: x[1], reverse=True)
    if not scored:
        core["BALANZ_AHORRO_USD"] += 0.35
        core["GLD"] = 0.20
        return _normalize(core)
    top = scored[:4]
    for s, _ in top:
        core[s] = core.get(s, 0.0) + 0.55 / len(top)
    return _normalize(core)


# ---------------------------------------------------------------------------
# MODEL 10: Defensive Tail-Hedge & Carry Floor
# ---------------------------------------------------------------------------
def m10_defensive_tail_hedge(df: pd.DataFrame, idx: int, fundamentals: Dict[str, Any], macro: Dict[str, Any]) -> Dict[str, float]:
    gld_up = _ret(df, "GLD", idx, 63) > 0
    w = {
        "BALANZ_AHORRO_USD": 0.34,
        "CAUCION_USD_7D": 0.12,
        "SHY": 0.14,
        "YMCHO": 0.10,
        "GLD": 0.16 if gld_up else 0.08,
        "BRK-B": 0.08,
        "XLV": 0.06 if gld_up else 0.14,
    }
    return _normalize(w)


TOP_10_MODELS: List[ModelSpec] = [
    ModelSpec("M01_DUAL_MOMENTUM_GEM", "M01 · Dual Momentum Global (GEM)", "balanced", "Rotación multi-horizonte (3M/6M/12M) entre SPY, QQQ, XLK, DIA, EEM y GLD con penalización de tendencia bajista vs carry USD.", m01_dual_momentum),
    ModelSpec("M02_QUALITY_GROWTH_COMPOUNDERS", "M02 · Quality Growth Compounders", "offense", "Líderes US de alto ROE, margen neto y momentum 3M/6M/12M (incluyendo BRK-B) con sleeve XLK/QQQ condicionado a tendencia Nasdaq.", m02_quality_growth),
    ModelSpec("M03_NASDAQ_ADAPTIVE_VOLTARGET", "M03 · Nasdaq Adaptive Vol-Target", "offense", "Exposición dinámica a QQQ/XLK/MegaCap Tech con control de volatilidad objetivo y filtro SMA200.", m03_nasdaq_adaptive),
    ModelSpec("M04_VALUE_DIVIDEND_ROTATION", "M04 · Value & Cyclicals Dow", "balanced", "Rotación táctica hacia valor y dividendos (DIA, XLF, XLE, XLV, BRK-B, JPM).", m04_value_dividend),
    ModelSpec("M05_ARGENTINA_SOVEREIGN_CARRY", "M05 · Bonos Soberanos & ONs Carry", "balanced", "Soberanos USD (GD30D/AL30D/GD35D/AE38D) solo con tendencia positiva y Riesgo País < 1150; si no, carry en ONs (YMCHO/PNDCD) y FCI USD.", m05_argentina_sovereign_carry),
    ModelSpec("M06_MERVAL_ADR_ALPHA", "M06 · Merval & ADRs Alfa USD", "offense", "ADRs argentinos en USD con fuerza relativa vs SPY, doble filtro SMA50/200 y stop 14%; espera en carry USD fuera de tendencia.", m06_merval_adr_alpha),
    ModelSpec("M07_ALL_WEATHER_RISK_PARITY", "M07 · All-Weather Risk Parity", "defensive", "Paridad de riesgo por volatilidad inversa entre acciones US, Oro (GLD), Bonos US y Bonos Arg.", m07_all_weather_risk_parity),
    ModelSpec("M08_SECTOR_RELATIVE_STRENGTH", "M08 · Fuerza Relativa Sectorial", "offense", "Top 3 sectores líderes de EE.UU. y materias primas por momentum 3M/6M/12M ajustado por volatilidad sobre SMA150.", m08_sector_rotation),
    ModelSpec("M09_BARBELL_ASYMMETRIC", "M09 · Barbell Asimétrico", "balanced", "45% núcleo defensivo (Balanz Ahorro USD, YMCHO, BRK-B) + 55% líderes convexos en tendencia sobre SMA150.", m09_barbell_asymmetric),
    ModelSpec("M10_DEFENSIVE_TAIL_HEDGE", "M10 · Cobertura de Cola & Carry", "defensive", "Preservación de capital en Balanz Ahorro USD, Cauciones USD, SHY, GLD y salud/Berkshire.", m10_defensive_tail_hedge),
]

MODEL_MAP: Dict[str, ModelSpec] = {m.model_id: m for m in TOP_10_MODELS}
