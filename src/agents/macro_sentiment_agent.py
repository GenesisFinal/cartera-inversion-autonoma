"""Agente 3: Estratega Macro, Noticias & Sentimiento de Mercado."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from src.agents.llm_client import GeminiCouncilClient


class MacroSentimentAgent:
    """Classifies global/Argentine market regime using VIX, Yields, Riesgo País, Brecha, and News."""

    agent_id = "AGENT_3_MACRO_SENTIMENT"
    role_name = "Estratega Macro & Noticias"

    def run(
        self,
        df: pd.DataFrame,
        snapshot: Dict[str, Any],
        llm: GeminiCouncilClient | None = None,
    ) -> Dict[str, Any]:
        fx = snapshot.get("fx_macro", {})
        headlines: List[str] = snapshot.get("headlines", [])
        vix = float(fx.get("vix", 18.0))
        tnx = float(fx.get("us10y_yield", 4.2))
        rp = float(fx.get("riesgo_pais", 960.0))
        brecha = float(fx.get("brecha_mep_pct", 2.0))

        spy_px = float(df["SPY"].iloc[-1])
        spy_sma200 = float(df["SPY"].iloc[-min(len(df), 200):].mean())
        qqq_px = float(df["QQQ"].iloc[-1])
        qqq_sma50 = float(df["QQQ"].iloc[-min(len(df), 50):].mean())

        # 2.5% SMA200 hysteresis buffer avoids false DEFENSIVE whipsaws on calm <1% dips
        if vix > 28 or spy_px < spy_sma200 * 0.94:
            regime = "CRISIS"
        elif vix > 23 or spy_px < spy_sma200 * 0.975:
            regime = "DEFENSIVE"
        elif spy_px > spy_sma200 * 1.03 and qqq_px > qqq_sma50 and vix < 18.5:
            regime = "RISK_ON"
        elif spy_px >= spy_sma200 * 0.995 and vix < 21:
            regime = "CONSTRUCTIVE"
        else:
            regime = "NEUTRAL"

        argentina_stance = "CONSTRUCTIVO" if rp < 1050 else ("CAUTELOSO" if rp < 1400 else "DEFENSIVO")

        llm_note = None
        if llm and llm.is_available:
            res = llm.generate_json(
                "Eres el Estratega Macro Jefe de un fondo argentino en USD. Analiza indicadores y titulares.",
                {
                    "regime_quant": regime,
                    "vix": vix,
                    "us10y_yield": tnx,
                    "riesgo_pais_pb": rp,
                    "mep_mid": fx.get("mep_mid"),
                    "ccl_mid": fx.get("ccl_mid"),
                    "brecha_mep_pct": brecha,
                    "spy_vs_sma200_pct": round(((spy_px / max(spy_sma200, 1e-6)) - 1.0) * 100.0, 2),
                    "headlines": headlines[:10],
                    "task": "Devuelve JSON con keys: narrative_es (2-3 oraciones concisas en español), key_risks (lista de 2 strings), opportunity_sectors (lista de 2 strings).",
                },
            )
            if res and res.get("narrative_es"):
                llm_note = res

        if not llm_note:
            spy_dist = ((spy_px / max(spy_sma200, 1e-6)) - 1.0) * 100.0
            llm_note = {
                "narrative_es": (
                    f"Régimen global clasificado como {regime}: S&P 500 (SPY) opera {spy_dist:+.1f}% respecto de su media móvil de 200 ruedas "
                    f"con VIX en {vix:.1f} y tasa US10Y en {tnx:.2f}%. En el frente local, el Riesgo País marca {rp:.0f} pb, "
                    f"dólar MEP en ${fx.get('mep_mid', 0):.2f} (brecha {brecha:.1f}%), manteniendo postura {argentina_stance} en activos locales."
                ),
                "key_risks": [
                    f"Volatilidad implícita (VIX {vix:.1f}) y sensibilidad de valuaciones tech a tasas ({tnx:.2f}%).",
                    f"Dinámica de Riesgo País ({rp:.0f} pb) y canje CCL/MEP ({fx.get('canje_ccl_mep_pct', 0):.1f}%).",
                ],
                "opportunity_sectors": [
                    "CEDEARs Quality Growth & Semiconductores/IA" if regime in ("RISK_ON", "CONSTRUCTIVE") else "Oro (GLD) & Money Market USD",
                    "Bonos Soberanos/ONs USD y Energía Vaca Muerta (VIST/YPF)" if rp < 1150 else "Cauciones USD & Balanz Ahorro USD",
                ],
            }

        return {
            "agent_id": self.agent_id,
            "role": self.role_name,
            "status": "OK",
            "regime": regime,
            "argentina_stance": argentina_stance,
            "indicators": {
                "vix": vix,
                "us10y_yield": tnx,
                "riesgo_pais": rp,
                "mep_mid": fx.get("mep_mid"),
                "ccl_mid": fx.get("ccl_mid"),
                "brecha_mep_pct": brecha,
                "spy_vs_sma200_pct": round(((spy_px / max(spy_sma200, 1e-6)) - 1.0) * 100.0, 2),
            },
            "headlines_analyzed": headlines[:8],
            "narrative_es": llm_note["narrative_es"],
            "key_risks": llm_note.get("key_risks", []),
            "opportunity_sectors": llm_note.get("opportunity_sectors", []),
            "summary": f"Régimen {regime} | VIX {vix:.1f} | Riesgo País {rp:.0f} pb | Postura Arg: {argentina_stance}.",
        }
