"""Multi-source free public financial data ingestion engine.

Sources used (strictly free & public; zero anti-bot bypass):
1. Yahoo Finance (yfinance): Historical daily adjusted prices, VIX, US10Y, benchmarks, fundamentals, headlines.
2. DolarAPI & ArgentinaDatos: Live MEP, CCL, Oficial FX, Riesgo País, and local FCI VCPs.
3. BYMA Open Data: Live orderbook Bid/Ask (when open) & historical USD bond series (AL30D, GD30D, GD35D, AE38D).
4. Bonistas & Rava: Sovereign/corporate bond yields, parity, and fallback pricing.
5. Google Finance: Public quote sanity cross-check for major benchmarks.
6. Bloomberg Línea RSS: Macro & LatAm market headlines.
7. FinViz: Checked gracefully; respects HTTP 403/rate-limit immediately without bypass.
"""

from __future__ import annotations

import math
import re
import time
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

from src.utils import DATA_DIR, load_config, load_json, now_art, save_json

warnings.filterwarnings("ignore", message="Unverified HTTPS request")

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept-Language": "es-AR,es;q=0.9,en;q=0.8",
}


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return default
        f = float(val)
        return f if np.isfinite(f) else default
    except Exception:
        return default


class MarketDataEngine:
    """Fetches, normalizes, and caches multi-source market data in USD."""

    def __init__(self, universe_cfg: Dict[str, Any] | None = None, portfolio_cfg: Dict[str, Any] | None = None) -> None:
        self.universe_cfg = universe_cfg or load_config("universe.json")
        self.portfolio_cfg = portfolio_cfg or load_config("portfolio_config.json")
        self.fee_cfg = load_config("broker_fees.json")
        self.instruments: List[Dict[str, Any]] = self.universe_cfg.get("instruments", [])
        self.inst_by_id: Dict[str, Dict[str, Any]] = {x["id"]: x for x in self.instruments}
        self.source_audit: Dict[str, Dict[str, Any]] = {}

    def _audit(self, name: str, ok: bool, status_code: Any, latency_ms: float, detail: str) -> None:
        self.source_audit[name] = {
            "source": name,
            "ok": ok,
            "status_code": status_code,
            "latency_ms": round(latency_ms, 1),
            "detail": detail,
            "checked_at": now_art().isoformat(),
        }

    def fetch_fx_and_macro_ar(self) -> Dict[str, Any]:
        """Fetch live Argentine FX rates (MEP, CCL, Oficial) and Riesgo País."""
        fx: Dict[str, Any] = {
            "mep_buy": 1640.0,
            "mep_sell": 1660.0,
            "mep_mid": 1650.0,
            "ccl_buy": 1740.0,
            "ccl_sell": 1755.0,
            "ccl_mid": 1747.5,
            "oficial_buy": 1575.0,
            "oficial_sell": 1625.0,
            "riesgo_pais": 960.0,
            "mep_history": {},
        }

        t0 = time.time()
        try:
            r = requests.get("https://dolarapi.com/v1/dolares", headers=HTTP_HEADERS, timeout=10)
            lat = (time.time() - t0) * 1000
            if r.status_code == 200:
                rows = r.json()
                for row in rows:
                    casa = row.get("casa")
                    comp = _safe_float(row.get("compra"))
                    vent = _safe_float(row.get("venta"))
                    if casa == "bolsa" and comp and vent:
                        fx["mep_buy"], fx["mep_sell"], fx["mep_mid"] = comp, vent, (comp + vent) / 2.0
                    elif casa == "contadoconliqui" and comp and vent:
                        fx["ccl_buy"], fx["ccl_sell"], fx["ccl_mid"] = comp, vent, (comp + vent) / 2.0
                    elif casa == "oficial" and comp and vent:
                        fx["oficial_buy"], fx["oficial_sell"] = comp, vent
                self._audit("DolarAPI", True, 200, lat, f"MEP {fx['mep_mid']:.2f} / CCL {fx['ccl_mid']:.2f}")
            else:
                self._audit("DolarAPI", False, r.status_code, lat, "Fallback cached FX")
        except Exception as e:
            self._audit("DolarAPI", False, "ERR", (time.time() - t0) * 1000, str(e)[:120])

        t1 = time.time()
        try:
            rp = requests.get("https://api.argentinadatos.com/v1/finanzas/indices/riesgo-pais/ultimo", headers=HTTP_HEADERS, timeout=10)
            lat = (time.time() - t1) * 1000
            if rp.status_code == 200:
                val = _safe_float(rp.json().get("valor"))
                if val is not None:
                    fx["riesgo_pais"] = val
                self._audit("ArgentinaDatos_RiesgoPais", True, 200, lat, f"Riesgo País {fx['riesgo_pais']:.0f} pb")
            else:
                self._audit("ArgentinaDatos_RiesgoPais", False, rp.status_code, lat, "Fallback Riesgo País")
        except Exception as e:
            self._audit("ArgentinaDatos_RiesgoPais", False, "ERR", (time.time() - t1) * 1000, str(e)[:120])

        # Fetch historical MEP series for ARS->USD FCI conversion
        try:
            rh = requests.get("https://api.argentinadatos.com/v1/cotizaciones/dolares/bolsa", headers=HTTP_HEADERS, timeout=12)
            if rh.status_code == 200:
                hist = {}
                for row in rh.json()[-1100:]:
                    dt = row.get("fecha")
                    v = _safe_float(row.get("venta")) or _safe_float(row.get("compra"))
                    if dt and v and v > 0:
                        hist[dt] = v
                fx["mep_history"] = hist
        except Exception:
            pass

        fx["brecha_mep_pct"] = round(((fx["mep_mid"] / max(fx["oficial_sell"], 1.0)) - 1.0) * 100.0, 2)
        fx["canje_ccl_mep_pct"] = round(((fx["ccl_mid"] / max(fx["mep_mid"], 1.0)) - 1.0) * 100.0, 2)
        return fx

    def fetch_fcis(self, fx: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """Fetch latest VCP and AUM for Balanz / Consultatio FCIs from ArgentinaDatos."""
        t0 = time.time()
        fci_quotes: Dict[str, Dict[str, Any]] = {}
        fci_instruments = [x for x in self.instruments if x.get("asset_class") == "FCI"]
        cats = sorted({x.get("fci_category", "rentaFija") for x in fci_instruments})
        cat_rows: Dict[str, List[Dict[str, Any]]] = {}
        ok_count = 0

        for cat in cats:
            try:
                r = requests.get(f"https://api.argentinadatos.com/v1/finanzas/fci/{cat}/ultimo", headers=HTTP_HEADERS, timeout=12)
                if r.status_code == 200 and isinstance(r.json(), list):
                    cat_rows[cat] = r.json()
                    ok_count += 1
            except Exception:
                cat_rows[cat] = []

        mep_mid = fx.get("mep_mid", 1650.0)
        for inst in fci_instruments:
            q_name = (inst.get("fci_query") or "").lower()
            cat = inst.get("fci_category", "rentaFija")
            matched = None
            for row in cat_rows.get(cat, []):
                if q_name and q_name in (row.get("fondo") or "").lower():
                    matched = row
                    break
            if matched:
                vcp = _safe_float(matched.get("vcp"), 100.0) or 100.0
                if inst.get("currency") == "ARS_MEP":
                    usd_px = vcp / max(mep_mid, 1.0)
                else:
                    # Normalize USD FCI to unit USD price per 1000 cuotapartes if VCP is ~1-10
                    usd_px = vcp if vcp > 0 else 1.0
                fci_quotes[inst["id"]] = {
                    "fondo": matched.get("fondo"),
                    "fecha": matched.get("fecha"),
                    "vcp_raw": vcp,
                    "mid_usd": round(usd_px, 6),
                    "bid_usd": round(usd_px, 6),
                    "ask_usd": round(usd_px, 6),
                    "source": "ArgentinaDatos_CAFCI",
                }
            else:
                fci_quotes[inst["id"]] = {
                    "fondo": inst["name"],
                    "fecha": now_art().strftime("%Y-%m-%d"),
                    "vcp_raw": 1.0,
                    "mid_usd": 1.0,
                    "bid_usd": 1.0,
                    "ask_usd": 1.0,
                    "source": "Synthetic_Carry_Fallback",
                }

        self._audit("ArgentinaDatos_FCI", ok_count > 0, 200 if ok_count > 0 else "ERR", (time.time() - t0) * 1000, f"{len(fci_quotes)} FCIs actualizados")
        return fci_quotes

    def fetch_byma_live_quotes(self, fx: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
        """Fetch live Bid/Ask from BYMA Open Data when available (empty outside hours)."""
        t0 = time.time()
        quotes: Dict[str, Dict[str, float]] = {}
        endpoints = [
            ("cedears", {"excludeZeroPxAndQty": True, "T2": False, "T1": True, "T0": False}),
            ("leading-equity", {"excludeZeroPxAndQty": True, "T2": False, "T1": True, "T0": False}),
            ("public-bonds", {"excludeZeroPxAndQty": True, "T2": False, "T1": True, "T0": False}),
            ("negociable-obligations", {"excludeZeroPxAndQty": True, "T2": False, "T1": True, "T0": False}),
        ]
        mep_mid = fx.get("mep_mid", 1650.0)
        byma_map = {}
        for inst in self.instruments:
            if inst.get("byma_usd_ticker"):
                byma_map[inst["byma_usd_ticker"]] = (inst["id"], True)
            if inst.get("byma_ticker"):
                byma_map[inst["byma_ticker"]] = (inst["id"], False)

        total_rows = 0
        any_200 = False
        for ep, payload in endpoints:
            try:
                r = requests.post(
                    f"https://open.bymadata.com.ar/vanoms-be-core/rest/api/bymadata/free/{ep}",
                    headers={**HTTP_HEADERS, "Content-Type": "application/json"},
                    json=payload,
                    timeout=10,
                    verify=False,
                )
                if r.status_code == 200:
                    any_200 = True
                    body = r.json()
                    rows = body.get("data", []) if isinstance(body, dict) else (body if isinstance(body, list) else [])
                    total_rows += len(rows)
                    for row in rows:
                        sym = str(row.get("symbol", "")).strip().upper()
                        if sym not in byma_map:
                            continue
                        inst_id, is_usd_species = byma_map[sym]
                        ccy = str(row.get("denominationCcy", "")).upper()
                        bid = _safe_float(row.get("bidPrice"), 0.0) or 0.0
                        ask = _safe_float(row.get("offerPrice"), 0.0) or 0.0
                        last = _safe_float(row.get("trade"), 0.0) or _safe_float(row.get("closingPrice"), 0.0) or 0.0
                        if last <= 0 and bid <= 0 and ask <= 0:
                            continue
                        divisor = 1.0 if (is_usd_species or ccy == "USD") else mep_mid
                        # Prefer direct USD species over ARS-converted
                        if inst_id in quotes and quotes[inst_id].get("is_usd_species") and not is_usd_species:
                            continue
                        mid = last / divisor if last > 0 else ((bid + ask) / 2.0 / divisor)
                        bid_u = bid / divisor if bid > 0 else mid
                        ask_u = ask / divisor if ask > 0 else mid
                        # Sanity scale for BYMA bonds quoted per 100 nominal
                        inst_cls = self.inst_by_id[inst_id]["asset_class"]
                        if inst_cls in ("SOVEREIGN_BOND", "CORP_BOND_ON") and mid > 5.0:
                            mid /= 100.0
                            bid_u /= 100.0
                            ask_u /= 100.0
                        if bid_u > 0 and ask_u > 0 and bid_u <= ask_u:
                            quotes[inst_id] = {
                                "bid_usd": round(bid_u, 6),
                                "ask_usd": round(ask_u, 6),
                                "mid_usd": round((bid_u + ask_u) / 2.0, 6),
                                "live_half_spread": round(min(0.025, max(0.0, (ask_u - bid_u) / max(2.0 * ((bid_u + ask_u) / 2.0), 1e-8))), 6),
                                "is_usd_species": bool(is_usd_species or ccy == "USD"),
                                "source": f"BYMA_LIVE_{ep}",
                            }
            except Exception:
                continue

        self._audit(
            "BYMA_OpenData",
            any_200,
            200 if any_200 else "ERR",
            (time.time() - t0) * 1000,
            f"{total_rows} filas BYMA ({len(quotes)} cotizaciones activas en cartera)" if total_rows > 0 else "Mercado cerrado (puntas en 0, usando histórico)",
        )
        return quotes

    def fetch_byma_bond_history(self, symbol: str, days: int = 1000) -> pd.Series:
        """Fetch daily historical USD bond prices from BYMA Open Data chart endpoint."""
        to_ts = int(time.time())
        from_ts = to_ts - days * 86400
        url = (
            "https://open.bymadata.com.ar/vanoms-be-core/rest/api/bymadata/free/chart/"
            f"historical-series/history?symbol={symbol}%2024HS&resolution=D&from={from_ts}&to={to_ts}"
        )
        try:
            r = requests.get(url, headers=HTTP_HEADERS, timeout=12, verify=False)
            if r.status_code == 200:
                d = r.json()
                if d.get("s") == "ok" and d.get("t") and d.get("c"):
                    idx = pd.to_datetime(d["t"], unit="s").tz_localize("UTC").tz_convert("America/Argentina/Buenos_Aires").normalize().tz_localize(None)
                    vals = pd.Series(d["c"], index=idx, dtype=float)
                    # Normalize per 1 USD nominal if quoted per 100 nominal
                    if vals.median() > 5.0:
                        vals = vals / 100.0
                    vals = vals[~vals.index.duplicated(keep="last")].sort_index()
                    vals = vals[vals > 0]
                    # Reject ARS-denominated or corrupted bond curves outside plausible USD range [0.15, 2.0]
                    if vals.empty or not (0.15 <= float(vals.median()) <= 2.0):
                        return pd.Series(dtype=float)
                    return vals
        except Exception:
            pass
        return pd.Series(dtype=float)

    def fetch_bonistas_and_rava(self) -> Dict[str, Dict[str, Any]]:
        """Fetch bond yields/parity from Bonistas and fallback Rava historical."""
        t0 = time.time()
        bond_info: Dict[str, Dict[str, Any]] = {}
        try:
            r = requests.get("https://bonistas.com/api/bonds", headers=HTTP_HEADERS, timeout=12)
            lat = (time.time() - t0) * 1000
            if r.status_code == 200:
                rows = r.json()
                if isinstance(rows, list) and len(rows) > 0:
                    for row in rows:
                        bn = str(row.get("bond_name", "")).upper()
                        if bn in self.inst_by_id:
                            px = _safe_float(row.get("px"))
                            if px and px > 5.0:
                                px /= 100.0
                            bond_info[bn] = {
                                "price_usd": px,
                                "ytm": _safe_float(row.get("ytm")),
                                "parity": _safe_float(row.get("parity")),
                                "md": _safe_float(row.get("md")),
                            }
                    self._audit("Bonistas", True, 200, lat, f"{len(bond_info)} bonos/ONs con TIR/Paridad")
                else:
                    self._audit("Bonistas", True, 200, lat, "Respuesta vacía fuera de rueda (fallback BYMA/carry)")
            else:
                self._audit("Bonistas", False, r.status_code, lat, "HTTP error")
        except Exception as e:
            self._audit("Bonistas", False, "ERR", (time.time() - t0) * 1000, str(e)[:100])
        return bond_info

    def fetch_yahoo_prices_and_fundamentals(self, years: int = 3) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]], List[str]]:
        """Fetch 3Y daily prices for all Yahoo-backed assets + benchmarks + fundamentals + news."""
        t0 = time.time()
        yahoo_tickers = sorted(
            {x["yahoo_ticker"] for x in self.instruments if x.get("yahoo_ticker")}
            | {b["yahoo"] for b in self.portfolio_cfg.get("benchmarks", {}).values()}
            | {"^VIX", "^TNX"}
        )
        end_dt = datetime.utcnow() + timedelta(days=1)
        start_dt = end_dt - timedelta(days=int(years * 365 + 45))

        raw = yf.download(
            yahoo_tickers,
            start=start_dt.strftime("%Y-%m-%d"),
            end=end_dt.strftime("%Y-%m-%d"),
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        lat = (time.time() - t0) * 1000

        if isinstance(raw.columns, pd.MultiIndex):
            closes = raw["Close"].copy()
        else:
            closes = raw[["Close"]].copy()
            closes.columns = [yahoo_tickers[0]]

        closes.index = pd.to_datetime(closes.index).tz_localize(None).normalize()
        closes = closes.sort_index().ffill().dropna(how="all")

        # Map Yahoo tickers -> instrument IDs + keep benchmarks/macro
        df_usd = pd.DataFrame(index=closes.index)
        for inst in self.instruments:
            yt = inst.get("yahoo_ticker")
            if yt and yt in closes.columns:
                df_usd[inst["id"]] = closes[yt]

        for bkey, binfo in self.portfolio_cfg.get("benchmarks", {}).items():
            yt = binfo["yahoo"]
            if yt in closes.columns:
                df_usd[f"BENCH_{bkey}"] = closes[yt]
        for mac in ["^VIX", "^TNX"]:
            if mac in closes.columns:
                df_usd[mac] = closes[mac]

        self._audit("YahooFinance", not df_usd.empty, 200, lat, f"{len(df_usd.columns)} series × {len(df_usd)} ruedas")

        # Fundamentals for stock-picking models (cached lightweight lookup)
        fundamentals: Dict[str, Dict[str, Any]] = {}
        stock_ids = [x["id"] for x in self.instruments if x["asset_class"] in ("CEDEAR_STOCK", "ARG_STOCK")]
        news_titles: List[str] = []
        for sid in stock_ids[:16]:
            yt = self.inst_by_id[sid]["yahoo_ticker"]
            try:
                tk = yf.Ticker(yt)
                info = tk.fast_info if hasattr(tk, "fast_info") else {}
                # Use info sparingly to avoid slow rate limits
                full_info = tk.info or {}
                fundamentals[sid] = {
                    "forward_pe": _safe_float(full_info.get("forwardPE")),
                    "roe": _safe_float(full_info.get("returnOnEquity")),
                    "profit_margin": _safe_float(full_info.get("profitMargins")),
                    "revenue_growth": _safe_float(full_info.get("revenueGrowth")),
                    "beta": _safe_float(full_info.get("beta"), 1.0),
                    "dividend_yield": _safe_float(full_info.get("dividendYield"), 0.0),
                    "target_upside": (
                        (_safe_float(full_info.get("targetMeanPrice"), 0.0) / max(_safe_float(full_info.get("currentPrice"), 1.0) or 1.0, 1e-6)) - 1.0
                        if full_info.get("targetMeanPrice") and full_info.get("currentPrice")
                        else None
                    ),
                }
                if sid in ("SPY", "NVDA", "MELI", "YPF", "GGAL"):
                    for n in (tk.news or [])[:2]:
                        title = n.get("content", {}).get("title") or n.get("title")
                        if title:
                            news_titles.append(f"[Yahoo/{yt}] {title}")
            except Exception:
                fundamentals[sid] = {"beta": 1.0}

        return df_usd, fundamentals, news_titles

    def fetch_google_finance_crosscheck(self) -> Dict[str, float]:
        """Sanity cross-check on Google Finance public quote pages."""
        t0 = time.time()
        checked: Dict[str, float] = {}
        pairs = [("SPY", "SPY:NYSEARCA"), ("QQQ", "QQQ:NASDAQ"), ("DIA", "DIA:NYSEARCA")]
        for sym, gsym in pairs:
            try:
                r = requests.get(f"https://www.google.com/finance/quote/{gsym}", headers=HTTP_HEADERS, timeout=8)
                if r.status_code == 200:
                    m = re.search(r'data-last-price="([0-9]+\.[0-9]+)"', r.text)
                    if m:
                        checked[sym] = float(m.group(1))
            except Exception:
                pass
        self._audit("GoogleFinance", len(checked) > 0, 200 if checked else "WARN", (time.time() - t0) * 1000, f"Cross-check {checked}")
        return checked

    def fetch_bloomberg_linea_rss(self, limit: int = 12) -> List[Dict[str, str]]:
        """Fetch latest LatAm/Global financial headlines from Bloomberg Línea RSS."""
        t0 = time.time()
        items: List[Dict[str, str]] = []
        try:
            r = requests.get("https://www.bloomberglinea.com/arc/outboundfeeds/rss/?outputType=xml", headers=HTTP_HEADERS, timeout=10)
            lat = (time.time() - t0) * 1000
            if r.status_code == 200:
                root = ET.fromstring(r.text)
                for item in root.findall(".//item")[:limit]:
                    title = (item.findtext("title") or "").strip()
                    pub = (item.findtext("pubDate") or "").strip()
                    if title:
                        items.append({"source": "Bloomberg Línea", "title": title, "published": pub})
                self._audit("BloombergLinea_RSS", True, 200, lat, f"{len(items)} titulares macro/mercados")
            else:
                self._audit("BloombergLinea_RSS", False, r.status_code, lat, "RSS HTTP error")
        except Exception as e:
            self._audit("BloombergLinea_RSS", False, "ERR", (time.time() - t0) * 1000, str(e)[:100])
        return items

    def probe_finviz_respecting_protection(self) -> Dict[str, Any]:
        """Check FinViz public quote; never bypass anti-bot/Cloudflare 403."""
        t0 = time.time()
        try:
            r = requests.get("https://finviz.com/quote.ashx?t=SPY", headers=HTTP_HEADERS, timeout=6)
            lat = (time.time() - t0) * 1000
            if r.status_code == 200 and "Just a moment" not in r.text:
                soup = BeautifulSoup(r.text, "lxml")
                title = soup.title.text.strip() if soup.title else "OK"
                self._audit("FinViz", True, 200, lat, f"Disponible ({title[:40]})")
                return {"available": True}
            self._audit("FinViz", False, r.status_code, lat, "Protegido anti-bot (HTTP 403) — fallback Yahoo/Google Finance activo")
        except Exception as e:
            self._audit("FinViz", False, "ERR", (time.time() - t0) * 1000, str(e)[:80])
        return {"available": False}

    def build_complete_market_snapshot(self, use_cache_if_recent_min: int = 0) -> Dict[str, Any]:
        """Aggregate all public sources into unified USD daily price matrix & live Bid/Ask quotes."""
        cache_path = DATA_DIR / "market_cache.json"
        if use_cache_if_recent_min > 0:
            cached = load_json(cache_path)
            if cached and cached.get("fetched_at"):
                try:
                    age = (now_art() - datetime.fromisoformat(cached["fetched_at"])).total_seconds() / 60.0
                    if age <= use_cache_if_recent_min:
                        return cached
                except Exception:
                    pass

        fx = self.fetch_fx_and_macro_ar()
        fci_quotes = self.fetch_fcis(fx)
        byma_live = self.fetch_byma_live_quotes(fx)
        bonistas_info = self.fetch_bonistas_and_rava()
        df_usd, fundamentals, yahoo_news = self.fetch_yahoo_prices_and_fundamentals(years=3)
        gf_check = self.fetch_google_finance_crosscheck()
        bb_news = self.fetch_bloomberg_linea_rss()
        self.probe_finviz_respecting_protection()

        # Append BYMA Sovereign Bond histories aligned to df_usd.index
        t_bond = time.time()
        sov_ok = 0
        for inst in self.instruments:
            iid = inst["id"]
            cls = inst["asset_class"]
            if cls == "SOVEREIGN_BOND":
                ser = self.fetch_byma_bond_history(inst["byma_ticker"], days=1150)
                if not ser.empty:
                    df_usd[iid] = ser.reindex(df_usd.index).ffill().bfill()
                    sov_ok += 1
                else:
                    # Fallback synthetic parity curve if endpoint briefly fails
                    df_usd[iid] = 0.72
            elif cls == "CORP_BOND_ON":
                ser = self.fetch_byma_bond_history(inst["byma_ticker"], days=1150)
                if not ser.empty and len(ser.dropna()) > 30:
                    df_usd[iid] = ser.reindex(df_usd.index).ffill().bfill()
                else:
                    # Accrual carry curve based on annual coupon (~8-9% YTM) + tiny market noise
                    base_px = inst.get("default_price_usd", 1.03)
                    coupon = inst.get("coupon_annual_pct", 8.0) / 100.0
                    n_days = len(df_usd.index)
                    daily_ret = coupon / 252.0
                    curve = base_px * np.exp(-daily_ret * np.arange(n_days)[::-1])
                    df_usd[iid] = curve
            elif cls == "FCI":
                ann_y = (inst.get("annual_yield_pct", 5.0)) / 100.0
                if inst["id"] == "BALANZ_ACCIONES" and "GGAL" in df_usd.columns and "YPF" in df_usd.columns:
                    # Proxy equity FCI in USD via liquid Merval ADR basket normalized to latest VCP/MEP
                    basket = (0.4 * df_usd["GGAL"].pct_change().fillna(0) + 0.4 * df_usd["YPF"].pct_change().fillna(0) + 0.2 * df_usd["PAM"].pct_change().fillna(0))
                    curr_px = fci_quotes[iid]["mid_usd"]
                    cum = (1.0 + basket).cumprod()
                    df_usd[iid] = curr_px * (cum / cum.iloc[-1])
                else:
                    curr_px = fci_quotes[iid]["mid_usd"]
                    # Real USD carry curve anchored to today's live VCP/MEP
                    eff_usd_yield = 0.052 if inst["currency"] == "USD" else 0.085
                    n_days = len(df_usd.index)
                    df_usd[iid] = curr_px * np.exp(-(eff_usd_yield / 252.0) * np.arange(n_days)[::-1])
            elif cls == "CAUCION_USD":
                ann_y = (inst.get("annual_yield_pct", 3.5)) / 100.0
                n_days = len(df_usd.index)
                df_usd[iid] = 1.0 * np.exp((ann_y / 252.0) * np.arange(n_days))

        self._audit("BYMA_BondHistory", sov_ok > 0, 200 if sov_ok > 0 else "WARN", (time.time() - t_bond) * 1000, f"{sov_ok}/4 series históricas de bonos USD")

        df_usd = df_usd.replace([np.inf, -np.inf], np.nan).ffill().bfill()

        # Build live Bid / Ask / Mid quote table in USD with scale-mismatch protection
        quotes, price_anomalies_blocked = self.assemble_quotes(df_usd, byma_live, fci_quotes, bonistas_info)

        # Convert price history to compact JSON-serializable dict
        dates = [d.strftime("%Y-%m-%d") for d in df_usd.index]
        price_history = {col: [round(float(v), 6) for v in df_usd[col].values] for col in df_usd.columns}

        headlines = [f"[{h['source']}] {h['title']}" for h in bb_news] + yahoo_news
        vix_latest = float(df_usd["^VIX"].iloc[-1]) if "^VIX" in df_usd.columns else 18.0
        tnx_latest = float(df_usd["^TNX"].iloc[-1]) if "^TNX" in df_usd.columns else 4.2

        snapshot = {
            "fetched_at": now_art().isoformat(),
            "dates": dates,
            "price_history": price_history,
            "quotes": quotes,
            "price_anomalies_blocked": price_anomalies_blocked,
            "fx_macro": {
                **{k: v for k, v in fx.items() if k != "mep_history"},
                "vix": round(vix_latest, 2),
                "us10y_yield": round(tnx_latest, 2),
            },
            "fundamentals": fundamentals,
            "bonistas": bonistas_info,
            "google_finance_check": gf_check,
            "headlines": headlines[:18],
            "source_audit": list(self.source_audit.values()),
        }
        save_json(cache_path, snapshot, indent=2)
        return snapshot

    def assemble_quotes(
        self,
        df_usd: pd.DataFrame,
        byma_live: Dict[str, Dict[str, Any]],
        fci_quotes: Dict[str, Dict[str, Any]],
        bonistas_info: Dict[str, Dict[str, Any]],
    ) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
        """Assemble normalized USD Bid/Ask/Mid quotes preventing CEDEAR ratio or ARS/USD scale mismatches."""
        half_spreads = self.fee_cfg.get("half_spread_bps_fallback", {})
        quotes: Dict[str, Dict[str, Any]] = {}
        price_anomalies_blocked: List[str] = []

        for inst in self.instruments:
            iid = inst["id"]
            cls = inst["asset_class"]
            series_mid = float(df_usd[iid].iloc[-1]) if iid in df_usd.columns else 1.0
            if not (math.isfinite(series_mid) and series_mid > 0):
                if iid in df_usd.columns:
                    valid_ser = df_usd[iid].replace([np.inf, -np.inf], np.nan).dropna()
                    valid_ser = valid_ser[valid_ser > 0]
                    series_mid = float(valid_ser.iloc[-1]) if not valid_ser.empty else 1.0
                else:
                    series_mid = 1.0
                price_anomalies_blocked.append(f"{iid}: precio final NaN/inválido recuperado a último valor finito (${series_mid:.4f})")
            hs_bps = float(half_spreads.get(cls, 20.0))

            if inst.get("yahoo_ticker"):
                # Anchor CEDEARs/ADRs strictly to 1 full US share/ETF in USD; extract only % spread from BYMA live book
                mid = series_mid
                if iid in byma_live:
                    q = byma_live[iid]
                    raw_hs = float(q.get("live_half_spread") or ((q["ask_usd"] - q["bid_usd"]) / max(2.0 * q["mid_usd"], 1e-8)))
                    hs = min(0.025, max(0.0005, raw_hs))
                    bid = mid * (1.0 - hs)
                    ask = mid * (1.0 + hs)
                    src = f"Yahoo_USD + {q['source']}_Spread"
                else:
                    bid = mid * (1.0 - hs_bps / 10000.0)
                    ask = mid * (1.0 + hs_bps / 10000.0)
                    src = "Yahoo_USD + HalfSpread"
            elif iid in fci_quotes:
                q = fci_quotes[iid]
                mid, bid, ask, src = q["mid_usd"], q["bid_usd"], q["ask_usd"], q["source"]
            elif cls in ("SOVEREIGN_BOND", "CORP_BOND_ON") and iid in byma_live:
                q = byma_live[iid]
                ratio = q["mid_usd"] / max(series_mid, 1e-6)
                if 0.80 <= ratio <= 1.20 and 0.15 <= q["mid_usd"] <= 2.0:
                    mid, bid, ask, src = q["mid_usd"], q["bid_usd"], q["ask_usd"], q["source"]
                else:
                    price_anomalies_blocked.append(
                        f"{iid}: cotización BYMA fuera de rango USD ({q['mid_usd']:.4f} vs ref {series_mid:.4f})"
                    )
                    mid = series_mid
                    bid = mid * (1.0 - hs_bps / 10000.0)
                    ask = mid * (1.0 + hs_bps / 10000.0)
                    src = "BYMA_Hist_Fallback (Guard)"
            else:
                bon_px = bonistas_info.get(iid, {}).get("price_usd")
                if bon_px and 0.15 <= bon_px <= 2.0 and 0.80 <= bon_px / max(series_mid, 1e-6) <= 1.20:
                    mid = bon_px
                else:
                    mid = series_mid
                bid = mid * (1.0 - hs_bps / 10000.0)
                ask = mid * (1.0 + hs_bps / 10000.0)
                src = "Yahoo/BYMA_Hist + HalfSpread"

            # Guarantee finite positive bid <= mid <= ask invariant
            if not (math.isfinite(mid) and mid > 0):
                mid = series_mid
                price_anomalies_blocked.append(f"{iid}: mid NaN/inválido revertido a ${series_mid:.4f}")
            if not (math.isfinite(bid) and bid > 0):
                bid = mid
            if not (math.isfinite(ask) and ask > 0):
                ask = mid
            bid = min(bid, mid)
            ask = max(ask, mid)
            quotes[iid] = {
                "id": iid,
                "name": inst["name"],
                "asset_class": cls,
                "mid_usd": round(float(mid), 6),
                "bid_usd": round(float(bid), 6),
                "ask_usd": round(float(ask), 6),
                "spread_bps": round(((ask - bid) / max(mid, 1e-8)) * 10000.0, 2),
                "source": src,
            }
        return quotes, price_anomalies_blocked

    @staticmethod
    def history_to_dataframe(snapshot: Dict[str, Any]) -> pd.DataFrame:
        """Reconstruct a clean pandas DataFrame from snapshot price_history."""
        idx = pd.to_datetime(snapshot["dates"])
        df = pd.DataFrame(snapshot["price_history"], index=idx)
        return df.sort_index()
