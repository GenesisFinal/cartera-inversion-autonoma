"""Realistic Argentine Multi-Broker Execution & Accounting Simulator.

Models Balanz Capital, IOL InvertirOnline, and Consultatio Plus:
- BUY orders execute at Ask (precio de venta al que accedés).
- SELL orders execute at Bid (precio de compra al que accedés).
- Computes exact Commission + BYMA Derechos de Mercado + IVA (21% when applicable) + FX spread.
- Compares counterfactual execution cost across all 3 brokers and selects optimal routing.
- Maintains strict double-entry accounting: portfolio_state, transactions, and movements ledger.
"""

from __future__ import annotations

import math
import uuid
from typing import Any, Dict, List, Tuple

from src.utils import load_config


class ArgentineBrokerSimulator:
    """Simulates regulated BYMA/FCI execution across Balanz, IOL, and Consultatio."""

    def __init__(self, fee_cfg: Dict[str, Any] | None = None, universe_cfg: Dict[str, Any] | None = None) -> None:
        self.fee_cfg = fee_cfg or load_config("broker_fees.json")
        self.universe_cfg = universe_cfg or load_config("universe.json")
        self.inst_by_id = {x["id"]: x for x in self.universe_cfg.get("instruments", [])}
        self.iva_rate = float(self.fee_cfg.get("iva_rate", 0.21))
        self.brokers = self.fee_cfg.get("brokers", {})

    def calculate_broker_fees(
        self,
        broker: str,
        asset_class: str,
        gross_usd: float,
        monthly_volume_usd: float = 0.0,
        caucion_days: int = 7,
        currency: str = "USD",
        fx_macro: Dict[str, Any] | None = None,
    ) -> Dict[str, float]:
        """Compute exact Commission, BYMA Derechos, IVA, FX spread, and Total Cost in USD."""
        if gross_usd <= 0 or asset_class == "CASH_USD":
            return {
                "commission_usd": 0.0,
                "byma_fee_usd": 0.0,
                "iva_usd": 0.0,
                "fx_spread_usd": 0.0,
                "total_cost_usd": 0.0,
                "effective_bps": 0.0,
            }

        b_cfg = self.brokers.get(broker, self.brokers.get("BALANZ", {}))
        rules = b_cfg.get("rules", {})
        rule = rules.get(asset_class, rules.get("CEDEAR_ETF", {}))

        if asset_class == "CAUCION_USD":
            ann_comm = float(rule.get("annualized_commission_pct", 0.005))
            ann_byma = float(rule.get("annualized_byma_fee_pct", 0.00045))
            factor = caucion_days / 365.0
            commission_usd = gross_usd * ann_comm * factor
            byma_fee_usd = gross_usd * ann_byma * factor
        else:
            comm_pct = float(rule.get("commission_pct", 0.005))
            byma_pct = float(rule.get("byma_fee_pct", 0.0005))
            tier_kind = rule.get("uses_volume_tier")
            if tier_kind and "volume_tiers_usd" in b_cfg:
                for tier in b_cfg["volume_tiers_usd"]:
                    if monthly_volume_usd >= float(tier.get("min_monthly_volume_usd", 0.0)):
                        comm_pct = float(tier.get(f"{tier_kind}_commission_pct", comm_pct))
                        break
            commission_usd = gross_usd * comm_pct
            byma_fee_usd = gross_usd * byma_pct

        iva_usd = (commission_usd + byma_fee_usd) * self.iva_rate if rule.get("iva_applies", True) else 0.0

        # If asset trades in ARS_MEP (like ARS FCI), account for realistic MEP half-spread on conversion
        fx_spread_usd = 0.0
        if currency == "ARS_MEP":
            if fx_macro and fx_macro.get("mep_buy") and fx_macro.get("mep_sell"):
                mep_mid = (fx_macro["mep_buy"] + fx_macro["mep_sell"]) / 2.0
                half_fx = (fx_macro["mep_sell"] - fx_macro["mep_buy"]) / (2.0 * max(mep_mid, 1.0))
                fx_spread_usd = gross_usd * max(half_fx, 0.0015)
            else:
                fx_spread_usd = gross_usd * 0.0025

        total_cost_usd = commission_usd + byma_fee_usd + iva_usd + fx_spread_usd
        eff_bps = (total_cost_usd / max(gross_usd, 1e-8)) * 10000.0
        return {
            "commission_usd": round(commission_usd, 4),
            "byma_fee_usd": round(byma_fee_usd, 4),
            "iva_usd": round(iva_usd, 4),
            "fx_spread_usd": round(fx_spread_usd, 4),
            "total_cost_usd": round(total_cost_usd, 4),
            "effective_bps": round(eff_bps, 2),
        }

    def compare_all_brokers(
        self,
        instrument_id: str,
        gross_usd: float,
        monthly_volume_by_broker: Dict[str, float] | None = None,
        fx_macro: Dict[str, Any] | None = None,
    ) -> Tuple[str, Dict[str, Dict[str, float]]]:
        """Compare execution costs across BALANZ, IOL, CONSULTATIO and pick optimal broker."""
        inst = self.inst_by_id.get(instrument_id, {})
        asset_class = inst.get("asset_class", "CEDEAR_ETF")
        currency = inst.get("currency", "USD")
        preferred = inst.get("preferred_broker", "BALANZ")
        vols = monthly_volume_by_broker or {}

        comparison: Dict[str, Dict[str, float]] = {}
        for bname in ["BALANZ", "IOL", "CONSULTATIO"]:
            comparison[bname] = self.calculate_broker_fees(
                broker=bname,
                asset_class=asset_class,
                gross_usd=gross_usd,
                monthly_volume_usd=float(vols.get(bname, 0.0)),
                fx_macro=fx_macro,
            )

        # FCI routing respects manager platform (Balanz vs Consultatio)
        if asset_class == "FCI":
            chosen = preferred if preferred in comparison else "BALANZ"
            return chosen, comparison

        # Pick minimum cost; break ties in favor of instrument's preferred broker (or BALANZ)
        min_cost = min(v["total_cost_usd"] for v in comparison.values())
        if comparison[preferred]["total_cost_usd"] <= min_cost + 0.01:
            chosen = preferred
        else:
            chosen = min(comparison.keys(), key=lambda k: comparison[k]["total_cost_usd"])
        return chosen, comparison

    def execute_order(
        self,
        portfolio_state: Dict[str, Any],
        instrument_id: str,
        side: str,
        notional_usd: float,
        quote: Dict[str, Any],
        rationale_note: str,
        model_attribution: List[str],
        execution_ts: str,
        fx_macro: Dict[str, Any] | None = None,
        routing_mode: str = "best_execution",
    ) -> Tuple[Dict[str, Any] | None, List[Dict[str, Any]]]:
        """Execute a BUY or SELL order against Ask/Bid, updating portfolio_state in-place.

        Returns (transaction_record, new_movements_list). Returns (None, []) if skipped.
        """
        side = side.upper()
        if side not in ("BUY", "SELL") or not math.isfinite(notional_usd) or notional_usd <= 5.0:
            return None, []

        inst = self.inst_by_id.get(instrument_id, {})
        asset_class = inst.get("asset_class", "CEDEAR_ETF")
        mid_px = float(quote["mid_usd"])
        bid_px = float(quote["bid_usd"])
        ask_px = float(quote["ask_usd"])

        if not (math.isfinite(mid_px) and mid_px > 0 and math.isfinite(bid_px) and bid_px > 0 and math.isfinite(ask_px) and ask_px > 0):
            return None, []

        # Strict Microstructure Rule:
        # BUY executes at ASK (>= mid); SELL executes at BID (<= mid).
        exec_px = max(ask_px, mid_px) if side == "BUY" else min(bid_px, mid_px)
        if not (math.isfinite(exec_px) and exec_px > 0):
            return None, []

        # Reset monthly broker volume tiers at the start of each calendar month (e.g., IOL escalafones)
        tx_month = str(execution_ts)[:7]
        if portfolio_state.get("monthly_volume_month") != tx_month:
            portfolio_state["monthly_volume_by_broker_usd"] = {"BALANZ": 0.0, "IOL": 0.0, "CONSULTATIO": 0.0}
            portfolio_state["monthly_volume_month"] = tx_month
        vols = portfolio_state.get("monthly_volume_by_broker_usd", {"BALANZ": 0.0, "IOL": 0.0, "CONSULTATIO": 0.0})
        if routing_mode == "best_execution":
            broker, broker_comp = self.compare_all_brokers(instrument_id, notional_usd, vols, fx_macro)
        else:
            broker = inst.get("preferred_broker", "BALANZ")
            _, broker_comp = self.compare_all_brokers(instrument_id, notional_usd, vols, fx_macro)

        positions = portfolio_state.setdefault("positions", {})
        cash_usd = float(portfolio_state.get("cash_usd", 0.0))
        if not math.isfinite(cash_usd):
            return None, []

        if side == "BUY":
            # Ensure gross + fees <= available cash
            est_fees = self.calculate_broker_fees(broker, asset_class, notional_usd, vols.get(broker, 0.0), fx_macro=fx_macro)
            max_affordable_gross = max(0.0, cash_usd - est_fees["total_cost_usd"] - 0.50)
            gross_usd = min(notional_usd, max_affordable_gross)
            if gross_usd < 15.0:
                return None, []
            fees = self.calculate_broker_fees(broker, asset_class, gross_usd, vols.get(broker, 0.0), fx_macro=fx_macro)
            qty = gross_usd / exec_px
            total_debit = gross_usd + fees["total_cost_usd"]
            if total_debit > cash_usd + 1e-6:
                return None, []

            portfolio_state["cash_usd"] = round(cash_usd - total_debit, 4)
            pos = positions.get(instrument_id)
            if pos:
                old_qty = float(pos["quantity"])
                old_cost = float(pos["avg_cost_usd"]) * old_qty
                new_qty = old_qty + qty
                pos["quantity"] = round(new_qty, 6)
                pos["avg_cost_usd"] = round((old_cost + total_debit) / max(new_qty, 1e-9), 6)
                pos["broker"] = broker
                pos["last_updated"] = execution_ts
                pos["models"] = sorted(set(pos.get("models", []) + model_attribution))
            else:
                positions[instrument_id] = {
                    "id": instrument_id,
                    "name": inst.get("name", instrument_id),
                    "asset_class": asset_class,
                    "broker": broker,
                    "quantity": round(qty, 6),
                    "avg_cost_usd": round(total_debit / max(qty, 1e-9), 6),
                    "last_price_usd": round(mid_px, 6),
                    "bid_usd": round(bid_px, 6),
                    "ask_usd": round(ask_px, 6),
                    "market_value_usd": round(qty * mid_px, 4),
                    "unrealized_pnl_usd": round(qty * mid_px - total_debit, 4),
                    "unrealized_pnl_pct": round(((qty * mid_px / max(total_debit, 1e-9)) - 1.0) * 100.0, 2),
                    "models": model_attribution,
                    "opened_at": execution_ts,
                    "last_updated": execution_ts,
                }
            cash_delta = -total_debit
            net_usd = total_debit
            realized_pnl_usd = 0.0
        else:  # SELL
            pos = positions.get(instrument_id)
            if not pos or float(pos["quantity"]) <= 0:
                return None, []
            pos_val = float(pos["quantity"]) * exec_px
            gross_usd = min(notional_usd, pos_val)
            if gross_usd < 10.0 and gross_usd < pos_val * 0.99:
                return None, []
            qty = min(float(pos["quantity"]), gross_usd / exec_px)
            gross_usd = qty * exec_px
            fees = self.calculate_broker_fees(broker, asset_class, gross_usd, vols.get(broker, 0.0), fx_macro=fx_macro)
            net_credit = gross_usd - fees["total_cost_usd"]
            cost_basis_sold = qty * float(pos["avg_cost_usd"])
            realized_pnl_usd = round(net_credit - cost_basis_sold, 4)

            portfolio_state["cash_usd"] = round(cash_usd + net_credit, 4)
            rem_qty = float(pos["quantity"]) - qty
            if rem_qty <= 1e-6 or rem_qty * mid_px < 5.0:
                # Close position cleanly if residual < $5
                positions.pop(instrument_id, None)
            else:
                pos["quantity"] = round(rem_qty, 6)
                pos["last_price_usd"] = round(mid_px, 6)
                pos["market_value_usd"] = round(rem_qty * mid_px, 4)
                pos["last_updated"] = execution_ts
            cash_delta = net_credit
            net_usd = net_credit

        vols[broker] = round(float(vols.get(broker, 0.0)) + gross_usd, 2)
        portfolio_state["monthly_volume_by_broker_usd"] = vols
        portfolio_state["cumulative_fees_usd"] = round(float(portfolio_state.get("cumulative_fees_usd", 0.0)) + fees["total_cost_usd"], 4)
        if side == "SELL":
            portfolio_state["realized_pnl_usd"] = round(float(portfolio_state.get("realized_pnl_usd", 0.0)) + realized_pnl_usd, 4)

        tx_id = f"TX-{execution_ts[:10].replace('-', '')}-{uuid.uuid4().hex[:6].upper()}"
        slippage_vs_mid_usd = round(abs(exec_px - mid_px) * qty, 4)

        tx_record = {
            "tx_id": tx_id,
            "timestamp": execution_ts,
            "side": side,
            "instrument_id": instrument_id,
            "instrument_name": inst.get("name", instrument_id),
            "asset_class": asset_class,
            "broker": broker,
            "quantity": round(qty, 6),
            "mid_price_usd": round(mid_px, 6),
            "bid_price_usd": round(bid_px, 6),
            "ask_price_usd": round(ask_px, 6),
            "execution_price_usd": round(exec_px, 6),
            "gross_usd": round(gross_usd, 4),
            "commission_usd": fees["commission_usd"],
            "byma_fee_usd": fees["byma_fee_usd"],
            "iva_usd": fees["iva_usd"],
            "fx_spread_usd": fees["fx_spread_usd"],
            "slippage_vs_mid_usd": slippage_vs_mid_usd,
            "total_cost_usd": fees["total_cost_usd"],
            "net_cash_impact_usd": round(cash_delta, 4),
            "net_usd": round(net_usd, 4),
            "realized_pnl_usd": realized_pnl_usd,
            "broker_cost_comparison": broker_comp,
            "model_attribution": model_attribution,
            "rationale_note": rationale_note,
        }

        # Double-entry itemized movements ledger
        movements: List[Dict[str, Any]] = []
        running = cash_usd
        principal_delta = -gross_usd if side == "BUY" else gross_usd
        running = round(running + principal_delta, 4)
        movements.append({
            "mov_id": f"MOV-{uuid.uuid4().hex[:8].upper()}",
            "tx_id": tx_id,
            "timestamp": execution_ts,
            "type": "COMPRA_ACTIVO" if side == "BUY" else "VENTA_ACTIVO",
            "instrument_id": instrument_id,
            "broker": broker,
            "amount_usd": round(principal_delta, 4),
            "balance_after_usd": running,
            "detail": f"{'Compra' if side == 'BUY' else 'Venta'} {qty:.4f} u. de {instrument_id} @ ${exec_px:.4f} ({'Ask' if side == 'BUY' else 'Bid'})",
        })

        fee_items = [
            ("COMISION_BROKER", fees["commission_usd"], f"Comisión {broker}"),
            ("DERECHO_MERCADO_BYMA", fees["byma_fee_usd"], "Derecho de Mercado BYMA"),
            ("IVA_21", fees["iva_usd"], "IVA 21% sobre aranceles"),
            ("SPREAD_FX_MEP", fees["fx_spread_usd"], "Spread implícito conversión MEP"),
        ]
        for ftype, fval, fdesc in fee_items:
            if fval > 0:
                running = round(running - fval, 4)
                movements.append({
                    "mov_id": f"MOV-{uuid.uuid4().hex[:8].upper()}",
                    "tx_id": tx_id,
                    "timestamp": execution_ts,
                    "type": ftype,
                    "instrument_id": instrument_id,
                    "broker": broker,
                    "amount_usd": round(-fval, 4),
                    "balance_after_usd": running,
                    "detail": f"{fdesc} ({instrument_id})",
                })

        return tx_record, movements

    @staticmethod
    def revalue_portfolio(portfolio_state: Dict[str, Any], quotes: Dict[str, Dict[str, Any]], timestamp: str) -> Dict[str, Any]:
        """Mark all positions to market in USD and enforce cash + positions == NAV invariant."""
        positions = portfolio_state.get("positions", {})
        blocked_anomalies: List[str] = []
        total_pos_val = 0.0
        total_unrealized = 0.0
        for iid, pos in positions.items():
            q = quotes.get(iid)
            prev_px = float(pos.get("last_price_usd", 0.0))
            raw_mid = float(q["mid_usd"]) if q else prev_px
            if not (math.isfinite(raw_mid) and raw_mid > 0):
                blocked_anomalies.append(
                    f"{iid}: precio NaN/inválido bloqueado en valuación (se mantiene ${prev_px:.4f})"
                )
                mid = prev_px if (math.isfinite(prev_px) and prev_px > 0) else 0.0
                bid = float(pos.get("bid_usd", mid))
                ask = float(pos.get("ask_usd", mid))
                if not (math.isfinite(bid) and bid > 0):
                    bid = mid
                if not (math.isfinite(ask) and ask > 0):
                    ask = mid
            elif prev_px > 0 and abs((raw_mid / prev_px) - 1.0) > 0.35:
                blocked_anomalies.append(
                    f"{iid}: salto anómalo de valuación bloqueado (${prev_px:.4f} -> ${raw_mid:.4f})"
                )
                mid = prev_px
                bid = float(pos.get("bid_usd", prev_px))
                ask = float(pos.get("ask_usd", prev_px))
            else:
                mid = raw_mid
                raw_bid = float(q["bid_usd"]) if q else mid
                raw_ask = float(q["ask_usd"]) if q else mid
                bid = raw_bid if (math.isfinite(raw_bid) and raw_bid > 0) else mid
                ask = raw_ask if (math.isfinite(raw_ask) and raw_ask > 0) else mid
            qty = float(pos["quantity"])
            mkt_val = qty * mid
            cost_val = qty * float(pos["avg_cost_usd"])
            unr = mkt_val - cost_val
            pos["last_price_usd"] = round(mid, 6)
            pos["bid_usd"] = round(bid, 6)
            pos["ask_usd"] = round(ask, 6)
            pos["market_value_usd"] = round(mkt_val, 4)
            pos["unrealized_pnl_usd"] = round(unr, 4)
            pos["unrealized_pnl_pct"] = round(((mkt_val / max(cost_val, 1e-9)) - 1.0) * 100.0, 2)
            pos["last_updated"] = timestamp
            total_pos_val += mkt_val
            total_unrealized += unr

        portfolio_state["price_anomalies_blocked"] = blocked_anomalies

        cash_usd = float(portfolio_state.get("cash_usd", 0.0))
        nav_usd = round(cash_usd + total_pos_val, 4)
        init_cap = float(portfolio_state.get("initial_capital_usd", 100000.0))
        peak_nav = max(float(portfolio_state.get("peak_nav_usd", init_cap)), nav_usd)
        dd_pct = ((nav_usd / max(peak_nav, 1e-9)) - 1.0) * 100.0

        for pos in positions.values():
            pos["weight_pct"] = round((float(pos["market_value_usd"]) / max(nav_usd, 1e-9)) * 100.0, 2)

        portfolio_state["positions_value_usd"] = round(total_pos_val, 4)
        portfolio_state["nav_usd"] = nav_usd
        portfolio_state["peak_nav_usd"] = round(peak_nav, 4)
        portfolio_state["current_drawdown_pct"] = round(dd_pct, 2)
        portfolio_state["total_return_pct"] = round(((nav_usd / max(init_cap, 1e-9)) - 1.0) * 100.0, 2)
        portfolio_state["unrealized_pnl_usd"] = round(total_unrealized, 4)
        portfolio_state["last_valuation_at"] = timestamp
        return portfolio_state
