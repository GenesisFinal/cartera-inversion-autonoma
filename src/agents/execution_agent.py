"""Agente 6: Mesa de Ejecución BYMA — Control de Horarios Reales, Ask/Bid y Enrutamiento Multi-Broker."""

from __future__ import annotations

from typing import Any, Dict, List

from src.broker_simulator import ArgentineBrokerSimulator
from src.market_calendar import MarketCalendar
from src.utils import now_art


class ExecutionAgent:
    """Executes orders strictly inside valid BYMA hours; queues orders when market is closed."""

    agent_id = "AGENT_6_EXECUTION_DESK"
    role_name = "Mesa de Ejecución BYMA"

    def __init__(
        self,
        calendar: MarketCalendar | None = None,
        broker: ArgentineBrokerSimulator | None = None,
    ) -> None:
        self.calendar = calendar or MarketCalendar()
        self.broker = broker or ArgentineBrokerSimulator()

    def run(
        self,
        mode: str,
        portfolio_state: Dict[str, Any],
        orders: List[Dict[str, Any]],
        snapshot: Dict[str, Any],
        transactions: List[Dict[str, Any]],
        movements: List[Dict[str, Any]],
        routing_mode: str = "best_execution",
    ) -> Dict[str, Any]:
        cal_status = self.calendar.status_summary()
        is_open = cal_status["is_byma_open"]
        quotes = snapshot.get("quotes", {})
        fx_macro = snapshot.get("fx_macro", {})

        # Bootstrap initializes the simulated account at the most recent valid BYMA closing session
        can_execute_now = is_open or (mode == "bootstrap" and len(transactions) == 0)
        exec_ts = now_art().isoformat() if is_open else cal_status["last_valid_session_art"]

        executed_txs: List[Dict[str, Any]] = []
        new_movements: List[Dict[str, Any]] = []
        pending_orders = list(portfolio_state.get("pending_orders", []))

        # Never stack stale pending_orders on top of freshly computed delta orders
        work_orders_map: Dict[str, Dict[str, Any]] = {}
        if can_execute_now:
            source_orders = orders if orders else pending_orders
            pending_orders = []
            for o in source_orders:
                work_orders_map[o["instrument_id"]] = dict(o)
        work_orders = list(work_orders_map.values()) if can_execute_now else list(orders)

        if not work_orders and not (can_execute_now is False and orders):
            self.broker.revalue_portfolio(portfolio_state, quotes, now_art().isoformat())
            return {
                "agent_id": self.agent_id,
                "role": self.role_name,
                "status": "OK",
                "market_open": is_open,
                "executed_count": 0,
                "queued_count": len(pending_orders),
                "total_fees_session_usd": 0.0,
                "summary": "Sin órdenes pendientes ni desvíos superiores al umbral deadband; cartera mantenida sin costos innecesarios.",
            }

        if not can_execute_now:
            # Strictly respect real BYMA operating hours: queue orders for next open (1 per instrument)
            existing_ids = {o["instrument_id"]: o for o in pending_orders}
            for o in orders:
                o_copy = dict(o)
                o_copy["queued_at"] = now_art().isoformat()
                o_copy["scheduled_for_open"] = cal_status["next_open_art"]
                existing_ids[o["instrument_id"]] = o_copy
            portfolio_state["pending_orders"] = list(existing_ids.values())
            self.broker.revalue_portfolio(portfolio_state, quotes, now_art().isoformat())
            return {
                "agent_id": self.agent_id,
                "role": self.role_name,
                "status": "QUEUED_MARKET_CLOSED",
                "market_open": False,
                "executed_count": 0,
                "queued_count": len(portfolio_state["pending_orders"]),
                "total_fees_session_usd": 0.0,
                "summary": (
                    f"Mercado BYMA cerrado ({cal_status['schedule_window']}). "
                    f"{len(portfolio_state['pending_orders'])} órdenes encoladas para la próxima apertura ({cal_status['next_open_art'][:16]})."
                ),
            }

        # Same-day opposite-side anti-whipsaw guard inside ExecutionDesk
        exec_day = exec_ts[:10]
        same_day_sides: Dict[str, set] = {}
        for t in transactions:
            if str(t.get("timestamp", ""))[:10] == exec_day:
                same_day_sides.setdefault(t["instrument_id"], set()).add(t["side"])

        # Execute SELLs first, then BUYs
        work_orders.sort(key=lambda o: (0 if o["side"] == "SELL" else 1, -float(o.get("notional_usd", 0.0))))
        session_fees = 0.0
        for o in work_orders:
            iid = o["instrument_id"]
            side = o["side"].upper()
            prior_sides = same_day_sides.get(iid, set())
            if not o.get("emergency_risk_override", False):
                if (side == "BUY" and "SELL" in prior_sides) or (side == "SELL" and "BUY" in prior_sides) or (side in prior_sides):
                    continue
            q = quotes.get(iid)
            if not q:
                continue
            tx, movs = self.broker.execute_order(
                portfolio_state=portfolio_state,
                instrument_id=iid,
                side=side,
                notional_usd=float(o["notional_usd"]),
                quote=q,
                rationale_note=o["rationale_note"],
                model_attribution=o.get("model_attribution", ["ENSEMBLE"]),
                execution_ts=exec_ts,
                fx_macro=fx_macro,
                routing_mode=routing_mode,
            )
            if tx:
                executed_txs.append(tx)
                transactions.append(tx)
                same_day_sides.setdefault(iid, set()).add(side)
                new_movements.extend(movs)
                movements.extend(movs)
                session_fees += float(tx["total_cost_usd"])

        portfolio_state["pending_orders"] = []
        self.broker.revalue_portfolio(portfolio_state, quotes, now_art().isoformat())

        brokers_used = sorted({t["broker"] for t in executed_txs})
        return {
            "agent_id": self.agent_id,
            "role": self.role_name,
            "status": "OK",
            "market_open": is_open,
            "execution_timestamp": exec_ts,
            "executed_count": len(executed_txs),
            "queued_count": 0,
            "brokers_used": brokers_used,
            "total_fees_session_usd": round(session_fees, 2),
            "summary": (
                f"Ejecutadas {len(executed_txs)} órdenes en horario válido BYMA ({exec_ts[:16]} ART) "
                f"vía {', '.join(brokers_used) or 'N/A'} a precios reales Ask/Bid. Costos totales: ${session_fees:,.2f} USD."
            ),
        }
