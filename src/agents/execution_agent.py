"""Agente 6: Mesa de Ejecución BYMA — Control de Horarios Reales, Ask/Bid y Enrutamiento Multi-Broker."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

from src.broker_simulator import ArgentineBrokerSimulator
from src.market_calendar import MarketCalendar
from src.utils import ART_TZ, now_art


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
        now_dt: datetime | None = None,
    ) -> Dict[str, Any]:
        ref_now = (now_dt.replace(tzinfo=ART_TZ) if (now_dt and now_dt.tzinfo is None) else (now_dt.astimezone(ART_TZ) if now_dt else now_art()))
        cal_status = self.calendar.status_summary(ref_now)
        is_open = cal_status["is_byma_open"]
        quotes = snapshot.get("quotes", {})
        fx_macro = snapshot.get("fx_macro", {})

        # Allow execution when:
        # 1. Inside live BYMA operating hours (11:00-17:00 ART, Mon-Fri, non-holiday)
        # 2. Initial bootstrap deploy (stamped at last valid BYMA closing session)
        # 3. Delayed GitHub Actions cron on a valid BYMA trading day within 18h of last close (stamped at 16:45 ART)
        delayed_cron_fill = False
        last_sess = datetime.fromisoformat(cal_status["last_valid_session_art"])
        age_since_last_sess_s = (ref_now - last_sess).total_seconds()
        if is_open:
            can_execute_now = True
            exec_ts = ref_now.isoformat()
        elif mode == "bootstrap" and len(transactions) == 0:
            can_execute_now = True
            exec_ts = cal_status["last_valid_session_art"]
        elif mode == "market_run" and cal_status["is_trading_day"] and 0 <= age_since_last_sess_s <= 18 * 3600:
            can_execute_now = True
            delayed_cron_fill = True
            exec_ts = cal_status["last_valid_session_art"]
        else:
            can_execute_now = False
            exec_ts = cal_status["last_valid_session_art"]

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
        delay_note = " (cierre BYMA 16:45 ART por demora de cron GitHub)" if delayed_cron_fill else ""
        return {
            "agent_id": self.agent_id,
            "role": self.role_name,
            "status": "OK",
            "market_open": is_open,
            "delayed_cron_fill": delayed_cron_fill,
            "execution_timestamp": exec_ts,
            "executed_count": len(executed_txs),
            "queued_count": 0,
            "brokers_used": brokers_used,
            "total_fees_session_usd": round(session_fees, 2),
            "summary": (
                f"Ejecutadas {len(executed_txs)} órdenes en horario válido BYMA ({exec_ts[:16]} ART){delay_note} "
                f"vía {', '.join(brokers_used) or 'N/A'} a precios reales Ask/Bid. Costos totales: ${session_fees:,.2f} USD."
            ),
        }
