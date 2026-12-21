"""Workflow multi-agente adversarial para Cartera de Inversión USD."""
import csv
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(WORKSPACES[0]) if WORKSPACES else Path("/Users/andresmoll/Google Drive/Mi unidad/IA/Cartera de Inversión")
COMMITTEE_DIR = ROOT / "committee"
MEMOS_DIR = COMMITTEE_DIR / "memos"
DOSSIER_PATH = COMMITTEE_DIR / "latest_dossier.json"
CSV_PATH = COMMITTEE_DIR / "decision_log.csv"

AGENT_SCHEMA = {
    "type": "object",
    "properties": {
        "agente": {"type": "string"},
        "postura": {"type": "string", "enum": ["APROBAR", "APROBAR_CON_CONDICIONES", "DIFERIR", "RECHAZAR"]},
        "conviccion_1_10": {"type": "integer"},
        "tesis_central": {"type": "string"},
        "argumentos_con_datos": {"type": "array", "items": {"type": "string"}},
        "riesgos_o_sesgos": {"type": "array", "items": {"type": "string"}},
        "recomendacion_concreta": {"type": "string"},
        "trigger_invalidacion": {"type": "string"},
    },
    "required": [
        "agente",
        "postura",
        "conviccion_1_10",
        "tesis_central",
        "argumentos_con_datos",
        "riesgos_o_sesgos",
        "recomendacion_concreta",
        "trigger_invalidacion",
    ],
}

CHAIR_SCHEMA = {
    "type": "object",
    "properties": {
        "veredicto": {"type": "string", "enum": ["APROBAR", "APROBAR_CON_CONDICIONES", "DIFERIR", "RECHAZAR"]},
        "resumen_ejecutivo": {"type": "string"},
        "puntos_de_acuerdo": {"type": "array", "items": {"type": "string"}},
        "tensiones_no_resueltas": {"type": "array", "items": {"type": "string"}},
        "plan_de_accion": {"type": "string"},
        "sesgo_principal_detectado": {"type": "string"},
        "sesgos_secundarios": {"type": "array", "items": {"type": "string"}},
        "premortem_resumen": {"type": "string"},
        "trigger_invalidacion": {"type": "string"},
        "criterios_auditoria_30d_90d": {"type": "string"},
        "memo_markdown": {"type": "string"},
    },
    "required": [
        "veredicto",
        "resumen_ejecutivo",
        "puntos_de_acuerdo",
        "tensiones_no_resueltas",
        "plan_de_accion",
        "sesgo_principal_detectado",
        "sesgos_secundarios",
        "premortem_resumen",
        "trigger_invalidacion",
        "criterios_auditoria_30d_90d",
        "memo_markdown",
    ],
}

CSV_HEADERS = [
    "Fecha",
    "Propuesta",
    "NAV_USD",
    "Regimen_Macro",
    "Voto_Macro",
    "Voto_Fundamental",
    "Voto_Riesgo",
    "Voto_Diablo",
    "Veredicto_Comite",
    "Accion_Recomendada",
    "Sesgo_Principal",
    "Premortem",
    "Trigger_Invalidacion",
    "Memo_Google_Doc",
    "Revision_30d",
    "Sesgo_Confirmado",
]

phase("1. Carga de dossier cuantitativo")
dossier = json.loads(DOSSIER_PATH.read_text(encoding="utf-8"))
proposal = (args.get("proposal") if isinstance(args, dict) and args.get("proposal") else dossier["proposal"])
dossier["proposal"] = proposal
dossier_json_str = json.dumps(dossier, ensure_ascii=False, indent=2)
log(f"Dossier cargado: NAV USD {dossier['summary']['nav_usd']:,.2f} | Caja {dossier['summary']['cash_pct']:.2f}% | Rotación {dossier['summary']['monthly_turnover_pct']:.1f}%")

phase("2. Debate adversarial en paralelo (4 agentes)")
mandates = [
    {
        "key": "macro",
        "role": "Macro Argentina y EE.UU.",
        "focus": (
            "Evaluá tasas US10Y/Fed, VIX, Riesgo País argentino, brecha/canje CCL-MEP y el régimen macro actual. "
            "Determiná si el contexto macro favorece desplegar la caja ociosa ahora, mantener liquidez táctica o rotar riesgo."
        ),
    },
    {
        "key": "fundamental",
        "role": "Fundamental CEDEARs y Renta Fija",
        "focus": (
            "Evaluá calidad fundamental y valuación implícita de las posiciones CEDEARs actuales (XLK, QQQ, SPY, XLF, XLV, XLE, AAPL, JPM, LLY, V, GLD) "
            "versus carry/duration de renta fija USD (YMCHO, BALANZ_AHORRO_USD). Proponé cambios solo si el alpha esperado supera claramente los costos."
        ),
    },
    {
        "key": "riesgo",
        "role": "Riesgo, Correlación y Costos",
        "focus": (
            "Auditá estrictamente la concentración look-through (Tech efectivo, Financiero efectivo, Salud efectivo), "
            "el presupuesto de riesgo (-25% anual máximo), la discrepancia en la medición de Riesgo Argentina "
            "(YMCHO + BALANZ_AHORRO_USD vs risk_metrics vs council_log) y la eficiencia de costos/rotación "
            "(deadband >= 7%, alpha >= 2.5x costo, rotación mensual actual)."
        ),
    },
    {
        "key": "diablo",
        "role": "Abogado del Diablo (Anti-Sesgos y Pre-Mortem)",
        "focus": (
            "Tu mandato es ATACAR la tesis cómoda y evitar errores conductuales. Identificá sesgos activos "
            "(action bias/overtrading, ilusión de diversificación, anclaje a precios de compra, home bias). "
            "Además redactá un Pre-Mortem a 12 meses: 'Es diciembre 2027 y perdimos -22% en USD. ¿Qué salió mal y qué ignoramos hoy?'"
        ),
    },
]


def make_agent_prompt(m):
    return (
        f"Sos el agente **{m['role']}** en un Comité de Inversión Adversarial para una cartera personal en USD regulada en Argentina.\n"
        f"Respondé exclusivamente en español, con rigor cuantitativo y citando cifras exactas del dossier.\n"
        f"No inventes precios ni datos fuera del dossier. No menciones ninguna aseguradora ni marca corporativa.\n\n"
        f"MANDATO ESPECÍFICO:\n{m['focus']}\n\n"
        f"PROPUESTA BAJO EVALUACIÓN:\n{proposal}\n\n"
        f"DOSSIER CUANTITATIVO REAL:\n```json\n{dossier_json_str}\n```\n\n"
        f"Devolvé tu dictamen estructurado usando la herramienta finish."
    )


opinions = await parallel(
    mandates,
    lambda m: agent(
        prompt=make_agent_prompt(m),
        schema=AGENT_SCHEMA,
        role=m["role"],
        type_name="self",
        model="flash",
    ),
)

by_key = {m["key"]: op for m, op in zip(mandates, opinions)}
for m, op in zip(mandates, opinions):
    log(f"[{m['role']}] {op['postura']} (convicción {op['conviccion_1_10']}/10)")

phase("3. Síntesis del Presidente del Comité")
chair_prompt = (
    "Sos el **Presidente del Comité de Inversión Adversarial** para una cartera personal en USD.\n"
    "Recibís el dossier cuantitativo real y los 4 dictámenes independientes con mandatos opuestos.\n"
    "Tu trabajo es resolver explícitamente las tensiones, evitar el sobre-operar (churn) y emitir un veredicto claro y auditable en español.\n"
    "Regla de formato: en `memo_markdown` incluí un memorándum ejecutivo completo en Markdown limpio con:\n"
    "- Encabezado (fecha, NAV, régimen, veredicto)\n"
    "- Resumen ejecutivo y tabla de votación de los 4 agentes (Agente | Postura | Convicción | Tesis)\n"
    "- Análisis de solapamiento look-through y discrepancia de Riesgo Argentina\n"
    "- Puntos de acuerdo vs. tensiones no resueltas\n"
    "- Plan de acción concreto (qué hacer y qué NO hacer esta semana)\n"
    "- Auditoría de sesgos y Pre-Mortem a 12 meses\n"
    "- Triggers de invalidación y criterios de revisión a 30 y 90 días.\n"
    "No inventes datos fuera del dossier y no menciones ninguna aseguradora.\n\n"
    f"PROPUESTA:\n{proposal}\n\n"
    f"DOSSIER:\n```json\n{dossier_json_str}\n```\n\n"
    f"DICTÁMENES DE LOS 4 AGENTES:\n```json\n{json.dumps(by_key, ensure_ascii=False, indent=2)}\n```\n\n"
    "Devolvé tu síntesis final usando la herramienta finish."
)

synthesis = await agent(
    prompt=chair_prompt,
    schema=CHAIR_SCHEMA,
    role="Presidente de Comité (Síntesis)",
    type_name="self",
    model="pro",
)
log(f"Veredicto final: {synthesis['veredicto']} | Sesgo principal: {synthesis['sesgo_principal_detectado']}")

phase("4. Persistencia local del memorándum y bitácora")
MEMOS_DIR.mkdir(parents=True, exist_ok=True)
date_str = dossier["date"]
memo_md_path = MEMOS_DIR / f"{date_str}_comite.md"
memo_json_path = MEMOS_DIR / f"{date_str}_comite.json"

memo_md_path.write_text(synthesis["memo_markdown"].strip() + "\n", encoding="utf-8")

record = {
    "date": date_str,
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "proposal": proposal,
    "summary": dossier["summary"],
    "look_through_overlap": dossier["look_through_overlap"],
    "opinions": by_key,
    "synthesis": synthesis,
}
memo_json_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

row = [
    date_str,
    proposal,
    f"{dossier['summary']['nav_usd']:.2f}",
    dossier["summary"]["last_macro_regime"],
    f"{by_key['macro']['postura']} ({by_key['macro']['conviccion_1_10']}/10)",
    f"{by_key['fundamental']['postura']} ({by_key['fundamental']['conviccion_1_10']}/10)",
    f"{by_key['riesgo']['postura']} ({by_key['riesgo']['conviccion_1_10']}/10)",
    f"{by_key['diablo']['postura']} ({by_key['diablo']['conviccion_1_10']}/10)",
    synthesis["veredicto"],
    synthesis["plan_de_accion"],
    synthesis["sesgo_principal_detectado"],
    synthesis["premortem_resumen"],
    synthesis["trigger_invalidacion"],
    "PENDIENTE_URL_DOC",
    "",
    "",
]

write_header = not CSV_PATH.exists()
with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    if write_header:
        w.writerow(CSV_HEADERS)
    w.writerow(row)

result = {
    "status": "OK",
    "date": date_str,
    "memo_md_path": str(memo_md_path),
    "memo_json_path": str(memo_json_path),
    "csv_path": str(CSV_PATH),
    "veredicto": synthesis["veredicto"],
    "sesgo_principal": synthesis["sesgo_principal_detectado"],
    "votos": {k: f"{v['postura']} ({v['conviccion_1_10']}/10)" for k, v in by_key.items()},
}
print(json.dumps(result, ensure_ascii=False, indent=2))
