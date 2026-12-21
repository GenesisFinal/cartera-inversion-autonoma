# Comité de Inversión Multi-Agente Adversarial (Cartera USD)

Workflow semanal/bajo demanda que audita cualquier cambio de posición antes de ejecutarlo mediante 4 agentes con mandatos opuestos y una síntesis final del Presidente de Comité.

> **Aislamiento:** Esta carpeta (`committee/`) es independiente del pipeline existente en `src/` y `data/` — no modifica órdenes, estado ni backtests.

## Los 4 agentes en conflicto

1. **Macro Argentina y EE.UU.:** tasas US10Y/Fed, VIX, Riesgo País, brecha y canje CCL-MEP, régimen de ciclo.
2. **Fundamental CEDEARs y Renta Fija:** calidad/valuación de CEDEARs vs. carry y duration en renta fija USD (`YMCHO`, `BALANZ_AHORRO_USD`).
3. **Riesgo, Correlación y Costos:** exposición look-through real (Tech, Financiero, Salud, Argentina), presupuesto de riesgo (`-25%` límite anual) y eficiencia frente a comisiones argentinas (`deadband >= 7%`, `alpha >= 2.5x costo`).
4. **Abogado del Diablo (Anti-Sesgos y Pre-Mortem):** ataca la tesis cómoda, detecta sesgos conductuales activos y redacta un Pre-Mortem a 12 meses.

## Cómo ejecutarlo

1. Generar el dossier cuantitativo actualizado (opcionalmente pasando una propuesta concreta):
   ```bash
   python3 committee/prepare_dossier.py --proposal "Tu propuesta aquí"
   ```
2. Ejecutar en Antigravity el workflow:
   ```text
   run_workflow(ScriptPath=".../committee/run_adversarial_committee.py", Cwd=".../Cartera de Inversión")
   ```
3. Publicar el memorándum en **Google Docs** y agregar la fila al registro en **Google Sheets** usando `committee/workspace_ids.json`.

## Salidas generadas

- `committee/latest_dossier.json` y `.md`: fotografía cuantitativa real usada en el debate.
- `committee/memos/YYYY-MM-DD_comite.md` y `.json`: memorándum completo y dictámenes individuales.
- `committee/decision_log.csv`: bitácora local de respaldo.
- `committee/workspace_ids.json`: IDs y enlaces de Google Docs y Google Sheets.

## Auditoría de sesgos (30 y 90 días)

En la planilla **Cartera USD · Registro de Decisiones y Sesgos** revisá las columnas `Revision_30d` y `Sesgo_Confirmado` para medir a lo largo del año qué sesgos se repiten y cuándo el comité evitó operar de más o concentrar riesgo sin compensación.
