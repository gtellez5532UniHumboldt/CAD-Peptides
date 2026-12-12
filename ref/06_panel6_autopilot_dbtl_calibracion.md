# Informe de Referencia Técnica — Panel 6: Autopilot DBTL y Calibración Experimental por Familia

El Panel 6 automatiza el ciclo completo **Design–Build–Test–Learn (DBTL)** a partir de una única secuencia peptídica semilla mediante dos subsistemas acoplados: un **agente autónomo de diseño por ronda** (`src/autopilot/`) y un **calibrador específico de familia protegido por validación cruzada dejando uno fuera (LOOCV)** (`src/calibration/`). El subsistema resuelve la fragmentación operativa de ejecutar manualmente truncamiento, mutagénesis, predicción multifidelidad, validación 3D y selección de lotes, a la vez que evita la dilución de evidencia experimental de una familia peptídica particular dentro de la bóveda global de péptidos. Como salidas produce un paquete reproducible por ronda (`prediction_snapshot.json`/`.csv`, hoja de orden de síntesis SPPS, plantilla experimental *wet-lab*, manifiesto y reporte Markdown), un *scorecard* comparativo frente a mediciones reales con soporte de censura (`>`, `<`, `=`) y un artefacto `family_calibrator.json` versionado y verificado criptográficamente (SHA-256) para refinar predicciones en rondas sucesivas ($R_1 \to R_2 \to R_3$).

| Campo | Detalle |
| :--- | :--- |
| **Módulos / archivos fuente** | [`src/autopilot/models.py`](../src/autopilot/models.py), [`src/autopilot/stages.py`](../src/autopilot/stages.py), [`src/autopilot/runner.py`](../src/autopilot/runner.py), [`src/autopilot/campaign_io.py`](../src/autopilot/campaign_io.py), [`src/autopilot_agent.py`](../src/autopilot_agent.py), [`src/calibration/metrics.py`](../src/calibration/metrics.py), [`src/calibration/scorecard.py`](../src/calibration/scorecard.py), [`src/calibration/calibrator.py`](../src/calibration/calibrator.py), [`src/wetlab_calibration.py`](../src/wetlab_calibration.py) |
| **Interfaz UI / CLI** | UI: [`ui/pages/p6_autopilot.py`](../ui/pages/p6_autopilot.py), [`ui/sections/p6_autopilot_run.py`](../ui/sections/p6_autopilot_run.py), [`ui/sections/p6_autopilot_calibration.py`](../ui/sections/p6_autopilot_calibration.py) · CLI reproducible: [`scripts/run_campaign.py`](../scripts/run_campaign.py) (`run-round`, `ingest-wetlab`, `status`) |
| **Entradas principales** | Secuencia semilla (FASTA o anotada con modificaciones), `AutopilotConfig` (`targeting_mode`, `ChemicalSpaceOptions`, `locked_positions`, `batch_size`, `max_mutations`), `PeptideVaultDB`, modelos `ConformalPLMPredictorSuite` / `PLMEmbeddingEngine`, y archivos CSV experimentales *wet-lab* (formato largo o resumen ancho) |
| **Salidas principales** | `AutopilotRoundResult`, directorio `data/campaigns/<campaign_id>/round_<N>/` (`campaign_manifest.json`, `prediction_snapshot.json`/`.csv`, `synthesis_order_sheet.csv`, `wetlab_template_round_<N>.csv`, `round_report.md`), `FamilyValidationScorecard` (`validation_round_<N>.json`), `family_calibrator.json` + `.sha256.json` y `calibration_audit.json` |
| **Dependencias opcionales y fallback** | `pymoo` (`SMS-EMOA` / `NSGA-II` con fallback evolutivo interno), `Optuna` (sugerencia bayesiana en Motor B omitida si `vault_df < 10` o ausente), `ESMFold` local/API (fallback a hélice 3D idealizada), predictores CLI externos y suite PLM Conformal (fallback a QSAR/heurística local) |

---

## 1. Definiciones básicas

### Glosario técnico

| Término | Definición operativa en el Panel 6 |
| :--- | :--- |
| **Autopilot DBTL** | Orquestador autónomo de ronda única (`run_autopilot_round`) que ejecuta secuencialmente diagnóstico de semilla, generación adaptativa de variantes, filtrado en embudo multifidelidad, composición de lote estructurado y exportación reproducible. |
| **Cuello de botella de semilla** | Indicador normalizado en $[0, 1]$ (`0.00` óptimo, `1.00` crítico) que cuantifica nueve deficiencias biofísicas, funcionales o de desarrollabilidad de la secuencia semilla para enrutar las acciones de optimización. |
| **Casillas de espacio químico (`ChemicalSpaceOptions`)** | Conjunto de interruptores independientes que delimitan el alfabeto permitido al agente durante la mutagénesis (L-aminoácidos canónicos, amidación C-terminal `-NH2`, D-aminoácidos condicionales, acetilación N-terminal `Ac-` y aminoácidos no naturales `Orn`, `Aib`, `Dab`, `Nle`). |
| **Snapshot pre-experimental congelado** | Registro inmutable (`prediction_snapshot.json` / `.csv`) emitido antes de la síntesis química, que fija tanto las predicciones de consenso como las salidas individuales por canal (`channel_predictions`), intervalos conformales, métricas 3D y perfil paralelo ACP. |
| **Lote estructurado MaxMin** | Selección de tamaño acotado (por defecto 8 péptidos) dividida en tres roles DBTL explícitos: línea base de control (`SEED_CONTROL`), explotación de máxima deseabilidad y diversidad (`EXPLOIT_TOP`) y sondas informativas de alta incertidumbre epistémica o conformal (`EXPLORE_UNCERTAIN`). |
| **Dato experimental censurado** | Medición *wet-lab* expresada como cota de desigualdad (`>` o `<`, por ejemplo `HC50 > 128 µM` o `MIC < 2 µM`) debido a límites de solubilidad o rango de dilución seriada. |
| **Pérdida censurada (Tobit L1) en $\log_{10}(\mu\text{M})$** | Función de error absoluto y residuo firmado que asigna error nulo cuando una predicción satisface el sentido de la desigualdad censurada y penaliza linealmente en décadas logarítmicas cuando la viola. |
| **Calibrador específico de familia (`FamilyCalibrator`)** | Modelo ligero de calibración en dos niveles (combinación convexa + sesgo en $\log_{10}$ y *Delta-Ridge* sobre cambios respecto a la semilla) entrenado exclusivamente con datos acumulados de una campaña/familia y protegido por compuerta LOOCV. |
| **Compuerta LOOCV (*LOOCV Gate*)** | Regla de aceptación que activa el Nivel 1 o el Nivel 2 solo si el error absoluto medio en validación cruzada dejando uno fuera ($\text{MAE}_{\text{LOOCV}}$) mejora al menos en $0.015\ \log_{10}(\mu\text{M})$ respecto al estado previo. |
| **Cuantil conformal local ($q_{90,\text{local}}$)** | Cuantil $0.90$ de los errores absolutos calibrados de la familia en $\log_{10}(\mu\text{M})$, mezclado adaptativamente con la semiamplitud conformal global para recalibrar los intervalos de confianza de $\text{HC}_{50}$. |

### Entidades de datos clave y contratos

- **`ChemicalSpaceOptions`** (`src/autopilot/models.py`): Define `allow_canonical_l=True`, `allow_c_term_amidation=True`, `allow_conditional_d_aa=True`, `d_aa_trigger_mode="conditional_bottleneck"` (`"conditional_bottleneck"` | `"always"`), `allow_n_term_acetylation=False`, `allow_nnaas=False` y `allowed_nnaa_codes=["Orn", "Aib", "Dab", "Nle"]`. Expone `should_use_d_aa(diagnosis)` y `resolve_motor_b_alphabet_mode(diagnosis)`.
- **`AutopilotConfig`** (`src/autopilot/models.py`): Especifica la semilla (`seed_raw_sequence`, `seed_name`), identificador de campaña (`campaign_id`, autogenerado si está vacío mediante `camp_<slug>_<YYYYMMDD_HHMM>_<hex4>`), `round_num=1`, `locked_positions`, `targeting_mode="AMP_FOCUSED"`, `batch_size=8`, `include_seed_control=True`, `exploit_fraction=0.62`, `max_mutations=5`, `enable_truncation=True`, `enable_published_models=True`, `enable_3d_validation=True`, `structure_3d_backend="esmfold_local"`, `motor_b_pop_size=24`, `motor_b_generations=8`, `campaigns_root=DEFAULT_CAMPAIGNS_ROOT` (`data/campaigns`), `family_calibrator_path=None`, `random_seed=42` y `filter_cfg=None`.
- **`SeedDiagnosisReport`** (`src/autopilot/models.py`): Contiene `seed_name`, `raw_sequence`, `canonical_sequence`, `length`, `targeting_mode`, `bottlenecks` (diccionario de 9 puntajes en $[0, 1]$), `primary_bottlenecks`, `planned_actions` y `nearest_vault_hits` (top-3 vecinos en `PeptideVaultDB`).
- **`BatchMemberSpec`** (`src/autopilot/models.py`): Encapsula cada miembro del lote experimental con `role` (`"SEED_CONTROL"`, `"EXPLOIT_TOP"` o `"EXPLORE_UNCERTAIN"`), `batch_rank` (1-based), `record` (`PeptideRecord`), `mutations_from_seed`, `hamming_to_seed`, `engine_source`, `selection_rationale` y `structure_3d_summary`.
- **`AutopilotRoundResult`** (`src/autopilot/models.py`): Resultado completo de `run_autopilot_round`, incluyendo `campaign_id`, `round_num`, `config`, `diagnosis`, `seed_record`, `batch_members`, `all_funnel_candidates`, `round_dir`, `exported_files`, `calibrator_used`, `calibrator_summary`, `stage_timings_sec` y `warnings`.
- **`EndpointCalibrationState`** (`src/calibration/calibrator.py`): Estado calibrado por endpoint (`"amp_mic"`, `"acp_ic50"`, `"hc50"`), incluyendo `n_samples`, `channel_names`, `channel_weights`, `bias_log10`, `level1_active`, `level2_active`, `ridge_alpha`, `delta_scaler` (`StandardScaler`), `delta_ridge` (`Ridge`), métricas LOOCV (`base_loocv_mae_log10`, `level1_loocv_mae_log10`, `level2_loocv_mae_log10`, `final_loocv_mae_log10`), `local_conformal_q_log10` y `status_message`.
- **`FamilyCalibrator`** (`src/calibration/calibrator.py`): Orquestador de calibración específico de familia (`campaign_id`, `seed_sequence`, `seed_features`, `is_fitted`, `fitted_rounds`, `endpoint_models`, `audit_history`). Se serializa en JSON puro (`schema_version = 1`) sin `pickle`, acompañado de un manifiesto SHA-256.
- **`FamilyValidationScorecard`** (`src/calibration/scorecard.py`): Resumen de desempeño experimental frente al snapshot congelado (`n_snapshot_peptides`, `n_matched_peptides`, `amp_metrics`, `acp_metrics`, `safety_metrics`, `per_predictor_benchmark`, `matched_rows`, `warnings`).

---

## 2. Detalle metodológico

### Flujo operativo del bucle DBTL y calibración por familia

```mermaid
flowchart TD
    IN["Semilla + AutopilotConfig + ChemicalSpaceOptions"] --> S0["Etapa 0: Ingesta, enriquecimiento M1/M2 y diagnostico de 9 cuellos"]
    CAL_LOAD["FamilyCalibrator R1..RN-1 (family_calibrator.json + SHA-256)"] -.->|"Si existe y pasa verificacion"| S0
    S0 --> S1["Etapa 1: Generacion adaptativa (Truncamiento + Motor A + Motor B + Caps)"]
    S1 --> CHEM["Filtro estricto: casillas quimicas, bloqueos y <= 5 mutaciones"]
    CHEM --> S2L1["Etapa 2.1: Tamiz biofisico L1 (anti_reward_hack <= 0.48, Top-36)"]
    S2L1 --> S2L2["Etapa 2.2: PLM Conformal 90% y AD (ranking 0.65*D + 0.35*Dcons, Top-20)"]
    S2L2 --> S2L3["Etapa 2.3: Modelos publicados locales + FamilyCalibrator (Top-12)"]
    S2L3 --> S2L4["Etapa 2.4: Validacion 3D Top-12 (ESMFold local/API o idealizada)"]
    S2L4 --> S3["Etapa 3: Composicion de lote MaxMin (SEED_CONTROL + EXPLOIT_TOP + EXPLORE_UNCERTAIN)"]
    S3 --> S4["Etapa 4: Exportacion reproducible (Snapshot, Orden SPPS, Plantilla CSV, Manifiesto)"]
    S4 --> WET["Laboratorio Wet-Lab: ensayos MIC, HC50, CC50 y/o IC50_TUMOR"]
    WET --> ING["ingest_campaign_wetlab_results: parseo censurado + boveda + Scorecard"]
    ING --> FIT["FamilyCalibrator.fit: Nivel 1 (SLSQP) + Nivel 2 (Delta-Ridge) con compuerta LOOCV"]
    FIT -->|"Actualiza calibrador para Ronda N+1"| CAL_LOAD
```

### Etapa 0: Auditoría de semilla y diagnóstico de 9 cuellos de botella

Al iniciar `run_autopilot_round`, `_audit_seed_record` normaliza la secuencia semilla (`parse_modified_sequence_string`), construye el `PeptideRecord` inicial (`generation = max(0, round_num - 1)`, `origin_module="Autopilot_Seed"`), calcula descriptores M1 y desarrollabilidad (`enrich_peptide_record`), evalúa opcionalmente la suite PLM Conformal 90%, los modelos publicados locales y el `FamilyCalibrator` previo de la campaña (si existe), y consulta hasta $k=3$ vecinos más cercanos en `PeptideVaultDB`.

Posteriormente, `_compute_seed_bottlenecks` (`src/autopilot/stages.py`) cuantifica exactamente nueve cuellos de botella acotados a $[0, 1]$ mediante $\text{clip}(x, 0, 1)$:

1. **`length_mismatch`**:
   $$B_{\text{len}} = \begin{cases} \min\left(1.0,\ \dfrac{L - 23}{10.0}\right) & \text{si } L > 24 \\ \min\left(1.0,\ \dfrac{12 - L}{6.0}\right) & \text{si } L < 12 \\ 0.0 & \text{en otro caso} \end{cases}$$

2. **`hemolysis_risk`**:
   $$B_{\text{hemo}} = \text{clip}\left(\frac{\max(0, \text{HC}_{50,\min} - \widehat{\text{HC}}_{50})}{\max(40.0,\ \text{HC}_{50,\min})} + 0.25\,\frac{\max(0, S_{\text{tox+hemo}} - S_{\max})}{0.6},\ 0.0,\ 1.0\right)$$
   donde $\text{HC}_{50,\min} = \texttt{filter\_cfg.min\_hc50\_um}$ ($120.0\ \mu\text{M}$ por defecto), $S_{\text{tox+hemo}} = \texttt{tox\_hemo\_sum}$ y $S_{\max} = \texttt{filter\_cfg.max\_tox\_hemo\_sum}$ ($0.70$ por defecto).

3. **`toxicity_risk`**:
   $$B_{\text{tox}} = \text{clip}\left(\frac{p_{\text{tox}} - 0.30}{0.50},\ 0.0,\ 1.0\right)$$

4. **`low_amp_potency`**: siendo $p_{\text{AMP}} = \texttt{amp\_ensemble\_prob}$ si es $> 0$ (o $\texttt{amp\_probability}$ en caso contrario):
   $$B_{\text{AMP}} = \text{clip}\left(\frac{p_{\text{AMP},\min} - p_{\text{AMP}}}{0.45},\ 0.0,\ 1.0\right)$$

5. **`low_acp_potency`**:
   $$B_{\text{ACP}} = \text{clip}\left(\frac{\text{ACP}_{\min} - \text{ACP}_{\text{score}}}{1.4},\ 0.0,\ 1.0\right)$$

6. **`low_amphipathicity`**:
   $$B_{\mu_H} = \text{clip}\left(\frac{0.55 - \mu_H}{0.35},\ 0.0,\ 1.0\right)$$

7. **`aggregation_hotspot`**: usando el máximo en ventana AGGRESCAN de 5 residuos (`max_aggregation_window`, $a_{4v,\max}$):
   $$B_{\text{agg}} = \text{clip}\left(\frac{a_{4v,\max} - 0.70}{0.70},\ 0.0,\ 1.0\right)$$

8. **`proteolysis_vulnerability`**: combinando vida media de Cavaco ($t_{1/2}$ en min) y densidad de sitios proteolíticos no protegidos por cada 10 aa ($\rho_{\text{prot}}$) ponderada por el porcentaje de protección ($P_{\text{prot}} \in [0, 100]$):
   $$R_{t_{1/2}} = \text{clip}\left(\frac{15.0 - t_{1/2}}{15.0},\ 0.0,\ 1.0\right), \quad R_{\text{dens}} = \text{clip}\left(\frac{\rho_{\text{prot}} - 3.2}{3.5},\ 0.0,\ 1.0\right)\left(1 - \frac{P_{\text{prot}}}{100.0}\right)$$
   $$B_{\text{prot}} = \text{clip}\left(\max\left(R_{t_{1/2}},\ 0.60\,R_{t_{1/2}} + 0.40\,R_{\text{dens}}\right),\ 0.0,\ 1.0\right)$$

9. **`out_of_domain`**:
   $$B_{\text{OOD}} = \begin{cases} 1.0 & \text{si } \texttt{ad\_status} = \text{Out-of-Domain} \\ 0.4 & \text{si } \texttt{ad\_status} = \text{Borderline} \\ 0.0 & \text{en otro caso} \end{cases}$$

Para priorizar `primary_bottlenecks` (elementos con valor $\ge 0.20$), el ordenamiento descendente atenúa por un factor de $0.35$ el cuello `low_acp_potency` cuando `targeting_mode == "AMP_FOCUSED"`, y `low_amp_potency` cuando `targeting_mode == "ACP_FOCUSED"`.

### Etapa 1: Enrutamiento adaptativo y cumplimiento químico estricto

`_generate_adaptive_candidates` coordina cuatro generadores y luego aplica validación dura:

1. **Truncamiento racional (`_collect_truncation_candidates`)**: se activa únicamente si `enable_truncation=True`, `length > 24` y `locked_positions` está vacío. Ejecuta `sliding_window_truncation` en ambos modos (`"transmembrane_pore"` de 20–23 aa y `"carpet_surface"` de 12–18 aa), incorporando la mejor subsecuencia de poro transmembrana como semilla secundaria en `working_seeds`.
2. **Motor A (`_collect_motor_a_candidates`)**: ejecuta siempre `"increase_cationicity_polar"` y `"modulate_apolar_hydrophobicity"` sobre `working_seeds[:2]`, y enruta dinámicamente:
   - `"maximize_amphipathicity_muh"` si `low_amphipathicity >= 0.25`.
   - `"extend_half_life_cavaco"` si `proteolysis_vulnerability >= 0.25`.
   - `"diastereomeric_d_scan_apolar"` si `d_aa_allowed_now` es verdadero (`d_aa_trigger_mode == "always"` o `hemolysis_risk >= 0.25` o `proteolysis_vulnerability >= 0.25`).
   - `"esm2_evolutionary_guided"` si `plm_engine` está activo con backend distinto de `"AA_Composition_Fallback"`.
   Cada llamada genera hasta `max_candidates=10` respetando `max_mut` (acotado en $[1, 5]$) y `locked_positions` (aplicados sobre la semilla original).
3. **Motor B (`_collect_motor_b_candidates`)**: si `vault_df` tiene al menos 10 filas, consulta `suggest_bayesian_descriptor_targets` (Optuna, `n_trials=24`, `n_suggestions=2`) para obtener blancos `(net_charge_ph7_4, mu_h)`. Selecciona el algoritmo `"sms_emoa"` si `HAS_PYMOO` es verdadero (o `"nsga2"` de respaldo) y corre `"pareto_free_3obj"` (con referencia `(8.0, 0.75)`) más `"infill_3obj"` cuando existe blanco bayesiano. El modo de alfabeto químico (`"canonical"`, `"d_aa"` o `"d_aa_and_nnaa"`) se resuelve mediante `ChemicalSpaceOptions.resolve_motor_b_alphabet_mode(diagnosis)`, con un máximo de `min(2, max_mut)` ediciones no canónicas.
4. **Variantes terminales (`_collect_terminal_cap_candidates`)**: toma la semilla y los 5 mejores candidatos previos por `desirability_score` y genera variantes con amidación C-terminal (`-NH2`) y/o acetilación N-terminal (`Ac-`) si las casillas correspondientes están habilitadas.

Finalmente, `record_respects_chemical_space` (`src/autopilot/models.py`) y `_filter_chemical_compliant` verifican sin excepciones que: (i) ninguna posición en `locked_positions` haya sido editada (considerando tanto sustituciones canónicas como inserciones D-aa/NNAA sin doble conteo de posición), (ii) el total de posiciones editadas sea $\le \text{max\_mutations} \le 5$ cuando la longitud coincide con la semilla, (iii) las modificaciones terminales N/C estén autorizadas, y (iv) los códigos D-aa y NNAAs añadidos correspondan al permiso activo y a `allowed_nnaa_codes`. Tras filtrar, `deduplicate_records_by_chemistry` elimina duplicados respecto a la semilla.

### Etapa 2: Embudo multi-fidelidad

`_run_multifidelity_funnel` reduce progresivamente el costo computacional mediante cuatro niveles sucesivos:

1. **Tamiz biofísico L1 (Top-36)**: conserva candidatos con `anti_reward_hack_penalty <= 0.48` (o el conjunto completo si ninguno cumple), ordena por `(passes_exclusion_filters, developability_pass, desirability_score)` descendente y retiene `top_l1 = filtered_l1[:36]`.
2. **Evaluación Conformal PLM 90% + AD (Top-20)**: si `conformal_suite.is_fitted` es verdadero, ejecuta `evaluate_pool_with_plm_conformal` sobre `[seed_record] + top_l1` y selecciona los 20 mejores mediante el puntaje combinado:
   $$S_{\text{embudo}} = 0.65\,D_{\text{nom}} + 0.35\,D_{\text{cons}}$$
   donde $D_{\text{nom}} = \texttt{desirability\_score}$ y $D_{\text{cons}} = \texttt{conservative\_desirability}$ (igual a $D_{\text{nom}}$ si no hay evaluación conformal).
3. **Modelos publicados locales y calibración por familia**: si `enable_published_models=True`, ejecuta `evaluate_pool_with_external_predictors` sobre `[seed_record] + top_l2_cands` pasando `family_calibrator` (con fallback automático a PLM/QSAR si falla); si un registro aún no fue calibrado y existe un `FamilyCalibrator` ajustado, invoca `fuse_functional_predictions`.
4. **Validación estructural 3D (Top-12)**: si `enable_3d_validation=True`, selecciona los 12 mejores de `top_l2_cands` más la semilla y ejecuta `predict_structure_3d` con el backend configurado (`"esmfold_local"`, `"auto"` o `"idealized"`), recurriendo automáticamente a `"idealized"` ante cualquier excepción.

### Etapa 3 y Etapa 4: Composición del lote estructurado y exportación reproducible

`_compose_experimental_batch` deduplica por química los candidatos del embudo y asigna los cupos del lote (`eff_total = min(batch_size, len(dedup_cands) + include_seed_control)`):
- **`SEED_CONTROL`**: puesto 1 obligatorio cuando `include_seed_control=True`.
- **`EXPLOIT_TOP`**: $n_{\text{exploit}} = \min\left(n_{\text{rem}},\ \max\left(1, \text{round}(n_{\text{rem}} \cdot f_{\text{exploit}})\right)\right)$ con $f_{\text{exploit}} = 0.62$ por defecto, seleccionado mediante `rank_candidates_active_learning(..., strategy="exploitation")` (diversidad MaxMin + LCB/explotación).
- **`EXPLORE_UNCERTAIN`**: $n_{\text{explore}} = \max(0, n_{\text{rem}} - n_{\text{exploit}})$ sobre los candidatos restantes mediante `strategy="exploration"` (priorizando incertidumbre conformal, desacuerdo epistémico y cobertura fuera de muestra).

`_ensure_batch_3d_folded` garantiza que ningún miembro final del lote quede sin resumen 3D si `enable_3d_validation=True`. Luego `export_campaign_round_bundle` persiste seis archivos en `data/campaigns/<campaign_id>/round_<N>/` y `runner.py` inyecta los tiempos de ejecución por etapa (`stage_timings_sec`) en `campaign_manifest.json`.

### Calibración experimental por familia (`FamilyCalibrator`) y Scorecard

#### Homogeneización a escala $\log_{10}(\mu\text{M})$ y métricas censuradas

Los predictores heterogéneos del Módulo 2 emiten probabilidades en $[0, 1]$, puntajes ACP o concentraciones. `src/calibration/metrics.py` los mapea a $\log_{10}(\mu\text{M})$ mediante transformaciones monótonas acotadas:

$$\widehat{\text{MIC}}(\mu\text{M}) = \text{clip}\left(220.0\,\exp(-4.15\,\text{clip}(p_{\text{AMP}}, 0.01, 0.99)),\ 1.5,\ 256.0\right)$$

$$p_{\text{AMP}}(\text{MIC}) = \text{clip}\left(-\frac{\ln(\text{clip}(\text{MIC}, 1.5, 256.0) / 220.0)}{4.15},\ 0.01,\ 0.99\right)$$

$$\widehat{\text{IC}}_{50}(\mu\text{M}) = \text{clip}\left(190.0\,\exp(-3.65\,\text{clip}(p_{\text{ACP}}, 0.01, 0.99)),\ 2.0,\ 256.0\right)$$

$$S_{\text{ACP}}(\text{IC}_{50}) = \text{clip}\left(3.0 \cdot \text{clip}\left(-\frac{\ln(\text{clip}(\text{IC}_{50}, 2.0, 256.0) / 190.0)}{3.65},\ 0.05,\ 0.99\right),\ 0.15,\ 3.00\right)$$

Para cada canal `ch_key` de los tres endpoints (`amp_mic`: `macrel_amp`, `ampeppy_amp`, `pyampa_amp`, `plm_amp`, `qsar_amp`; `acp_ic50`: `mtl_acp`, `anticp2_acp`, `plm_acp`, `qsar_acp`; `hc50`: `hemopi2_hc50`, `plm_hc50`, `qsar_hc50`), `channel_value_to_log10_um` convierte las salidas directas en $\mu\text{M}$ (`hc50` en $[1.0, 1000.0]$; sufijos `_mic_um`/`_ic50_um` en $[0.5, 512.0]$) o aplica los mapeos exponenciales anteriores antes de tomar $\log_{10}$.

Dada una predicción $\hat{y}$ y una observación $y_{\text{obs}}$ con operador $\text{op} \in \{\texttt{=}, \texttt{>}, \texttt{<}\}$, sean $\hat{z} = \log_{10}\max(10^{-3}, \hat{y})$ y $z_{\text{obs}} = \log_{10}\max(10^{-3}, y_{\text{obs}})$. La pérdida absoluta censurada (`censored_log10_abs_error`) y el residuo firmado (`censored_log10_signed_residual`) se definen como:

$$L_{\text{Tobit-L1}}(\hat{z}, z_{\text{obs}}, \text{op}) = \begin{cases} \max(0,\ z_{\text{obs}} - \hat{z}) & \text{si } \text{op} = \texttt{>} \\ \max(0,\ \hat{z} - z_{\text{obs}}) & \text{si } \text{op} = \texttt{<} \\ |\hat{z} - z_{\text{obs}}| & \text{si } \text{op} = \texttt{=} \end{cases}$$

$$r(\hat{z}, z_{\text{obs}}, \text{op}) = \begin{cases} 0 & \text{si } (\text{op}=\texttt{>} \land \hat{z} \ge z_{\text{obs}}) \lor (\text{op}=\texttt{<} \land \hat{z} \le z_{\text{obs}}) \\ z_{\text{obs}} - \hat{z} & \text{en otro caso} \end{cases}$$

La correlación de rango `censored_spearman` ajusta las cotas observadas mediante un desempate monótono ($y_{\text{adj}} = 1.25\,y_{\text{obs}}$ para `>` y $0.75\,y_{\text{obs}}$ para `<`, requiriendo $n \ge 3$ y desviación estándar $> 10^{-8}$). La verificación de cobertura conformal (`check_conformal_coverage`) evalúa $\text{CI}_{\text{high}} \ge y_{\text{obs}}$ si `op == ">"`, $\text{CI}_{\text{low}} \le y_{\text{obs}}$ si `op == "<"`, y $\text{CI}_{\text{low}} \le y_{\text{obs}} \le \text{CI}_{\text{high}}$ para mediciones exactas.

#### Arquitectura en 2 niveles del `FamilyCalibrator` y compuerta LOOCV

Al ingerir resultados de una ronda (`ingest_campaign_wetlab_results`), `_consolidate_peptide_assays` agrupa ensayos por `(canonical_sequence, modification_signature)`, calcula la media geométrica con propagación de censura (`_gm_with_op`) para `MIC` e `IC50_TUMOR` y el mínimo conservador (`_min_with_op`) para `HC50` y `CC50_HEALTHY`. Luego `_collect_campaign_matched_pairs` reúne todos los pares acumulados `snapshot` $\leftrightarrow$ `wet-lab` de todas las rondas de la campaña (con pisos de seguridad $0.5\ \mu\text{M}$ para `amp_mic`/`acp_ic50` y $1.0\ \mu\text{M}$ para `hc50`).

Para cada endpoint con $n \ge 4$ muestras (si $n < 4$, conserva la predicción base y registra $q_{90}$ de los errores base), `_fit_endpoint` ejecuta secuencialmente:

1. **Nivel 1 — Combinación convexa de canales + sesgo $\log_{10}$ (`_fit_level1_params` y `_run_level1_loocv`)**:
   Selecciona los canales presentes en al menos $\max(1, \lfloor n/2 \rfloor)$ muestras y minimiza mediante `SLSQP` (`maxiter=80`) sujeto a $\sum_{j=1}^{K} w_j = 1$, $w_j \in [0, 1]$ y $b \in [-1.2, 1.2]$:
   $$\min_{\mathbf{w}, b}\ \frac{1}{n}\sum_{i=1}^{n} \left|r\left(\mathbf{x}_i^\top \mathbf{w} + b,\ z_{\text{obs}, i},\ \text{op}_i\right)\right| + 0.12\,\|\mathbf{w} - \mathbf{w}_0\|_2^2 + 0.02\,b^2, \quad w_{0,j} = \frac{1}{K}$$
   con respaldo a la mediana de residuos acotada a $[-1.0, 1.0]$ si `SLSQP` falla. Se activa únicamente si $\text{MAE}_{\text{LOOCV, N1}} < \text{MAE}_{\text{base}} - 0.015$.

2. **Nivel 2 — Aprendizaje diferencial *Delta-Ridge* (`_run_level2_loocv`)**:
   Si $n \ge 6$ y la matriz de diferencias respecto a la semilla $\Delta \mathbf{X} \in \mathbb{R}^{n \times 11}$ tiene desviación estándar $> 10^{-8}$, ajusta `StandardScaler` + `Ridge` sobre los residuos firmados del nivel previo, seleccionando por LOOCV el mejor parámetro $\alpha \in \{2.0, 10.0, 30.0, 100.0\}$ y acotando la corrección predictiva a $[-0.9, 0.9]\ \log_{10}(\mu\text{M})$. Las 11 características de `SEED_DELTA_FEATURE_NAMES` son: $\Delta Q_{7.4}$, $\Delta \mu_H$, $\Delta \text{HR}$, $\Delta \text{Boman}$, $\Delta \text{AI}$, $\Delta \%\text{Hélice}$, `is_amidated`, `is_acetylated`, `n_d_aa`, `n_nnaa` y `hamming_to_seed`. Se activa únicamente si $\text{MAE}_{\text{LOOCV, N2}} < \text{MAE}_{\text{prev}} - 0.015$.

3. **Cuantil conformal local y aplicación (`apply_to_record`)**:
   Calcula $q_{90,\text{local}} = \text{clip}(Q_{0.90}(\{|e_i|\}),\ 0.12,\ 1.20)$ sobre los errores LOOCV del modelo seleccionado. En inferencia sobre nuevos péptidos, acota las salidas calibradas (`amp_mic` en $[1.5, 256.0]\ \mu\text{M}$, `acp_ic50` en $[2.0, 256.0]\ \mu\text{M}$, `hc50` en $[5.0, 480.0]\ \mu\text{M}$), actualiza `selectivity_index` y recalibra la semiamplitud del intervalo conformal de $\text{HC}_{50}$ combinando el cuantil local familiar y el global:
   $$w_{\text{fam}} = \min\left(0.85,\ \frac{n}{n + 6.0}\right), \quad q_{\text{eff}} = w_{\text{fam}}\,q_{90,\text{local}} + (1 - w_{\text{fam}})\,q_{\text{global}}$$
   $$\text{HC}_{50,\text{low}} = \text{clip}\left(\frac{\widehat{\text{HC}}_{50}}{10^{q_{\text{eff}}}},\ 4.0,\ \widehat{\text{HC}}_{50}\right), \quad \text{HC}_{50,\text{high}} = \text{clip}\left(\widehat{\text{HC}}_{50} \cdot 10^{q_{\text{eff}}},\ \widehat{\text{HC}}_{50},\ 500.0\right)$$

---

## 3. Detalle de las características y funcionalidades

### Tabla de funcionalidades principales

| Capacidad | Implementación | Comportamiento clave |
| :--- | :--- | :--- |
| **Diagnóstico multiobjetivo de semilla** | `diagnose_seed_bottlenecks` | Cuantifica 9 cuellos de botella en $[0, 1]$, consulta top-3 en `PeptideVaultDB` y genera plan de acciones según `targeting_mode`. |
| **Enrutamiento y control químico estricto** | `_generate_adaptive_candidates`, `record_respects_chemical_space` | Combina truncamiento, Motor A, Motor B (`SMS-EMOA`/`NSGA-II`) y caps terminales garantizando $\le 5$ mutaciones y respeto estricto a `locked_positions`. |
| **Embudo multi-fidelidad** | `_run_multifidelity_funnel` | Reduce candidatos progresivamente: L1 Biofísico (Top-36) $\to$ Conformal PLM 90% (Top-20) $\to$ Modelos publicados + Calibrador (Top-12) $\to$ Validación 3D. |
| **Lote experimental estructurado** | `_compose_experimental_batch` | Garantiza `SEED_CONTROL` + partición MaxMin `EXPLOIT_TOP` / `EXPLORE_UNCERTAIN` con justificación textual por miembro. |
| **Scorecard y benchmark por predictor** | `evaluate_family_validation_scorecard` | Evalúa MAE $\log_{10}$, Spearman censurado, tasa de aciertos ($\le 16\ \mu\text{M}$ AMP, $\le 20\ \mu\text{M}$ ACP), cobertura conformal $\text{HC}_{50}$, exactitud al umbral $120\ \mu\text{M}$, SI experimental y ranking individual de predictores. |
| **Calibración familiar sin `pickle`** | `FamilyCalibrator` | Ajusta Nivel 1 + Nivel 2 protegidos por LOOCV, persiste parámetros de `StandardScaler`/`Ridge` en JSON puro (`family_calibrator.json`) con verificación SHA-256 (`.sha256.json`) y soporta lectura heredada `.joblib` verificada. |
| **Ejecución CLI reproducible** | `scripts/run_campaign.py` | Subcomandos `run-round`, `ingest-wetlab` y `status` para automatización *headless* en flujos CI o laboratorio. |

### Parámetros configurables y valores por defecto

| Parámetro | Ubicación | Valor por defecto | Rango / Opciones válidas |
| :--- | :--- | :--- | :--- |
| `targeting_mode` | `AutopilotConfig` / UI / CLI | `"AMP_FOCUSED"` | `"AMP_FOCUSED"`, `"MIXED_DUAL"`, `"ACP_FOCUSED"` |
| `batch_size` | `AutopilotConfig` / UI slider | `8` | UI: `6–10` · CLI: `1–10` |
| `exploit_fraction` | `AutopilotConfig` | `0.62` | $(0.0, 1.0]$ |
| `max_mutations` | `AutopilotConfig` | `5` | `1–5` (cota dura en `stages.py`) |
| `include_seed_control` | `AutopilotConfig` | `True` | `bool` |
| `allow_c_term_amidation` | `ChemicalSpaceOptions` | `True` | `bool` (`-NH2`) |
| `allow_conditional_d_aa` | `ChemicalSpaceOptions` | `True` | `bool` |
| `d_aa_trigger_mode` | `ChemicalSpaceOptions` | `"conditional_bottleneck"` | `"conditional_bottleneck"`, `"always"` |
| `allow_n_term_acetylation` | `ChemicalSpaceOptions` | `False` | `bool` (`Ac-`) |
| `allow_nnaas` | `ChemicalSpaceOptions` | `False` | `bool` (`Orn`, `Aib`, `Dab`, `Nle`) |
| `enable_truncation` | `AutopilotConfig` | `True` | `bool` (requiere $L > 24$ y sin bloqueos) |
| `enable_published_models` | `AutopilotConfig` | `True` | `bool` |
| `enable_3d_validation` | `AutopilotConfig` | `True` | `bool` |
| `structure_3d_backend` | `AutopilotConfig` | `"esmfold_local"` | `"esmfold_local"`, `"auto"`, `"idealized"` |
| `motor_b_pop_size` / `motor_b_generations` | `AutopilotConfig` | `24` / `8` | Enteros positivos |
| `random_seed` | `AutopilotConfig` | `42` | `int` |
| Umbral de mejora LOOCV | `calibrator.py` | `0.015` $\log_{10}(\mu\text{M})$ | Fijo en compuerta Nivel 1 y Nivel 2 |
| Grilla `ridge_alpha` (Nivel 2) | `calibrator.py` | `10.0` (selección LOOCV) | `(2.0, 10.0, 30.0, 100.0)` |

### Visualizaciones e integración DBTL

- **Pestaña 1 (`ui/sections/p6_autopilot_run.py`)**: Permite seleccionar nueva campaña o continuar $R_{N+1}$ (previsualizando el resumen del `FamilyCalibrator` activo), elegir semilla desde `peptide_pool` o entrada manual, bloquear posiciones 1-based (vacío por defecto), configurar casillas químicas y lanzar la ronda con indicador `st.status`. Presenta métricas tipo semáforo para los 9 cuellos de botella, tabla estilizada del lote seleccionado, botones de descarga directa y botón para reinyectar el lote al `peptide_pool` (`ensure_generation_active` + `invalidate_derived_caches`).
- **Pestaña 2 (`ui/sections/p6_autopilot_calibration.py`)**: Selecciona campaña y ronda, permite cargar o pegar CSV experimental, ingesta resultados hacia `PeptideVaultDB` y `wetlab_assays.duckdb` (con opción `retrain_global_suite`), renderiza tarjetas KPI de canales AMP, Seguridad y canal paralelo ACP, tablas comparativas *Snapshot vs. Wet-Lab*, benchmark por predictor, tabla de auditoría LOOCV y gráfico de barras agrupadas `Plotly` comparando $\text{MAE}_{\text{LOOCV}}$ base frente a calibrado por ronda.

### Formatos I/O de campaña en disco

Todos los artefactos se almacenan bajo `data/campaigns/<campaign_id>/`:
- `round_<N>/campaign_manifest.json`: configuración completa, diagnóstico de semilla, resumen del calibrador usado, `stage_timings_sec` y advertencias.
- `round_<N>/prediction_snapshot.json` y `.csv`: tabla congelada de los miembros del lote con 58 campos fisicoquímicos, funcionales, conformales, `channel_predictions`, `chemistry_gap_flags`, desarrollabilidad y métricas 3D.
- `round_<N>/synthesis_order_sheet.csv`: hoja depurada para síntesis SPPS (`batch_rank`, `role`, `name`, `raw_sequence`, `canonical_sequence`, `modification_signature`, `mw_da`, `pi`, `net_charge_ph7_4`, `spps_difficulty_score`, `mutations_from_seed`, predicciones de referencia y justificación).
- `round_<N>/wetlab_template_round_<N>.csv`: plantilla en formato largo con ensayos prellenados de `MIC` (`E. coli ATCC 25922`, `S. aureus ATCC 29213`, `P. aeruginosa PAO1`), `HC50` (`hRBC`), `CC50_HEALTHY` (`PBMCs`) y, cuando `targeting_mode != "AMP_FOCUSED"`, `IC50_TUMOR` (`MCF-7`, `HeLa`). Soporta valores con censura (`>128`, `<2`) y conversión automática desde `ug/mL` usando la masa molecular exacta.
- `round_<N>/round_report.md` y `round_<N>/validation_round_<N>.json`.
- A nivel de campaña: `family_calibrator.json`, `family_calibrator.json.sha256.json` y `calibration_audit.json`.

---

## 4. Fundamentos teóricos y científicos (con soportes)

El diseño en bucle cerrado del Panel 6 responde a tres principios fundamentales del descubrimiento terapéutico de péptidos asistido por aprendizaje automático y química combinatoria:

1. **Optimización de compromiso multiobjetivo en vecindarios restringidos**: Los péptidos antimicrobianos y anticancerígenos en hélice $\alpha$ exhiben un acoplamiento no lineal entre potencia lítica, hemólisis eritrocitaria y estabilidad proteolítica; elevar indiscriminadamente la hidrofobicidad mejora la inserción en membrana pero reduce la $\text{HC}_{50}$ y genera agregación [4, 5, 11]. Por ello, Autopilot acota el radio mutacional ($\le 5$ mutaciones), combina mutagénesis biofísica guiada por momento hidrofóbico [3] con algoritmos evolutivos multiobjetivo (`NSGA-II` / `SMS-EMOA` mediante `pymoo`) [7] y optimización bayesiana con `Optuna` [10], evaluando la deseabilidad compuesta mediante funciones de Derringer–Suich [6] y acoplando la predicción analítica de vida media en suero de Cavaco [8] y agregación AGGRESCAN [9].
2. **Evaluación en embudo multifidelidad y selección Active Learning MaxMin**: Dado el elevado costo computacional de los modelos de lenguaje proteico (`ESM-2`) [1], predictores externos (`AntiCP 2.0`, `ToxinPred 3.0`, `HemoPI 2.0`, `Macrel`, `PyAMPA`) [12–16] y plegamiento 3D (`ESMFold`) [1], la arquitectura filtra primero descriptores deterministas rápidos antes de invocar modelos profundos y estructura 3D únicamente sobre el Top-20 y Top-12. Posteriormente, la partición del lote en explotación y exploración utiliza intervalos conformales libres de distribución (`MAPIE` / *Split Conformal Prediction*) [2] para balancear ganancia de selectividad y reducción de incertidumbre epistémica.
3. **Calibración local por familia y tratamiento riguroso de censura experimental**: Los modelos globales entrenados sobre bases públicas (`DBAASP`, `DRAMP`, `APD3`, `CancerPPD`) presentan sesgos sistemáticos al extrapolar sobre series congéneres específicas en ensayos de laboratorio con límites de cuantificación (`>` / `<`). La transformación a escala $\log_{10}(\mu\text{M})$ junto con una función de pérdida Tobit L1 [17] permite incorporar datos censurados sin descartar péptidos no hemolíticos (`HC50 > 128 µM`). La regularización $L_2$ (*Ridge*) [18] sobre diferencias respecto a la semilla y la compuerta estricta de validación cruzada LOOCV previenen el sobreajuste en muestras pequeñas ($n = 4\text{–}24$) característico de rondas experimentales tempranas [19].

### Soportes bibliográficos

[1] Lin, Z. et al. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science*, 379(6637), 1123–1130. DOI: `10.1126/science.ade2574`.

[2] Taquet, V. et al. (2022). MAPIE: an open-source library for distribution-free uncertainty quantification. *arXiv:2207.12274*; Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer; Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized Quantile Regression. *NeurIPS*.

[3] Eisenberg, D., Weiss, R. M., & Terwilliger, T. C. (1982). The helical hydrophobic moment: a measure of the amphiphilicity of a helix. *Nature*, 299, 371–374.

[4] Eisenberg, D. et al. (1984). Analysis of membrane and surface protein sequences with the hydrophobic moment plot. *J. Mol. Biol.*, 179(1), 125–142.

[5] Reißer, S., Strandberg, E., Steinbrecher, T., & Ulrich, A. S. (2014). 3D Hydrophobic Moment Vectors as a Tool to Characterize the Surface Polarity of Amphiphilic Peptides. *Biophysical Journal*, 106(11), 2385–2394. DOI: `10.1016/j.bpj.2014.04.020`.

[6] Derringer, G., & Suich, R. (1980). Simultaneous Optimization of Several Response Variables. *Journal of Quality Technology*, 12(4), 214–219.

[7] Deb, K. et al. (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II. *IEEE Trans. Evol. Comput.*, 6(2), 182–197; Blank, J., & Deb, K. (2020). pymoo: Multi-Objective Optimization in Python. *IEEE Access*, 8, 89497–89509.

[8] Cavaco, M. et al. (2021). Estimating Peptide Half-Life in Serum from Tunable, Sequence-Related Physicochemical Properties. *ChemMedChem*, 16(18), 2825–2832. DOI: `10.1002/cmdc.202100237`.

[9] Conchillo-Solé, O. et al. (2007). AGGRESCAN: a server for the prediction and evaluation of "hot spots" of aggregation in polypeptides. *BMC Bioinformatics*, 8, 65. DOI: `10.1186/1471-2105-8-65`.

[10] Akiba, T. et al. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. *KDD '19*, 2623–2631. DOI: `10.1145/3292500.3330701`.

[11] Pirtskhalava, M. et al. (2021). DBAASP v3: database of antimicrobial/cytotoxic activity and structure of peptides as a resource for development of new therapeutics. *Nucleic Acids Research*, 49(D1), D288–D297.

[12] Agrawal, P. et al. (2021). AntiCP 2.0: an updated model for predicting anticancer peptides. *Briefings in Bioinformatics*, 22(3), bbaa153.

[13] Rathore, A. S. et al. (2024). ToxinPred 3.0: An improved method for predicting the toxicity of peptides. *Computers in Biology and Medicine*, 179, 108926.

[14] Chaudhary, K. et al. (2016). A Web Server and Mobile App for Computing Hemolytic Potency of Peptides. *Scientific Reports*, 6, 22843. DOI: `10.1038/srep22843`.

[15] Santos-Júnior, C. D. et al. (2020). Macrel: antimicrobial peptide screening in genomes and metagenomes. *PeerJ*, 8, e10555.

[16] Ramos-Llorens, M. et al. (2024). PyAMPA: a high-throughput prediction and optimization tool for antimicrobial peptides. *mSystems*, 9(3).

[17] Tobin, J. (1958). Estimation of Relationships for Limited Dependent Variables. *Econometrica*, 26(1), 24–36.

[18] Hoerl, A. E., & Kennard, R. W. (1970). Ridge Regression: Biased Estimation for Nonorthogonal Problems. *Technometrics*, 12(1), 55–67.

[19] Stone, M. (1974). Cross-Validatory Choice and Assessment of Statistical Predictions. *Journal of the Royal Statistical Society: Series B (Methodological)*, 36(2), 111–147.

---

## 5. Qué elementos se asumen como verdades

El funcionamiento autónomo de Autopilot DBTL y la calibración iterativa de `FamilyCalibrator` descansan sobre supuestos biofísicos, estadísticos y operativos explícitos:

| Supuesto | Categoría | Impacto si se incumple | Mitigación o señal en el software |
| :--- | :--- | :--- | :--- |
| **Conformación helicoidal $\alpha$ anfipática en membrana** | Biofísica estructural | El momento hidrofóbico 2D ($\mu_H$ a $100^\circ/\text{residuo}$) y las mutaciones polares del Motor A pierden poder explicativo si el péptido adopta lámina $\beta$ o desorden intrínseco. | `Etapa 2.4` verifica contenido helicoidal 3D (`helix_content_3d_pct`) y `pLDDT` mediante `ESMFold`; `Motor A` evita introducir múltiples residuos disruptores como `P` o `G`. |
| **Coherencia de familia congénere por `campaign_id`** | Estadística / QSAR | Mezclar secuencias no homólogas bajo un mismo `campaign_id` invalida la linealidad diferencial del Nivel 2 (*Delta-Ridge*) respecto a `seed_sequence`. | La compuerta LOOCV (`_run_level1_loocv` / `_run_level2_loocv`) rechaza el ajuste si el $\text{MAE}_{\text{LOOCV}}$ no mejora al menos en $0.015\ \log_{10}(\mu\text{M})$ y registra advertencias en `calibration_audit.json`. |
| **Relación monótona entre probabilidades y $\log_{10}(\mu\text{M})$** | Calibración | Si las salidas de un predictor externo no guardan orden monótono inverso con la concentración inhibitoria real de la familia, la conversión exponencial introduce sesgo no lineal. | Nivel 1 optimiza pesos convexos entre canales disponibles y un sesgo aditivo en $\log_{10}$; `per_predictor_benchmark` reporta `spearman_rho` y `mean_bias_log10` individuales para detectar predictores desalineados. |
| **Homogeneidad de cepas, líneas celulares y unidades entre rondas** | Experimental (*wet-lab*) | Cambiar el panel de bacterias o el criterio de hemólisis entre $R_1$ y $R_2$ contamina la media geométrica consolidada y desplaza artificialmente los residuales. | `wetlab_template_round_<N>.csv` estandariza blancos (`E. coli ATCC 25922`, `S. aureus ATCC 29213`, `P. aeruginosa PAO1`, `hRBC`, `PBMCs`, `MCF-7`, `HeLa`) y `parse_wetlab_assay_csv` convierte automáticamente `ug/mL` a $\mu\text{M}$ usando `exact_mw_atomic`. |
| **Inclusión de la semilla como ancla experimental (`SEED_CONTROL`)** | Diseño experimental | Sin la semilla medida en el mismo lote, se pierde la referencia directa para `fold_improvement_vs_seed` y el vector base `seed_features` queda aproximado por el primer miembro del snapshot. | `AutopilotConfig.include_seed_control = True` por defecto inserta la semilla en el puesto 1 del lote y la prioriza al seleccionar `seed_snapshot` en `FamilyCalibrator.fit`. |
| **Diagnóstico de 9 cuellos como heurística de triaje** | Reglas de decisión | Los umbrales de `_compute_seed_bottlenecks` ($0.20$ / $0.25$) no constituyen pruebas bioquímicas causales; pueden activar mutaciones innecesarias si el predictor base subestima o sobreestima la semilla. | El lote incluye una fracción `EXPLORE_UNCERTAIN` (`1 - exploit_fraction`) y las acciones aplicadas se documentan en `campaign_manifest.json` y `round_report.md` para auditoría humana. |

En conjunto, estos supuestos garantizan que el agente actúe como un optimizador local conservador dentro de la familia peptídica seleccionada, delegando la corrección de sesgos globales de los modelos preentrenados a la evidencia experimental acumulada en la propia campaña.

---

## 6. Fronteras de uso

| Escenario o entrada | Estado | Límite técnico real en código | Comportamiento esperado o advertencia |
| :--- | :--- | :--- | :--- |
| **Semilla $\ge 5$ aa, `max_mutations` $\in [1, 5]$, `batch_size` $\in [6, 10]$** | Dentro de frontera | `max_mut = max(1, min(5, config.max_mutations))`; UI `batch_size` en `6–10`, CLI en `1–10`. | Ejecución nominal completa de Etapas 0–4 con generación de lote MaxMin y exportación reproducible. |
| **Semilla larga ($L > 24$ aa) sin bloqueos manuales** | Dentro de frontera | `enable_truncation=True`, `length > 24` y `not config.locked_positions`. | Activa `sliding_window_truncation` (`transmembrane_pore` 20–23 aa y `carpet_surface` 12–18 aa) y añade el mejor fragmento a `working_seeds`. |
| **Semilla larga ($L > 24$ aa) con `locked_positions` definidos** | Uso con cautela | `_collect_truncation_candidates` exige `not config.locked_positions`. | Omite el truncamiento automático para no vulnerar los anclajes manuales; optimiza únicamente sobre la longitud completa. |
| **Calibración con $n < 4$ pares emparejados por endpoint** | Uso con cautela | Umbral duro `if n < 4` en `FamilyCalibrator._fit_endpoint`. | No activa Nivel 1 ni Nivel 2; devuelve `status_message` `"Muestra insuficiente (n=<N> < 4); usando predicción base"` y calcula solo $q_{90}$ base. |
| **Calibración con $4 \le n < 6$ pares o varianza nula en $\Delta X$** | Uso con cautela | `_run_level2_loocv` exige `n >= 6` y `np.std(delta_X) > 1e-8`. | Puede activar Nivel 1 si $\Delta\text{MAE}_{\text{LOOCV}} > 0.015$, pero omite Nivel 2 (*Delta-Ridge*) hasta contar con al menos 6 variantes distintas. |
| **Ajuste sin mejora mínima ($\Delta\text{MAE}_{\text{LOOCV}} < 0.015$)** | Uso con cautela | Compuertas `lvl1_mae < base_mae - 0.015` y `lvl2_mae < best_prev_mae - 0.015`. | Rechaza el nivel correspondiente y mantiene el estimador previo; evita degradar la generalización en muestras pequeñas. |
| **Pérdida de conectividad o ausencia de `ESMFold` / `pymoo` / `Optuna`** | Uso con cautela | `HAS_PYMOO`, `len(vault_df) >= 10` para BO, try/except en `_fold_3d_record_with_fallback`. | Motor B conmuta a algoritmo interno, omite blancos BO si hay $< 10$ registros en bóveda y el plegamiento 3D cae a hélice idealizada marcando `structure_3d_is_fallback=True`. |
| **Semilla vacía o menor a 5 aminoácidos** | Fuera de frontera | UI exige `len(can_preview) >= 5`; `_audit_seed_record` lanza `ValueError` si `can_seq` está vacío; `parse_wetlab_assay_csv` omite filas $< 5$ aa. | Detiene el lanzamiento de la ronda o descarta las filas experimentales inválidas con advertencia explícita. |
| **Mezcla de familias no relacionadas bajo el mismo `campaign_id`** | Fuera de frontera | `FamilyCalibrator` asume un único `seed_sequence` y vector `seed_features` por campaña. | Degrada la validez física de `Delta-Ridge` y puede sesgar `channel_weights`; debe crearse un `campaign_id` independiente por familia. |
| **Alteración del archivo `family_calibrator.json` o `.joblib` respecto al `.sha256.json`** | Fuera de frontera | `verify_artifact_manifest` usa `hmac.compare_digest` y lanza `ArtifactIntegrityError`. | En `run_autopilot_round` omite el calibrador comprometido con advertencia; en `ingest_campaign_wetlab_results` aborta la operación para evitar sobrescribir con estado corrupto. |

---

## 7. Manual de usuario (lógica de negocio)

### Prerrequisitos

- Contar con la bóveda local `PeptideVaultDB` inicializada (se crea automáticamente al iniciar la aplicación o desde `scripts/run_campaign.py`) para habilitar búsqueda $k$-NN en diagnóstico y blancos bayesianos en Motor B.
- Opcionalmente, disponer del modelo preentrenado `ConformalPLMPredictorSuite` en disco (`DEFAULT_MODEL_PATH`) para habilitar intervalos conformales al $90\%$ y evaluación de Dominio de Aplicabilidad (`ad_status`).

### Flujo operativo en interfaz gráfica (`ui/pages/p6_autopilot.py`)

#### Pestaña 1: Lanzar ronda automática (Semilla $\to$ Lote Experimental)

1. **Seleccionar modalidad de campaña**: En `p6_camp_mode`, elegir **Nueva campaña (Ronda 1)** (dejando vacío `p6_new_cid` para autogenerar o especificando un identificador legible) o **Continuar campaña existente (Ronda N+1 con calibrador)**, caso en el cual el sistema previsualiza el estado del `FamilyCalibrator` activo si ya existen rondas calibradas.
2. **Definir la secuencia semilla y bloqueos manuales**: Elegir entre **Desde Peptide Pool activo** o **Ingresar FASTA / Modificada** (soporta anotaciones como `Ac-...-NH2`, `[dK]`, `[Orn]`). En `p6_locked_pos` (vacío por defecto), seleccionar las posiciones 1-based que deben permanecer inmutables en todas las variantes.
3. **Configurar direccionamiento, lote y espacio químico**:
   - Seleccionar el perfil objetivo (`AMP_FOCUSED` recomendado por defecto con canal ACP congelado en paralelo, `MIXED_DUAL` o `ACP_FOCUSED`).
   - Ajustar `Ronda Nº` (`1–20`), `Tamaño lote (síntesis)` (`6–10`, defecto `8`) y `Máx. mutaciones` (`1–5`, defecto `5`).
   - Activar o desactivar las casillas de espacio químico: amidación C-terminal (`-NH2`), D-aminoácidos puntuales (recomendado en modo `conditional_bottleneck`), acetilación N-terminal (`Ac-`) y aminoácidos no naturales (`Orn`, `Aib`, `Dab`, `Nle`).
   - Configurar los interruptores del embudo: suite Conformal PLM 90% + AD, modelos publicados locales en Top-20 y backend 3D para Top-12 (`esmfold_local`, `auto`, `idealized` o `disabled`).
4. **Ejecutar e inspeccionar resultados**: Pulsar **Ejecutar Ronda Automática DBTL**. Al finalizar el indicador de progreso por etapas, revisar:
   - Los 9 indicadores de cuello de botella (`OK` $< 0.20$, `Atención` $[0.20, 0.50)$, `Crítico` $\ge 0.50$) y las acciones planificadas.
   - La tabla del lote estructurado seleccionado y sus métricas predichas, intervalos conformales, estado AD, `pLDDT 3D` y `Brechas Químicas`.
5. **Exportar al laboratorio o reinyectar al pool**: Descargar `synthesis_order_sheet.csv` (para síntesis SPPS), `wetlab_template_round_<N>.csv` (para registro de ensayos) y `round_report.md`, o pulsar **Cargar lote al Peptide Pool activo** para inspeccionar las secuencias en los módulos 1–5.

#### Pestaña 2: Validación y calibración *wet-lab* por familia ($R_1 \to R_2 \to R_3$)

1. **Seleccionar campaña y ronda evaluada**: Escoger `p6_val_cid` y `p6_val_round`.
2. **Cargar resultados experimentales**: Subir el archivo CSV/TSV completado sobre la plantilla descargada (o pegar el texto directamente). Se aceptan valores exactos (`8.0`) y censurados (`>128`, `<2`) en `uM` o `ug/mL`.
3. **Ejecutar validación y recalibración**: Opcionalmente marcar `Recalibrar también Suite Conformal PLM global tras ingestar en Bóveda` y pulsar **Validar contra Snapshot y Calibrar Familia (LOOCV)**.
4. **Analizar el Scorecard y auditoría LOOCV**: Revisar las tarjetas de desempeño por canal (`AMP`, `Seguridad`, `ACP` paralelo), la tabla comparativa *Snapshot vs. Wet-Lab*, el ranking por predictor individual y el gráfico de barras comparando el $\text{MAE}_{\text{LOOCV}}$ base frente al calibrado.

### Flujo equivalente por línea de comandos (`scripts/run_campaign.py`)

```powershell
# Ejecutar Ronda 1 en modo reproducible
python scripts/run_campaign.py run-round --seed "GFLDIVKGVGKVALGAVSKLFGGKAAK" --name "CZS_Seed" --mode AMP_FOCUSED --batch-size 8 --max-mutations 5

# Ingestar resultados wet-lab de Ronda 1 y entrenar FamilyCalibrator
python scripts/run_campaign.py ingest-wetlab --campaign-id camp_czs_seed_... --round 1 --csv data/campaigns/camp_czs_seed_.../round_1/wetlab_template_round_1.csv

# Consultar estado de campañas y última auditoría LOOCV
python scripts/run_campaign.py status --campaign-id camp_czs_seed_...
```

### Interpretación práctica de roles, métricas y errores frecuentes

- **Roles del lote**: `SEED_CONTROL` valida la reproducibilidad del ensayo en laboratorio frente a rondas previas; `EXPLOIT_TOP` concentra candidatos de alta deseabilidad y diversidad MaxMin para obtener líderes activos seguros; `EXPLORE_UNCERTAIN` sondea regiones de alta incertidumbre conformal o desacuerdo entre modelos para maximizar el aprendizaje de `FamilyCalibrator` en $R_{N+1}$.
- **Métricas clave del Scorecard**: `fold_improvement_vs_seed` $> 1.0$ cuantifica la ganancia de potencia frente a `SEED_CONTROL`; `hc50_threshold_acc_120` mide el acierto binario en el umbral de seguridad de $120\ \mu\text{M}$; `conformal_hc50_coverage` idealmente debe aproximarse al $90\%$ nominal ($\alpha = 0.10$).

| Síntoma o advertencia frecuente | Causa probable | Acción correctiva |
| :--- | :--- | :--- |
| `"0 péptidos emparejados"` o advertencia de CSV no coincidente | Las secuencias del CSV difieren de `prediction_snapshot.json` o todas las filas carecen de valor numérico. | Utilizar directamente `wetlab_template_round_<N>.csv` generado en la ronda y verificar que la columna `value` tenga magnitudes numéricas válidas. |
| Advertencia `"Emparejamiento por secuencia canónica"` | La columna `raw_sequence` del CSV omitió modificaciones terminales o NNAAs presentes en el snapshot (ej. `-NH2`). | Conservar la notación exacta de `raw_sequence` del snapshot para evitar mezclar formas amidadas y libres en la calibración. |
| `"Compuerta LOOCV mantuvo base sin calibrar"` | Con $n < 4$ muestras o errores aleatorios sin sesgo consistente, el ajuste no reduce el $\text{MAE}_{\text{LOOCV}}$ en $> 0.015$. | Comportamiento esperado para evitar sobreajuste; completar más ensayos en la ronda o acumular datos de $R_2$ antes de activar la calibración. |
| `"Plegamiento 3D falló... usando idealizado"` | `ESMFold` local no está disponible (falta GPU/pesos) o no hay conexión en modo `auto`. | Verificar disponibilidad local de ESMFold o seleccionar `idealized` explícitamente para ejecución rápida sin conexión. |

---

## 8. Interrelación con los demás módulos

| Dirección | Módulo enlazado | Contrato / artefacto exacto | Propósito en el ciclo DBTL |
| :--- | :--- | :--- | :--- |
| Upstream | [Panel 0: Ingesta y Química](00_panel0_ingesta_quimica.md) | `parse_modified_sequence_string`, `format_modified_sequence`, `sliding_window_truncation`, `deduplicate_records_by_chemistry`, `data/monomers/` | Normaliza la semilla inicial, traduce caps/D-aa/NNAAs, ejecuta truncamiento en secuencias $> 24$ aa y deduplica variantes por firma química. |
| Upstream | [Módulo 1: Descriptores y Desarrollabilidad](01_modulo1_descriptores_desarrollabilidad.md) | `enrich_peptide_record`, `PeptideRecord.descriptors`, `helical`, `developability` | Calcula los 48 descriptores, momento hidrofóbico $\mu_H$, proteólisis, agregación AGGRESCAN y dificultad SPPS que alimentan los 9 cuellos de botella y la tabla de orden de síntesis. |
| Upstream / Downstream | [Módulo 2: Predicción Funcional Calibrada](02_modulo2_prediccion_funcional_plm_conformal.md) | `evaluate_pool_with_plm_conformal`, `evaluate_pool_with_external_predictors`, `fuse_functional_predictions`, `ConformalPLMPredictorSuite`, `FilterConfig` | Ejecuta el embudo L2–L3 sobre candidatos, congela `channel_predictions` en el snapshot y consume el `FamilyCalibrator` en $R_{N+1}$; opcionalmente recalibra la suite PLM global tras ingesta. |
| Upstream / Downstream | [Módulo 3: Bóveda, Topología y MSA](03_modulo3_boveda_topologia_msa.md) | `PeptideVaultDB`, `find_nearest_neighbors`, `data/peptide_vault.duckdb` | Provee los top-3 vecinos experimentales en `SeedDiagnosisReport`, alimenta el historial para blancos BO ($\ge 10$ entradas) y recibe resultados *wet-lab* consolidados sin diluir el calibrador familiar. |
| Upstream | [Panel 4: Mutagénesis y Vanguard MOEA](04_panel4_mutagenesis_vanguard_moea.md) | `run_physicochemical_intention_mutator`, `run_infill_mutator_nsga2`, `compute_mutations_list`, `MutantCandidate` | Provee los motores de optimización Motor A y Motor B (`SMS-EMOA` / `NSGA-II`) enrutados según los cuellos de botella de la semilla bajo la cota de $\le 5$ mutaciones y bloqueos manuales. |
| Upstream / Downstream | [Panel 5: Validación 3D y Active Learning](05_panel5_validacion_3d_active_learning.md) | `predict_structure_3d`, `rank_candidates_active_learning`, `suggest_bayesian_descriptor_targets`, `parse_wetlab_assay_csv`, `WetLabAssayLog` (`data/wetlab_assays.duckdb`) | Aporta validación 3D Top-12 (`ESMFold` / idealizada), selección de lote MaxMin (`exploitation` / `exploration`), optimización bayesiana con `Optuna` e ingesta/almacenamiento censurado *wet-lab*. |
| Transversal | [Infraestructura, Sesiones, Reportes y Storage](07_infraestructura_sesiones_reportes_storage.md) | `PeptideRecord`, `AppSessionState`, `ArtifactIntegrityError`, `verify_artifact_manifest`, `write_artifact_manifest`, `ensure_generation_active`, `invalidate_derived_caches` | Sustenta los tipos compartidos, verificación SHA-256 de `family_calibrator.json`, migraciones de `wetlab_assays.duckdb` y reinyección de lotes hacia `peptide_pool`. |

**Efectos en cascada ante cambios de configuración:**
- Modificar `targeting_mode` en `AutopilotConfig` o UI altera simultáneamente la ponderación de `primary_bottlenecks` (atenuación $\times 0.35$ en el canal secundario), las acciones de mutación activadas, la función objetivo de deseabilidad en Motor B, la estrategia de ranking de Active Learning y la inclusión automática de filas `IC50_TUMOR` en `wetlab_template_round_<N>.csv` (mientras mantiene congeladas en paralelo todas las predicciones ACP en `prediction_snapshot.json`).
- Modificar `ChemicalSpaceOptions` o `locked_positions` propaga restricciones tanto en tiempo de generación (Motor A y Motor B) como en el filtro de cumplimiento estricto `record_respects_chemical_space`; en particular, definir cualquier posición bloqueada desactiva automáticamente el escáner de truncamiento.
- Completar `ingest_campaign_wetlab_results` en una ronda actualiza `family_calibrator.json` (y su `.sha256.json`), incrementa `vault_version` en UI e invalida las predicciones previas de la campaña cuando se lanza la ronda $R_{N+1}$, recalibrando `estimated_mic_um`, `estimated_ic50_um`, `hc50_um`, `hc50_ci_low`/`high` y `selectivity_index` desde Etapa 0.

---
[← Anterior: Panel 5](05_panel5_validacion_3d_active_learning.md) | [Índice de Referencia](README.md) | [Siguiente: Infraestructura →](07_infraestructura_sesiones_reportes_storage.md)
