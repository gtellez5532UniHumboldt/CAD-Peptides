# Auditoría de Validación, Sesgos e Integridad Científica y Conceptual (`ref/`)

Este documento consolida los resultados de las **8 suites de pruebas de conformidad e integridad científica** diseñadas 1-a-1 frente a los informes técnicos [`ref/00_`–`ref/07_`](README.md). Todas las pruebas se ejecutaron de manera aislada (`tmp_path`, sin red ni descargas de pesos pesados) contra el código en `main` (`8bcf617`), sin alterar ningún archivo de producción en `src/`, `ui/` ni `data/`.

| Indicador de verificación | Resultado observado |
| :--- | :--- |
| **Suites de conformidad (`tests/test_ref_00_...` a `test_ref_07_...`)** | **`61/61` pruebas aprobadas** (`11 + 7 + 16 + 6 + 5 + 5 + 5 + 6`) |
| **Invariantes arquitectónicos (`test_architecture_invariants.py`)** | **`5/5` aprobadas** (**total conjunto: `66 passed in 73.85s`**) |
| **Análisis estático `Ruff` (`E, F, W, I, B, S, C901 <= 15`)** | **`All checks passed!`** (0 errores en `app.py`, `src`, `ui`, `scripts`, `tests`) |
| **Tipado estático `mypy`** | **`Success: no issues found in 107 source files`** |
| **Integridad del repositorio (`git status`)** | Únicamente nuevos informes en `ref/` y nuevas suites en `tests/test_ref_*.py` |

---

## 1. Matriz de validación por informe de referencia

| Informe | Suite de pruebas | Pruebas | Cobertura crítica validada | Estado |
| :--- | :--- | :---: | :--- | :---: |
| [00 — Panel 0](00_panel0_ingesta_quimica.md) | [`test_ref_00_panel0_conformance.py`](../tests/test_ref_00_panel0_conformance.py) | 11 | 5 caps, 15 monómeros, `FASTA`/`MOD_INLINE`/`BILN`/`HELM`/`SMILES`, RDKit vs. fallback aditivo, `record_chemical_key`, truncamiento y diversificación ($\le 5$ mutaciones). | Aprobado (con hallazgos) |
| [01 — Módulo 1](01_modulo1_descriptores_desarrollabilidad.md) | [`test_ref_01_modulo1_conformance.py`](../tests/test_ref_01_modulo1_conformance.py) | 7 | Carga Henderson–Hasselbalch (pH 7.4/7.0/6.4), bisectriz `pI`, momento de Eisenberg (`100°/res`), GRAVY, Ikai, Boman, Guruprasad, AGGRESCAN, proteólisis, SPPS, 3D IDW y clustering. | Aprobado (con hallazgos) |
| [02 — Módulo 2](02_modulo2_prediccion_funcional_plm_conformal.md) | [`test_ref_02_modulo2_conformance.py`](../tests/test_ref_02_modulo2_conformance.py) | 16 | Ecuación Cavaco ($t_{1/2}$), deseabilidad de Derringer–Suich ($D$ y $D_{\text{cons}}$), `TARGETING_PROFILES`, `FilterConfig`, split $\le 40\%$ sin fuga, `ECFP6` quiral, *anti-reward-hacking* y conectores. | Aprobado (con hallazgos) |
| [03 — Módulo 3](03_modulo3_boveda_topologia_msa.md) | [`test_ref_03_modulo3_conformance.py`](../tests/test_ref_03_modulo3_conformance.py) | 6 | Esquema `PeptideVaultDB` (19 descriptores), `entry_key`, `k-NN` sin fuga (`StandardScaler` DB-fit), UMAP + KDE acotado al *Convex Hull*, MSA (`BLOSUM62`/`UPGMA`/Gotoh), `PIM`, Shannon y RasMol. | Aprobado (con hallazgos) |
| [04 — Panel 4](04_panel4_mutagenesis_vanguard_moea.md) | [`test_ref_04_panel4_conformance.py`](../tests/test_ref_04_panel4_conformance.py) | 5 | Presupuesto estricto $\le 5$ mutaciones, cero bloqueos por defecto, inmutabilidad de bloqueos manuales, cara polar ($\Delta\phi \le 70^\circ$), `NSGA-II`/`SMS-EMOA`, `MAP-Elites`, *Knee Points* y linaje `Gen_N+1`. | Aprobado (con hallazgos) |
| [05 — Panel 5](05_panel5_validacion_3d_active_learning.md) | [`test_ref_05_panel5_conformance.py`](../tests/test_ref_05_panel5_conformance.py) | 5 | Geometría $\alpha$-hélice analítica vs. NumPy (`3D-HM`, $R_g$, $d_{\text{EE}}$), etiquetado epistémico de hélice idealizada, CSV *wet-lab* censurado (`<`, `>`, `<=`, `>=`), `GM-MIC`, MaxMin y Optuna BO. | Aprobado (con hallazgos) |
| [06 — Panel 6](06_panel6_autopilot_dbtl_calibracion.md) | [`test_ref_06_panel6_conformance.py`](../tests/test_ref_06_panel6_conformance.py) | 5 | 9 diagnósticos de cuello de botella, ronda offline Autopilot (`SEED_CONTROL`, $\le 5$ mutaciones, CSV/MD), `FamilyCalibrator` Tobit (`SLSQP` + `Delta-Ridge`), puerta LOOCV, JSON sin `pickle` + `.sha256.json` y CLI. | Aprobado (con hallazgos) |
| [07 — Infraestructura](07_infraestructura_sesiones_reportes_storage.md) | [`test_ref_07_infraestructura_conformance.py`](../tests/test_ref_07_infraestructura_conformance.py) | 6 | `PeptideRecord`, `FilterConfig`, jerarquía `PepDesignError`, migraciones DuckDB idempotentes, SHA-256 + anti-traversal, sesión v2.0 atómica, ZIP/PDF/HTML offline y `AppSessionState`. | Aprobado (con hallazgos) |

---

## 2. Diagnóstico de divergencias: documentación (`ref/`) vs. ejecución real del código

Los siguientes hallazgos representan discrepancias verificadas entre el comportamiento real del software, las ecuaciones o contratos esperados y lo documentado:

| Severidad | Tipo | Módulo / Archivo | Evidencia exacta | Impacto científico u operativo |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | Error químico | `data/monomers/custom_monomers.json:222` | `dA` define `"smiles": "C[C@H](N)C(=O)O"`, cuya quiralidad CIP en RDKit es **`(1S)` (L-Alanina)** y no D-Alanina, aunque `build_peptide_smiles()` (`src/ingest_panel0.py:133-143`) sí invierte correctamente el esqueleto a `(1R)` en cadenas. | Si el descriptor de monómero aislado o un futuro módulo lee `smiles` desde el JSON, `dA` se interpreta como L-Ala. |
| **P0** | Error químico | `src/ingest_panel0.py:75, 129` y `custom_monomers.json:158` | `CANONICAL_AA_RESIDUE_SMILES["I"]` (`N[C@@H]([C@H](C)CC)C(=O)`) corresponde en CIP a **`(2S, 3R)` L-*allo*-isoleucina** en lugar de L-isoleucina proteogénica `(2S, 3S)`; `Hyp` codifica **`(2S, 4S)` *cis*-4-hidroxiprolina** en lugar de `(2S, 4R)` *trans*. | Altera ligeramente las huellas quirales `ECFP6` (`includeChirality=True`) para péptidos con Ile o Hyp respecto a estructuras proteogénicas reales. |
| **P0** | Pérdida de estado | `src/session_manager.py:171-219` vs. `ref/07_:94` | `_reconstruct_peptide_record` omite los **7 campos de Fase 4** de `FunctionalPrediction` (`channel_predictions`, `estimated_mic_um`, `epistemic_disagreement`, `chemistry_gap_flags`, `calibrated_by_family_id`, `family_calibration_deltas`, `prediction_snapshot_pre_wetlab`), reiniciándolos al recargar una sesión v2.0. | Al reabrir un proyecto calibrado, el usuario pierde las predicciones por canal, las brechas químicas y los deltas de calibración de familia en el pool. |
| **P0** | Integridad de datos | `src/vault/store_duckdb.py:460-462` vs. `ref/03_:75,213` | `ON CONFLICT(entry_key) DO UPDATE` protege metadatos de `WetLab%`, pero sobrescribe `reported_mic_um`, `reported_ic50_um` y `reported_hc50_um` con `COALESCE(excluded.*, reference_peptides.*)` si un registro público posterior trae valor no nulo. | Una sincronización de DBAASP/DRAMP con `enrich_existing=True` puede sobrescribir mediciones experimentales internas del laboratorio. |
| **P0** | Contaminación cruzada | `src/calibration/calibrator.py:641-644` | `_collect_campaign_matched_pairs` usa `.str.startswith(cid)` y ejecuta `if sub_df.empty: sub_df = df_log`. | Si una campaña aún no tiene datos en `wetlab_assays`, o comparte prefijo de ID (`camp_1` vs. `camp_10`), puede absorber ensayos de otras familias/campañas. |
| **P0** | Límite físico | `src/al/bayesian_bo.py:138` vs. `ref/05_:109` | El espacio de búsqueda de `Optuna` define `(p5, max(p5 + 0.5, p95))` en unidades crudas sin acotar por dominio. | Para `hydrophobic_ratio` ($\in [0,1]$), si $p_5 > 0.5$, Optuna explora cotas físicamente imposibles ($> 1.0$). |
| **P0** | Subestimación de riesgo | `src/mutator/alphabet.py:513-518` y `infill_context.py:313` | El guard conformal exige `> 0.0` (`f.acp_ci_low > 0.0`, `f.hc50_ci_low > 0.0`, `conservative_desirability > 0.0`). | Si una cota inferior conformal legítima es `0.0` (alta incertidumbre), el optimizador revierte silenciosamente al estimador puntual optimista. |
| **P1** | Seguridad / integridad | `src/calibration/calibrator.py:611` y `runner.py:56` | `FamilyCalibrator.load(..., require_manifest=False)` permite cargar un calibrador sin verificar si alguien elimina el archivo `.sha256.json`. | El tamper se detecta solo mientras exista el manifiesto; borrar `.sha256.json` reduce el bloqueo a un `warning`. |
| **P1** | Paridad truncamiento | `src/ingest_panel0.py:627-632` vs. `ref/00_:136` | `sliding_window_truncation()` invoca `compute_helical_vector()` sin pasar `chem_info`, omitiendo las bonificaciones helicoidales `+4.5%` (`Ac-`) y `+5.5%` (`-NH2`) en ventanas terminales. | Subestima la helicidad de candidatos truncados terminales (ej. `53.9%` vs. `63.9%` al enriquecer en Módulo 1). |
| **P1** | Contrato Pareto | `src/mutator/infill_nsga.py:399-401` vs. `ref/04_:10,27` | Cuando hay `< 5` soluciones de `Rank 1`, `pareto_candidates = all_candidates[:12]` mezcla candidatos dominados (`pareto_rank > 1`) sin marca distintiva. | En UI (`p4_motor_b.py:160`) el usuario puede interpretar candidatos dominados como frente óptimo de Pareto. |
| **P1** | Invariante polar Motor A | `src/mutator/intention_engine.py:323-328` vs. `ref/04_:77` | Si `pos_substitutions` queda vacío para $\Delta\phi_{\text{polar}} \le \theta_{\text{polar}}$, amplía automáticamente a `<= 105.0°`. | Puede introducir residuos catiónicos en el borde lateral/apolar de la hélice sin notificación explícita al usuario. |
| **P1** | Pérdida de censura | `src/al/csv_ingest.py:207, 224-225` | En CSV ancho con `mic_um="8.0"` (`=`) y `hc50_um=">128"` (`>`), se guarda `is_censored=True` pero `value_operator="="` (del primer campo). | Se pierde la dirección específica de censura por endpoint al consolidar registros anchos. |
| **P1** | Asimetría D-aa Cavaco | `src/functional/connectors.py:218` vs. `fusion.py:143` | Cavaco verifica `str(mod).startswith("d")` (sensible a mayúsculas), mientras `fusion.py` usa `.lower().startswith("d")`. | Un token `"DK"` dispara alerta de brecha química pero no recibe multiplicador de estabilización proteolítica en Cavaco. |
| **P1** | Exclusión fuente MTL | `src/functional/fusion.py:481` vs. `line 466` | `pub_tox_vals` incluye `"mtl_tox"`, pero `has_pub_tox` omite `"mtl_tox"`. | Un candidato evaluado con `mtl_acp` + `amp` + `hemopi2` no asciende a `Published_Local_Models_Batch` sin correr `toxinpred3`/`pyampa`. |
| **P2** | Divergencias menores de documentación / API | Varios | (a) `ref/06:231` reporta 52 campos en `prediction_snapshot.json`, pero `_build_snapshot_row` guarda **58**; (b) `ref/00:223` atribuye `{...}` HELM a `_detect_sequence_format` en lugar de `parse_modified_sequence_string`; (c) docstrings en `functional_mod2.py:69` / `external_predictors.py:269` dicen `"12 conectores"` pero hay **13**; (d) `compute_kde_embedding_hotspots` no implementa `"tsne"` (`ref/03:130`); (e) `ui/sections/p5_active_learning.py:67-69` no pasa `ESM-2` a MaxMin (siempre usa 6 descriptores M1); (f) `plot_hierarchical_clustering()` solo bloquea `<2` péptidos pero permite `1` descriptor (`ui` sí bloquea `<2`); (g) `mu_h_window_size=0` se convierte en `11` al recargar sesión (`session_manager.py:137`). | Brechas de paridad UI/backend o de texto técnico corregibles puntualmente. |

---

## 3. Taxonomía de sesgos potenciales (evidencia en código y pruebas)

### 3.1. Sesgo químico y estereoquímico (canonización L-aa vs. modificaciones)
1. **Entrenamiento ciego a modificaciones en `ConformalPLMPredictorSuite` (`src/ml_predictors_mod2.py:388, 691-692`):** Aunque el descriptor `ECFP6` quiral distingue `[dK]` de `K` (`L2 diff = 1.377`), `_build_training_rows` y `fit_from_dataframe` solo leen `sequence` (canónica) y generan SMILES L-no modificados. Esto induce un **doble sesgo**: el modelo nunca aprende relaciones estructura-actividad de D-aa/caps/NNAAs, y simultáneamente los péptidos modificados se alejan en distancia coseno hacia `Borderline`/`Out-of-Domain`.
2. **Colapso en bóveda (`src/vault/store_duckdb.py:213-216`):** `PeptideVaultDB` deduplica por `sequence::modification_signature`, pero calcula los 19 descriptores M1 solo sobre `clean_seq`. Un análogo `Ac-...-NH2` y su péptido nativo tienen idénticas coordenadas en `k-NN`, `UMAP` y `KDE`.
3. **Clasificación errónea de péptidos todo-D que contienen Glicina (`src/developability.py:369-380`, `physics.py:199-200`):** Al exigir `len(d_positions) == len(seq)` y ser `G` aquiral, cualquier péptido todo-D con al menos una Glicina (p. ej. `[dK][dL]G[dF]...`) se trata como quimera L/D mixta, sufriendo penalización helicoidal severa en lugar de tratarse como hélice especular todo-D.
4. **Exclusión de Triptófano (`W`) de `HYDROPHOBIC_RESIDUES` (`src/models.py:122`):** Para un homopolímero extremo como `W*20`, `hydrophobic_ratio = 0.0`. Aunque el multiplicador anti-*reward-hacking* alcanza su techo (`0.60`), `HemoPI2Connector` (`src/functional/connectors.py:594-615`) interpreta esa razón nula como baja hidrofobicidad y predice `HC50 = 205.6 uM` ($> 120\,\mu\mathrm{M}$).
5. **Irreversibilidad de `[dK]` en modo canónico de Motor B (`src/mutator/infill_context.py:530-535`):** Partiendo de una semilla con `[dK]`, si el usuario ejecuta Motor B en modo `canonical`, elegir `K` en esa posición preserva silenciosamente `dK` en `nnaas`.

### 3.2. Sesgo de circularidad y *reward hacking* en optimización
1. **Acoplamiento entre canales heurísticos de respaldo (`src/functional/connectors.py:336-398, 459-495`):** Sin *sidecars* CLI instalados, múltiples canales QSAR internos de ACP y AMP comparten combinaciones lineales de $\mu_H$ y carga neta a pH 7.4. Esto genera una **ilusión de consenso** (`epistemic_disagreement` artificialmente bajo) y sesga al optimizador evolutivo hacia la misma dirección lineal.
2. **Desplazamiento de parsimonia en Motor A (`src/mutator/intention_engine.py:486-496, 671-672`):** Aunque el muestreo estratifica $k = 1\dots\text{max\_mut}$, la ordenación final por `desirability_score + 0.15 * delta_charge + 0.4 * delta_mu_h` y el corte `[:max_candidates]` provoca en la práctica que predominen mutantes de orden alto ($k = 3\text{–}4$), desplazando mutantes parsimoniosos ($k = 1\text{–}2$) más seguros para extrapolar.

### 3.3. Sesgo de bases de datos públicas, etiquetado negativo y censura experimental
1. **Asunción negativa por omisión en entrenamiento ML (`src/ml_predictors_mod2.py:417-421`):** Con `strict_vault_masking=False` (o cuando `real_hc50_count < 25`), registros de AMPs/ACPs sin anotación hemolítica o de toxicidad se imputan con `is_tox=0` y `hc50_um = 175.0 uM`. Esto introduce ruido de etiqueta (falsos negativos de hemólisis) y concentra artificialmente la regresión de HC50 alrededor de $175\,\mu\mathrm{M}$.
2. **Evaluación numérica directa de cotas censuradas (`src/al/csv_ingest.py:325-332`, `bayesian_bo.py:27-68`):** Valores como `>128 uM` se conservan marcados con `is_censored=True`, pero ingresan exactamente como `128.0 uM` en el cálculo de `GM-MIC`, `SI` y en el regresor `RandomForestRegressor` de `Optuna BO` (que además mezcla un *prior* categórico de `0.40` en modo `MIXED_DUAL` e imputa `35.0 uM` ante ausencia de `HC50` en categorías tóxicas).

### 3.4. Sesgo de muestra pequeña y calibración por familia (`Panel 6`)
1. **Desfase residual entre Nivel 1 (`SLSQP`) y Nivel 2 (`Delta-Ridge`) (`src/calibration/calibrator.py:284, 316-338`):** En validación cruzada `LOOCV` para `Delta-Ridge` ($n \ge 6$), cuando Nivel 1 está activo, los residuales de entrenamiento de cada *fold* de Ridge mezclan predicciones OOF de Nivel 1 con *fits* finales *in-sample*.
2. **Clipping asimétrico del cuantil conformal local (`calibrator.py:363, 384, 535-540`):** Para $n < 4$, `q_val` no se recorta a `[0.12, 1.20]`, mientras que para $n \ge 4$ sí; adicionalmente, si un registro no trae intervalo previo de PLM Conformal (`hc50_ci_low == 0.0`), `apply_to_record` salta el promedio ponderado global-local y asigna directamente `q_loc`.

### 3.5. Sesgo de sobreconfianza epistémica en respaldos y geometría 3D
1. **Pseudo-centroide `CB` y discontinuidad multi-Prolina (`src/structure/geometry.py:168-172, 190-198`):** En la hélice idealizada de respaldo, el átomo `CB` se ubica hasta a `3.55 Å` del `CA` (distancia no covalente representando radio de cadena lateral para aproximar `3D-HM`), y cuando existen $\ge 2$ Prolinas internas, el reinicio de `kink_origin = ca_local.copy()` introduce un salto de coordenadas en el esqueleto.
2. **Silencio visual en respaldo 3D IDW (`src/descriptors/plots.py:285-389`):** Si se invoca `plot_response_surface_3d` fuera de la UI con $< 6$ péptidos, la figura interpolada sobre 36 nodos sintéticos no incluye anotación de advertencia en el gráfico.

---

## 4. Evaluación de integridad científica y conceptual

| Dimensión | Evaluación | Sustento verificado en pruebas |
| :--- | :---: | :--- |
| **Fidelidad de ecuaciones biofísicas (1D/2D y 3D)** | **Alta** | Coincidencia numérica exacta ($< 10^{-5}$) desde primeros principios en carga Henderson–Hasselbalch (pH 7.4, 7.0, 6.4), bisectriz `pI`, vectores $\mu_H$ y ángulos $\phi_{\text{apolar}}/\phi_{\text{polar}}$, GRAVY, Ikai, Boman, Guruprasad, ecuación de Cavaco $t_{1/2}$, deseabilidad Derringer–Suich, geometría 3D ($R_g$, $d_{\text{EE}}$, `3D-HM`), MSA (`BLOSUM62`/`UPGMA`/Gotoh) y pérdida Tobit censurada. |
| **Aislamiento de evaluación ML y prevención de fugas** | **Alta** | `cluster_sequences_by_identity` ($\le 40\%$) logra fuga cero entre *train* y *calibration*; `StandardScaler` y `UMAP` en Módulo 3 se ajustan estrictamente sobre la bóveda sin contaminar con secuencias de consulta; `UnexploredHotspot` permanece dentro del *Convex Hull*. |
| **Restricciones de diseño racional y trazabilidad** | **Alta** | Presupuesto $\le 5$ mutaciones, cero bloqueos por defecto e inmutabilidad estricta de bloqueos manuales cumplidos en Panel 0, Panel 4 y Panel 6; trazabilidad intacta por `id`, `parent_id`, `generation`, `origin_module` y lotes `SEED_CONTROL` / `EXPLOIT_TOP` / `EXPLORE_UNCERTAIN`. |
| **Coherencia química y consistencia de ciclo completo** | **Media–Alta (requiere ajustes P0/P1)** | Aunque los cálculos nucleares son sólidos, persisten asimetrías estereoquímicas puntuales (`dA` SMILES aislado, `I`, `Hyp`, `G` en todo-D), pérdida de atributos Fase 4 al reabrir sesiones v2.0, canonización L-aa en entrenamiento PLM y vulnerabilidad de sobrescritura en `WetLab` / aislamiento de campañas. |
| **Honestidad epistémica frente a respaldos y faltantes** | **Media–Alta (mejorable)** | Las etiquetas de modelo externo (*web-only* vs. local) y el provenance de hélice idealizada son explícitas; sin embargo, faltan bloqueos explícitos en tokens `[XYZ]` desconocidos, en el fallback `<= 105°` de Motor A, en el relleno `Rank > 1` de `pareto_candidates` y en la cota `> 0.0` conformal. |

---

## 5. Plan de acciones concretas priorizadas

### Prioridad P0 (Integridad científica, química y de datos — **Resuelto en `fix/audit-p0-scientific-integrity`**)
1. **[Resuelto] Corregir quiralidad SMILES (`dA`, `I`, `Hyp`) y todo-D con Glicina:** Corregido `"smiles"` de `dA` en `data/monomers/custom_monomers.json` a `(1R)` (`C[C@@H](N)C(=O)O`), `I` en `src/ingest_panel0.py` a `(2S,3S)` (`N[C@@H]([C@@H](C)CC)C(=O)`), `Hyp` a `(2S,4R)` *trans*, y excluido `G` aquiral al verificar todo-D en `src/developability.py` y `src/descriptors/physics.py`.
2. **[Resuelto] Preservar los 7 campos Fase 4 en `session_manager.py` y `mu_h_window_size == 0`:** Serialización y reconstrucción completa de los 7 campos Fase 4 de `FunctionalPrediction` en `_reconstruct_peptide_record` (`src/session_manager.py`), preservando `window_size == 0` en recarga.
3. **[Resuelto] Blindar datos `WetLab` en DuckDB y aislar campañas en `FamilyCalibrator`:** Aplicado `CASE WHEN reference_peptides.source_db LIKE 'WetLab%' AND excluded.source_db NOT LIKE 'WetLab%'` sobre `reported_mic_um`, `reported_ic50_um` y `reported_hc50_um` en `src/vault/store_duckdb.py`; eliminado `if sub_df.empty: sub_df = df_log` y reemplazado `.str.startswith(cid)` por coincidencia exacta de `campaign_id` en `src/calibration/calibrator.py`.
4. **[Resuelto] Corregir límites de `Optuna BO` y guard conformal `> 0.0`:** Añadido `_compute_physical_bounds()` en `src/al/bayesian_bo.py` acotando dominios físicos (ej. `hydrophobic_ratio` en `[0, 1]`, `mu_h` en `[0, 1.6]`) y validada la predicción conformal sin exigir `> 0.0` en `src/mutator/alphabet.py` y `src/mutator/infill_context.py`.

### Prioridad P1 (Rigor algorítmico, seguridad y paridad UI — **Resuelto en `fix/audit-p0-scientific-integrity`**)
5. **[Resuelto] Propagar `modification_signature` a entrenamiento `ECFP6` y bóveda M1:** Decodificación de `modification_signature` (`parse_modification_signature`) en `ConformalPLMPredictorSuite` (`src/ml_predictors_mod2.py`) y `compute_entry_m1_descriptors` (`src/vault/store_duckdb.py`), normalización `.lower().startswith("d")` en Cavaco (`src/functional/connectors.py`) e inclusión de `"mtl_tox"` en `has_pub_tox` (`src/functional/fusion.py`).
6. **[Resuelto] Ajustar `HemoPI2Connector` con `W`, manifiesto `FamilyCalibrator` y `Motor A/B`:** Penalización de exceso de `W` en `HemoPI2Connector` (`hc50 < 120 µM` para `W*20`), carga estricta con `require_manifest=True` en campañas, preservación estratificada $k=1\dots\text{max\_mut}$ en Motor A, `pareto_candidates` estricto a `Rank 1` en Motor B, paso de `chem_info` en `sliding_window_truncation` y paso de `ESM-2` (`get_cached_plm_engine`) en MaxMin UI.
7. **[Resuelto] Corregir rotación acumulada multi-Prolina, censura por endpoint y advertencia `[XYZ]`:** Transformación rígida encadenada para múltiples Prolinas en `src/structure/geometry.py`, campo `endpoint_operators` en CSV ancho (`src/al/csv_ingest.py`) y `logger.warning` ante tokens `[XYZ]` omitidos en `Panel 0`.

### Prioridad P2 (Alineación documental y limpieza menor)
8. **Sincronizar docstrings y `ref/` menores:** Actualizar `58` campos en `ref/06:231`, `parse_modified_sequence_string` en `ref/00:223`, `("umap", "pca")` en `ref/03:130` (o implementar `"tsne"` en KDE), `"13 conectores"` en docstrings de `M2`, unificar `"Not_Evaluated"`, `random_state` en `SOM` y `len(cols) < 2` en `plot_hierarchical_clustering()`.

---
[← Índice de Referencia](README.md)
