# Informe de Auditoría UX/GUI y Lógica de Negocio — CAD-Peptides

**Veredicto ejecutivo:** CAD-Peptides posee un motor bioinformático desacoplado de alta solidez técnica en `src/` (análisis vectorial helicoidal, desarrollabilidad preclínica, ESM-2 + ECFP6 + Conformal Prediction 90%, UMAP/KDE Convex Hull, Clustal/RasMol, SMS-EMOA/NSGA-II/III con MAP-Elites, validación 3D y *Active Learning*), pero su interfaz actual en `app.py` (monolito de 3.876 líneas con `st.tabs` *eager*) **oculta la confianza real de las predicciones, rompe la continuidad del ciclo Design–Build–Test–Learn (DBTL) en puntos críticos y expone flujos destructivos sin protección**.

---

## 1. Contexto Auditado y Semáforo de Madurez

- **Alcance inspeccionado:** [`app.py`](../app.py) (3.876 líneas), los 14 módulos de [`src/`](../src/), [`docs/manual_usuario_y_calculos.md`](manual_usuario_y_calculos.md), [`tests/test_ui_session_state.py`](../tests/test_ui_session_state.py), entorno local (`Streamlit 1.67.0`, `RDKit/PyTorch/Transformers/pymoo/UMAP/Optuna/ReportLab` instalados; 0 CLIs externos instalados entre `anticp2`, `toxinpred3`, `hemopi2`, `clustalo`, `mmseqs`), almacén [`data/peptide_vault.duckdb`](../data/peptide_vault.duckdb) (74 entradas de referencia), modelo calibrado [`data/models/plm_conformal_suite.joblib`](../data/models/plm_conformal_suite.joblib) (`n_total=92`, `n_train=63`, `n_cal=29`, `n_clusters=53`) y sesiones reales de uso en [`data/sessions/Serpientes.json`](../data/sessions/Serpientes.json) y [`data/sessions/N4-2AC.json`](../data/sessions/N4-2AC.json) (71 péptidos distribuidos en `Gen_0: 1`, `Gen_1: 4`, `Gen_2: 66`).

| Dimensión Auditada | Estado | Diagnóstico Principal |
| :--- | :---: | :--- |
| **D1. Rigor Científico y Confianza Epistémica** | 🔴 Crítico | La GUI presenta heurísticas QSAR deterministas junto a nombres de modelos publicados (`AntiCP2`, `xDeep-AcPEP`, `PyAMPA`) sin barrera epistémica visual; además, cada *rerun* sobrescribe la penalización por Dominio de Aplicabilidad (`AD`) del cálculo Conformal. |
| **D2. Continuidad del Ciclo DBTL y Lógica de Negocio** | 🟠 Alto riesgo | Existen rupturas entre módulos: objetivos `Hotspot M3` y `Optuna BO P5` no actualizan inputs ya editados en `Motor B`, la ingesta *wet-lab* no refresca el pool activo, el análisis 3D no retroalimenta al pool y los perfiles `TARGETING_PROFILES` son inconsistentes en filtros y gráficos. |
| **D3. Arquitectura de Información, Visualización y Tema** | 🟠 Alto riesgo | Tablas de 49 y 34 columnas en `snake_case` técnico, barra lateral saturada, superposición de etiquetas en scatter/cuadrantes con `N=71`, ausencia de vista de linaje y conflicto visual Claro/Oscuro (sin `.streamlit/config.toml`). |
| **D4. Seguridad Operativa y Persistencia de Estado** | 🔴 Crítico | Cuatro botones destructivos (`Vaciar Pool`, `Restaurar Controles`, `Eliminar Sel.`, `Depurar Pool`) operan en un clic sin confirmación; la recarga de sesiones con NNAAs corrompe silenciosamente el vector helicoidal y descarta análisis previos (3D, Motor A/B, MSA, BO). |
| **D5. Rendimiento Reactivo y Arquitectura Streamlit** | 🟠 Alto riesgo | `st.tabs` ejecuta las 7 pestañas en cada interacción (incluyendo UMAP + KDE + SOM simultáneos y cruces $O(N_{\text{pool}} \times N_{\text{vault}})$ sin caché), llevando una prueba UI básica a 44,16 s. |
| **D6. Cobertura de Pruebas UI y Contratos** | 🟡 Insuficiente | `tests/test_ui_session_state.py` cubre 1 solo flujo básico (78 líneas); no hay cobertura de selección en Plotly, invariancia Conformal/AD, roundtrip de sesión con NNAAs, handoff `M3/P5→P4` ni Panel 5. |

### Los 5 Riesgos Más Urgentes para el Propósito del Proyecto

1. **Riesgo de selección errónea de candidatos en laboratorio (H-01 + H-02):** En cada *rerun*, las penalizaciones `Out-of-Domain` y `Borderline` sobre `conservative_desirability` se pierden, los candidatos `Out-of-Domain` permanecen etiquetados como `✅ VIABLE`, y el asesor recomienda síntesis experimental sobre secuencias evaluadas solo con heurística QSAR local (`Serpientes.json`: 100 % `QSAR_Heuristic_Local`).
2. **Corrupción silenciosa de péptidos modificados al reabrir proyectos (H-03):** Al cargar una sesión guardada con aminoácidos no naturales o bloqueos terminales, el vector helicoidal (`mu_h`, `phi_polar`, `helix_propensity_pct`) se recalcula sin `chem_info` ni `monomer_dict`.
3. **Pérdida accidental de campañas completas en un clic (H-04):** Borrar selección, vaciar o depurar un pool de decenas de variantes (`N4-2AC.json`: 71 secuencias) no solicita confirmación ni ofrece deshacer.
4. **Ruptura silenciosa del bucle de optimización dirigida (H-06 + H-07):** Fijar un `UnexploredHotspot` (Módulo 3) o una diana `Optuna BO` (Panel 5) puede dejar coordenadas obsoletas en los `st.number_input` de Panel 4; e ingestar datos experimentales *wet-lab* no actualiza las métricas de los péptidos ya presentes en el pool activo.
5. **Latencia estructural del monolito (H-05):** Cada clic re-evalúa las 7 pestañas y recalcula topologías no solicitadas, degradando la fluidez exploratoria que requiere el diseño iterativo.

---

## 2. Alineación con el Propósito Científico y Mapa del Ciclo DBTL

### Fortalezas Reales que Deben Preservarse

- **Desacoplamiento limpio en `src/`:** La lógica matemática, biofísica, de base de datos y evolutiva reside fuera de `app.py`, facilitando la migración futura a FastAPI o a una arquitectura multipágina en Streamlit.
- **Trazabilidad de linaje en el modelo de datos:** `PeptideRecord` (`id`, `parent_id`, `generation`, `origin_module`) y las reglas de Panel 4 (`max_mutations <= 5`, `locked_positions = []` por defecto) están fielmente implementadas en los motores evolutivos.
- **Soporte químico real para peptidomiméticos:** La integración de `Ac-`/`-NH2`, `[Orn]`, `[dK]`, RDKit Morgan/Crippen, protección proteolítica real en `developability.py` y desfase angular $\Delta\phi_{\text{polar}}$ responde directamente al dominio de péptidos catiónicos anfipáticos en hélice $\alpha$.
- **Calidad estadística en `src/ml_predictors_mod2.py`:** El particionado por clústeres $\le 40\%$ de identidad, Split Conformal Prediction y detección de Dominio de Aplicabilidad están correctamente diseñados en el backend (aunque su presentación y preservación en GUI fallen hoy).

### Mapa de Fricciones y Rupturas en el Ciclo DBTL Actual

```mermaid
flowchart LR
    P0["Panel 0: Ingesta / Truncamiento / Semilla"]
    M1["Módulo 1: 71 Descriptores / Rueda α / 3D"]
    M2["Módulo 2: QSAR vs ESM-2 Conformal 90%"]
    M3["Módulo 3: Vault 74 seqs / k-NN / UMAP-KDE"]
    P4["Panel 4: Motor A / Motor B NSGA-II-SMS"]
    P5["Panel 5: 3D Top-K / Active Learning / Wet-Lab"]

    P0 -- "seed=42 duplica; archivo eclipsa texto [H-14]" --> M1
    M1 -- "49 cols; 71 etiquetas superpuestas; 3D N pequeño [H-12, H-13, H-15]" --> M2
    M2 -- "Rerun borra AD/OOD; QSAR parece ML real [H-01, H-02, H-09]" --> M3
    M3 -- "UMAP+KDE+SOM eager 44s; DRAMP off; offset=0 [H-05, H-11]" --> P4
    P4 -- "Reinyección sin salto a M1; dedup por raw_sequence [H-14, H-15]" --> M1
    P4 --> P5
    P5 -- "Wet-Lab no refresca pool; 3D-HM aislado [H-07, H-08]" --> M2
    P5 -- "Target BO/Hotspot bloqueado por number_input [H-06]" --> P4
```

---

## 3. Catálogo Detallado de Hallazgos

### Prioridad P0 — Críticos (Integridad Científica y Seguridad de Datos)

#### H-01 — Pérdida silenciosa del guardia de Dominio de Aplicabilidad (`AD`) en cada *rerun*
- **Dimensión:** D1 / D2 | **Ubicación:** [`src/functional_mod2.py:1198-1225`](../src/functional_mod2.py#L1198-L1225), [`src/functional_mod2.py:1311-1358`](../src/functional_mod2.py#L1311-L1358), [`app.py:1886`](../app.py#L1886)
- **Evidencia observada:**
  1. Al evaluar el pool con `ESM-2 + Conformal 90%`, `apply_conformal_plm_result_to_record` multiplica `conservative_desirability` por `0.65` cuando `ad_status == "Out-of-Domain"` y por `0.88` cuando es `"Borderline"`, además de restar `ar_pen` (`anti_reward_hack_penalty`).
  2. En cualquier interacción posterior de la interfaz, `app.py:1886` invoca `apply_viability_filters_to_pool`, que recalcula `conservative_desirability` (líneas `1346-1357`) **sin** aplicar los factores `0.65`/`0.88` de `ad_status` ni `ar_pen` sobre `hemo_ucb` / `amp_ci_low`.
  3. Tanto en la línea `1210-1211` como en `1332-1334`, la advertencia `"Fuera de Dominio de Aplicabilidad"` se añade a `filter_reasons` **después** de fijar `f.passes_exclusion_filters = passes`, por lo que un péptido `Out-of-Domain` sigue apareciendo como `✅ VIABLE`.
- **Impacto en lógica de negocio:** Anula silenciosamente una de las salvaguardas científicas centrales de la Fase 2 (evitar extrapolación engañosa fuera de dominio), haciendo que un candidato con baja confiabilidad suba en el ranking de deseabilidad conservadora en cuanto el usuario cambia cualquier pestaña o widget.
- **Recomendación:** Incorporar los multiplicadores de `ad_status` y `anti_reward_hack_penalty` dentro de `apply_viability_filters_to_pool`, y añadir una regla explícita (activada por defecto, configurable en Módulo 2) que impida marcar como `✅ VIABLE` a secuencias `Out-of-Domain` (o las clasifique como `⚠️ VIABLE (OOD)` excluidas del lote Top-K por defecto).

#### H-02 — Riesgo epistémico alto: heurísticas QSAR indistinguibles de modelos ML y tamaño muestral crítico oculto
- **Dimensión:** D1 | **Ubicación:** [`src/functional_mod2.py:312, 326-329, 367, 400, 1372-1395`](../src/functional_mod2.py#L312), [`src/ml_predictors_mod2.py:257-288`](../src/ml_predictors_mod2.py#L257-L288), [`app.py:1748-2023`](../app.py#L1748-L2023), [`data/sessions/Serpientes.json`](../data/sessions/Serpientes.json)
- **Evidencia observada:**
  1. De los 12 conectores mostrados en Módulo 2 (`AntiCP2`, `MLACP2`, `xDeep-AcPEP`, `ACP-BC`, `ENNAACT`, `PyAMPA`, `Macrel`, `amPEPpy`, `CAMPr4`, `DBAASP-PGA`, `ToxinPred3`, `HemoPI2`), únicamente 2 poseen adaptador CLI externo (`_IMPLEMENTED_EXTERNAL_ADAPTERS = {"anticp2", "toxinpred3"}`) y ninguno está instalado en el entorno local. Los otros 10 y los mapas de calor de "6 tejidos tumorales" y "11 cepas patógenas" son heurísticas QSAR deterministas (desplazamientos fijos por tejido/cepa). Además, `_check_external_tool` (`326-329`) reporta `external_installed=True` si `importlib.util.find_spec` encuentra un paquete Python, aunque `run_anticp2_batch` (`367`) y `run_toxinpred3_batch` (`400`) solo ejecutan binarios vía `shutil.which(...)`.
  2. En la sesión real [`Serpientes.json`](../data/sessions/Serpientes.json), el 100 % de los péptidos quedaron en `prediction_source = "QSAR_Heuristic_Local"` y `ad_status = "Not_Evaluated"`. Pese a ello, `suggest_next_best_action` (`1395`) devuelve `"✅ Candidato óptimo: Listo para validación experimental o exportación"` sin comprobar `is_heuristic_fallback`, `ad_status` ni `developability_pass`.
  3. El modelo calibrado guardado (`data/models/plm_conformal_suite.joblib`) entrena sobre `n_total=92` (`n_train=63`, `n_cal=29`, `n_clusters=53` incluyendo 18 controles negativos sintéticos sobre 74 entradas reales de `peptide_vault.duckdb`). Debido a `n_train < 160`, el clasificador real es `LogisticRegression(C=0.6)` sobre 24 componentes PCA + 12 descriptores, con `cal_acp_auroc = 0.721` y un cuantil conformal `q_log_hc50 = 1.366` (intervalos muy amplios en `HC50`). La GUI solo muestra `n=92` y `HC50 MAE cal: 69.5 µM`, ocultando `n_train`, `cal_acp_auroc` y la amplitud real de los intervalos.
- **Impacto en lógica de negocio:** Induce falsa precisión frente a gráficos comparativos de "5 modelos ACP + 5 modelos AMP", cepas y tejidos, y puede llevar a sintetizar péptidos sin haber ejecutado siquiera la suite ML calibrada ni verificar su Dominio de Aplicabilidad.
- **Recomendación:**
  - Mostrar un **banner de nivel de evidencia** en Módulo 2 y Panel 4 (`Nivel 1: Heurística QSAR` / `Nivel 2: PLM + Conformal 90% (n_train=63, AUROC ACP=0.72)` / `Nivel 3: Wet-Lab Experimental`).
  - Etiquetar explícitamente los gráficos redundantes y heatmaps de tejidos/cepas como *"Estimación QSAR heurística (sin calibración específica por cepa/tejido)"* mientras no existan predictores reales conectados, o colapsarlos en un expander secundario.
  - Bloquear el mensaje `"Listo para validación experimental"` en `suggest_next_best_action` cuando `is_heuristic_fallback=True`, `ad_status in ("Not_Evaluated", "Out-of-Domain")` o `developability_pass=False`.

#### H-03 — Corrupción silenciosa de vectores helicoidales de péptidos modificados al recargar sesión
- **Dimensión:** D4 | **Ubicación:** [`src/session_manager.py:128-135, 259-264`](../src/session_manager.py#L128-L135), [`src/descriptors_mod1.py:594-603, 678-685`](../src/descriptors_mod1.py#L594-L603)
- **Evidencia observada:** `_compact_record_dict` elimina `wheel_points` para reducir tamaño del JSON. Al deserializar, `_reconstruct_peptide_record` llama a `compute_helical_vector(canonical_seq, locked_positions=locked_pos)` omitiendo `chem_info` y `monomer_dict`.
- **Impacto en lógica de negocio:** Al recargar un proyecto con NNAAs (`[Orn]`, `[Aib]`, `[Cha]`, `[dR]`) o modificaciones terminales (`Ac-`, `-NH2`), se pierden silenciosamente las hidrofobicidades personalizadas de Eisenberg y los ajustes de propensión helicoidal N/C-terminal, alterando `mu_h`, `phi_polar` y las mutaciones posteriores en Panel 4 sin ningún aviso.
- **Recomendación:** Reconstruir primero `chem_info` y pasar `chem_info=chem_info, monomer_dict=load_monomer_dictionary()` a `compute_helical_vector(...)` (o invocar una reconstrucción completa consistente con `enrich_peptide_record`), cubriendo el caso con una prueba unitaria de *roundtrip*.

#### H-04 — Acciones destructivas irreversibles en un clic sin confirmación ni deshacer
- **Dimensión:** D4 | **Ubicación:** [`app.py:735-743`](../app.py#L735-L743), [`app.py:828-844`](../app.py#L828-L844), [`app.py:1901-1915`](../app.py#L1901-L1915)
- **Evidencia observada:** `🗑️ Eliminar Sel.`, `🔄 Restaurar Controles`, `🗑️ Vaciar Pool` (ubicados permanentemente en la barra lateral) y `🧹 Depurar Pool` ejecutan mutaciones destructivas inmediatas sobre `st.session_state["peptide_pool"]` sin diálogo de confirmación ni historial para deshacer.
- **Impacto en lógica de negocio:** Un clic accidental en una campaña avanzada (como `N4-2AC.json` con 71 péptidos en 3 generaciones) destruye el trabajo no guardado de forma irreversible.
- **Recomendación:** Implementar modales `@st.dialog` (soportado nativamente en Streamlit 1.67) detallando cuántos péptidos y generaciones se perderán, y almacenar un snapshot previo (`_undo_pool_snapshot`) con botón rápido de *"↩️ Deshacer última acción"* vía `st.toast` o banner temporal.

---

### Prioridad P1 — Altos (Continuidad del Ciclo DBTL y Rendimiento)

#### H-05 — Latencia severa por ejecución *eager* de las 7 pestañas en un monolito de 3.876 líneas
- **Dimensión:** D5 | **Ubicación:** [`app.py:1108`](../app.py#L1108), [`app.py:1245`](../app.py#L1245), [`app.py:2244`](../app.py#L2244), [`app.py:2405-2435`](../app.py#L2405-L2435), [`app.py:2791`](../app.py#L2791)
- **Evidencia observada:** `st.tabs` en Streamlit ejecuta el código Python de todas las pestañas en cada interacción:
  - Aunque el usuario esté en Panel 0 o Módulo 1, cada *rerun* ejecuta `sliding_window_truncation`, `find_nearest_neighbors`, estilizado Pandas de 49 y 34 columnas, `build_cross_module_summary_df` (que recalcula `find_nearest_neighbors` con alineamiento por pares para cada péptido del pool, $O(N_{\text{pool}} \times N_{\text{vault}})$ sin caché en [`src/mutator_panel4.py:206-261`](../src/mutator_panel4.py#L206-L261)) y, ante cualquier cambio en el pool, recalcula **UMAP + KDE + SOM los tres a la vez** (`app.py:2407-2428`), incluso cuando SOM no está seleccionado.
  - La única prueba de UI existente (`tests/test_ui_session_state.py`) tarda **44,16 s** en ejecutarse por este costo acumulado.
- **Impacto en lógica de negocio:** Frena el flujo interactivo de selección, filtrado y análisis comparativo en pools reales medianos (`N=71` o superior).
- **Recomendación:**
  1. Migrar la navegación principal de `st.tabs` a `st.navigation` + `st.Page` (ejecución estrictamente perezosa de la página activa; ver Anexo Técnico).
  2. Encapsular subpaneles interactivos pesados (rueda helicoidal, topología M3, vista previa de motores P4) en `@st.fragment`.
  3. En Módulo 3, ejecutar `compute_som_grid_analysis` únicamente cuando `hotspot_engine_mode == "som_legacy"`, y cachear `build_cross_module_summary_df` por firma de `(pool, vault_version)`.

#### H-06 — Ruptura del *handoff* `Hotspot M3 / Optuna BO P5 → Motor B P4`
- **Dimensión:** D2 | **Ubicación:** [`app.py:2541`](../app.py#L2541), [`app.py:3150-3196`](../app.py#L3150-L3196), [`app.py:3818`](../app.py#L3818)
- **Evidencia observada:** Módulo 3 (`2541`) y Panel 5 BO (`3818`) guardan las coordenadas objetivo en `st.session_state["infill_target_point"]`. En Panel 4 Motor B (`3168-3196`), estos valores se pasan únicamente como parámetro `value=` a `st.number_input` sin `key` vinculada al target ni sincronización previa.
- **Impacto en lógica de negocio:** En Streamlit, una vez instanciado un `st.number_input` sin cambio de `key`, el valor almacenado en el estado interno del widget ignora cambios posteriores en `value=`. Si el usuario ya visitó Panel 4 o editó `X*`/`Y*`, seleccionar luego un `UnexploredHotspot` en Módulo 3 o una propuesta `Optuna BO` en Panel 5 **no actualiza las coordenadas** en Motor B. Adicionalmente, no existe salto directo hacia Panel 4 ni indicador persistente de si hay un objetivo `(X*, Y*)` fijado.
- **Recomendación:** Mantener un contador/firma `infill_target_id` en `session_state` y sincronizar las claves de `mb_target_x`, `mb_target_y`, `mb_tol_x`, `mb_tol_y` en `_apply_pending_widget_updates()`, añadiendo además un chip en el encabezado y navegación directa (`st.switch_page`) a Panel 4.

#### H-07 — Ciclo *wet-lab* incompleto: la ingesta experimental no refresca el pool activo
- **Dimensión:** D2 | **Ubicación:** [`app.py:3715-3742`](../app.py#L3715-L3742), [`src/active_learning.py:607-747`](../src/active_learning.py#L607-L747)
- **Evidencia observada:** `ingest_wetlab_results_to_vault` registra mediciones multi-blanco en `wetlab_assays.duckdb`, consolida en `PeptideVaultDB` y opcionalmente recalibra `ConformalPLMPredictorSuite`. Sin embargo, `app.py` nunca reconcilia esos resultados con los `PeptideRecord` homólogos presentes en `st.session_state["peptide_pool"]` ni dispara `evaluate_pool_with_plm_conformal` sobre el pool activo tras recalibrar.
- **Impacto en lógica de negocio:** El usuario acaba de cargar resultados experimentales reales y recalibrar el modelo, pero al volver a Módulo 1, Módulo 2 o Panel 4 sus candidatos siguen mostrando las predicciones viejas y sin etiqueta de evidencia experimental.
- **Recomendación:** Adjuntar automáticamente el resumen *wet-lab* (`experimental_reference` / nota auditable) a los registros coincidentes del pool activo y re-evaluar el pool con la suite recalibrada cuando `wl_retrain_flag` esté activo.

#### H-08 — Validación 3D en Panel 5 desconectada del pipeline y *fallbacks* opacos
- **Dimensión:** D2 / D1 | **Ubicación:** [`app.py:3519-3535`](../app.py#L3519-L3535), [`src/structure_3d.py:755-807`](../src/structure_3d.py#L755-L807)
- **Evidencia observada:**
  1. `Structure3DReport` (`hydrophobic_moment_3d`, `helix_content_3d_pct`, `radius_of_gyration_a`, `mean_plddt`) se almacena únicamente en `st.session_state["p5_structure_3d_reports"]` para visualización local y reporte PDF/ZIP; no actualiza `PeptideRecord` ni se cruza con la rueda 2D en Módulo 1 o el ranking de Panel 4/Active Learning.
  2. Cuando `backend_3d_choice == "upload_pdb"` y el usuario selecciona varios candidatos Top-K, `app.py:3521` aplica el `.pdb` subido solo al candidato `idx_r == 0` y ejecuta el resto (`idx_r > 0`) con `backend="auto"` y `allow_network=False`, cayendo silenciosamente al respaldo `Idealized_AlphaHelix_3D_Fallback`.
  3. De igual forma, cuando `backend_3d_choice == "esmfold_local"` falla en local, `allow_network=(backend_3d_choice == "auto")` resulta `False`, saltándose la API remota y cayendo directo a la hélice idealizada.
- **Impacto en lógica de negocio:** Puede hacer creer al investigador que varios candidatos obtuvieron validación 3D real cuando en realidad solo se construyó una hélice idealizada geométrica (`pLDDT = N/A`).
- **Recomendación:** En modo `upload_pdb`, restringir a selección única (o habilitar carga por candidato); mostrar un badge visible por candidato diferenciando `Plegamiento Real (ESMFold/PDB)` de `Respaldo Idealizado`, y almacenar los atributos clave (`3D-HM`, `helix_3d_pct`, `pLDDT`) en `PeptideRecord` para compararlos contra el `mu_h` 2D.

#### H-09 — Inconsistencias de los perfiles terapéuticos (`TARGETING_PROFILES`) en Módulo 2
- **Dimensión:** D2 | **Ubicación:** [`app.py:1833-1868`](../app.py#L1833-L1868), [`src/functional_mod2.py:863-897, 966-969, 1372-1517`](../src/functional_mod2.py#L863-L897)
- **Evidencia observada:**
  1. `evaluate_viability_rules` ignora `min_acp_score` en modo `AMP_FOCUSED` y `min_amp_prob` en modo `ACP_FOCUSED`, pero la GUI mantiene ambos sliders habilitados y activos sin indicar que no afectan la viabilidad.
  2. `plot_viability_quadrants` (`1398-1517`) siempre grafica `x=acp_score` con la línea de corte y el recuadro verde en `cfg.min_acp_score` (incluso en `AMP_FOCUSED`) y fija `xaxis range=[1.2, x_max]` (`1511`), dejando fuera de pantalla a péptidos con `acp_score < 1.2` (incluidos registros SMILES o controles negativos).
  3. `suggest_next_best_action` (`1388, 1392`) hardcodea los textos `"HC50 > 120 µM"` y `"Score ACP > 2.5"` aunque el usuario ajuste los sliders, y consulta `f.amp_ensemble_prob` sin respaldo a `f.amp_probability` (a diferencia de la línea `1323`).
  4. Aunque se calcula `cpp_probability` y se muestra en tabla, no existe perfil de direccionamiento `CPP`.
- **Recomendación:** Deshabilitar o etiquetar claramente el slider inactivo según el perfil elegido; adaptar el eje X de `plot_viability_quadrants` (`amp_ensemble_prob` en `AMP_FOCUSED`, `acp_score` en `ACP_FOCUSED`/`MIXED_DUAL`) con rango dinámico `[min_obs, max_obs]`; e interpolar los umbrales reales de `cfg` en `suggest_next_best_action`.

#### H-10 — Pérdida silenciosa de estado analítico al guardar y cargar sesiones
- **Dimensión:** D4 | **Ubicación:** [`src/session_manager.py:267-285`](../src/session_manager.py#L267-L285), [`app.py:1014-1044`](../app.py#L1014-L1044)
- **Evidencia observada:** El esquema JSON de sesión guarda `session_name`, `filter_config`, `active_generations`, `selected_peptide_ids`, `infill_target_point` y `peptide_pool`, pero descarta `p5_structure_3d_reports` (`clear_3d=True`), `p4_motor_a_results`, `p4_motor_b_results`, `mod3_topology_cache`, `mod3_last_knn_hits`, `mod3_msa_result`, `p5_al_candidates` y `p5_bo_result`. La interfaz no advierte qué se excluye al guardar.
- **Recomendación:** Informar en el expander de sesión qué componentes se persisten y evolucionar el esquema (`v2.1`) para conservar al menos los resúmenes 3D, última corrida de Motor A/B y alineamiento MSA.

#### H-11 — Sincronización de bases de datos engañosa en Módulo 3
- **Dimensión:** D2 | **Ubicación:** [`app.py:2099-2107`](../app.py#L2099-L2107), [`src/database_mod3.py:865, 926, 977`](../src/database_mod3.py#L865)
- **Evidencia observada:** El botón de sincronización se titula `"🔄 Sincronizar API REST DBAASP/DRAMP + data/dbs_raw/ (Async)"`, pero invoca `sync_all_blocking(max_remote_records=30)` que nunca pasa `enable_dramp=True` (por defecto `False` en `926`, no expuesto en `977`) y consulta DBAASP siempre con `offset=0` y `limit=30`, re-descargando los mismos primeros 30 registros en cada sincronización.
- **Recomendación:** Exponer checkboxes de fuentes (`DBAASP`, `DRAMP`), tamaño de lote y offset/paginación incremental en Módulo 3, reportando cuántos registros netos nuevos se añadieron a `PeptideVaultDB`.

---

### Prioridad P2 — Medios (Usabilidad, Escalabilidad Visual y Errores Silenciosos)

#### H-12 — Sobrecarga cognitiva en tablas maestras (49 y 34 columnas) y barra lateral
- **Dimensión:** D3 | **Ubicación:** [`app.py:607-1077, 1384-1446, 1932-1974`](../app.py#L607-L1077)
- **Evidencia observada:** La tabla de Módulo 1 renderiza **49 columnas** (`all_m1_table_cols`) y la de Módulo 2 **34 columnas** (`m2_cols`) con nombres internos en `snake_case` (`delta_charge_tumor_blood`, `tox_hemo_sum`, `proteolysis_protection_pct`). La barra lateral agrupa 6 bloques y 5 expanders anidados más un expander por cada generación.
- **Recomendación:** Añadir selector de vista por perfil (`st.segmented_control`: *Decisional*, *Hélice y Carga*, *Desarrollabilidad*, *Completa*), configurar `st.column_config` con etiquetas humanas, barras de progreso (`ProgressColumn`) para `desirability_score`/`proteolysis_protection_pct`, tooltips de fórmulas y columna `name` fijada (`pinned=True`). Reubicar utilidades secundarias (exportador global ZIP/PDF y gestión de sesiones) a vistas o diálogos dedicados.

#### H-13 — Degradación visual con pools reales (`N=71`) y conflicto de tema Claro/Oscuro
- **Dimensión:** D3 | **Ubicación:** [`data/sessions/N4-2AC.json`](../data/sessions/N4-2AC.json), [`src/descriptors_mod1.py:1157-1158, 1217, 1260`](../src/descriptors_mod1.py#L1157-L1158), [`src/functional_mod2.py:1467, 1513`](../src/functional_mod2.py#L1467), [`app.py:168-250, 1093`](../app.py#L168-L250)
- **Evidencia observada:**
  1. Tanto `plot_chemical_space_2d` como `plot_viability_quadrants` usan `mode="markers+text"` para todos los puntos del pool, generando superposición ilegible de 71 etiquetas en campañas reales como `N4-2AC.json`.
  2. No existe `.streamlit/config.toml`; el encabezado usa tarjeta HTML con fondo oscuro fijo (`rgba(15,23,42,0.75)`) mientras los gráficos Plotly fuerzan `#FFFFFF` / `plotly_white` y los gradientes de Pandas (`YlGnBu`, `OrRd`) pueden perder legibilidad según el tema del navegador del usuario.
- **Recomendación:** Crear `.streamlit/config.toml` con paleta fija coherente; cambiar a `mode="markers"` cuando `len(df) > 15` (dejando texto visible solo en péptidos seleccionados `⭐` y Top-K); y habilitar zoom/etiquetado inteligente bajo demanda.

#### H-14 — Trampas de ingesta, duplicación química y errores silenciosos
- **Dimensión:** D2 / D4 | **Ubicación:** [`app.py:1160-1178, 1303, 1355-1363, 3716`](../app.py#L1160-L1178), [`src/ingest_panel0.py:352, 414-437, 503-508, 655`](../src/ingest_panel0.py#L352), [`src/mutator_panel4.py:2403-2421`](../src/mutator_panel4.py#L2403-L2421)
- **Evidencia observada:**
  - En Panel 0 (`1160-1162`) y Panel 5 Wet-Lab (`3716`), si hay un archivo cargado en `st.file_uploader`, el código ignora silenciosamente cualquier texto editado en el `text_area`.
  - `generate_seed_library` usa `random_seed=42` fijo sin deduplicar al añadir al pool: pulsar dos veces duplica exactamente las mismas variantes. Lo mismo ocurre al re-ingestar o re-truncar.
  - `parse_batch_input` (`503-508`) captura `ValueError` en silencio sin reportar qué secuencias o SMILES fallaron.
  - `parse_modified_sequence_string` (`352`) genera `SMILES:{abs(hash(text)) % 10**10}` usando `hash()` con sal aleatoria por proceso Python, impidiendo deduplicar SMILES entre sesiones; y en `414-437` incrementa `pos_1` sobre tokens crudos incluso al descartar tokens desconocidos, desplazando los índices de `non_natural_positions`.
  - `reinject_mutants_into_pool` (`src/mutator_panel4.py:2403-2421`) deduplica solo por `raw_sequence`, permitiendo duplicados equivalentes entre formatos (`BILN` vs `MOD_INLINE`).
- **Recomendación:** Usar un radio explícito (`Pegar texto` vs `Cargar archivo`), devolver lista de errores/advertencias de parseo al usuario, reemplazar `hash()` por `hashlib.sha256`, corregir el conteo 1-based tras filtrar tokens válidos, exponer semilla variable en biblioteca semilla y deduplicar globalmente por `(canonical_sequence, modification_signature)`.

#### H-15 — Superficie 3D engañosa con `N` pequeño y ausencia de visualización de linaje / salto cíclico
- **Dimensión:** D3 / D2 | **Ubicación:** [`src/descriptors_mod1.py:1267-1325`](../src/descriptors_mod1.py#L1267-L1325), [`app.py:3034-3053, 3391-3410`](../app.py#L3034-L3053)
- **Evidencia observada:** Con `N = 1..5`, `plot_response_surface_3d` rellena el plano con una malla sintética IDW de `6x6` (36 puntos) y renderiza una superficie continua suave sin indicar que >85 % de los vértices son extrapolados. Además, aunque el linaje (`parent_id`, `generation`, `origin_module`) es un pilar del diseño cíclico, no existe grafo o tabla genealógica que muestre cómo evolucionó `Gen_0 → Gen_1 → Gen_2`, y tras reinyectar mutantes en Panel 4 el usuario permanece en la misma pestaña sin transición guiada al Módulo 1.
- **Recomendación:** Exigir `N >= 6` (o mostrar aviso destacado de superficie interpolada con pocos puntos) en Módulo 1, añadir un visor compacto de linaje padre-hijo, y ofrecer botón de salto inmediato al Módulo 1 tras reinyectar `Gen_N+1`.

#### H-16 — Etiquetas desactualizadas, capacidades ocultas y reporte "100% offline" con CDN
- **Dimensión:** D3 | **Ubicación:** [`app.py:1569`](../app.py#L1569), [`src/report_exporter.py:1112-1116, 1236`](../src/report_exporter.py#L1112-L1116), [`src/ingest_panel0.py:53-59, 532-646`](../src/ingest_panel0.py#L53)
- **Evidencia observada:**
  - `app.py:1569` anuncia `"Menú Ampliado de 48 Variables"`, mientras `PLOTTABLE_DESCRIPTOR_LABELS` (`src/descriptors_mod1.py:264-342`) ya expone **71 variables**.
  - `build_offline_panel_html_pages` (`src/report_exporter.py:1236`) promete copias HTML `"100% offline"`, pero embebe `build_3dmol_viewer_html` (`1112-1116`), que requiere `3Dmol-min.js` desde CDN externo (aunque mantiene el visor Plotly offline).
  - `sliding_window_truncation` soporta `custom_min_len`, `custom_max_len` y `anchor_motifs` sin exposición en UI; `HAS_PYPEPT` se importa en `ingest_panel0.py` y `app.py` sin uso real.
- **Recomendación:** Calcular dinámicamente el número de variables (`len(plottable_keys)`), aclarar o empaquetar localmente `3Dmol-min.js`, y exponer los parámetros avanzados de truncamiento en un expander opcional.

---

### Prioridad P3 — Bajos (Mantenibilidad, Selección y Pruebas)

#### H-17 — Fragilidad en `sync_plotly_selection`
- **Dimensión:** D3 / D5 | **Ubicación:** [`app.py:296-314`](../app.py#L296-L314), [`src/descriptors_mod1.py:1240`](../src/descriptors_mod1.py#L1240), [`src/functional_mod2.py:1490`](../src/functional_mod2.py#L1490)
- **Evidencia observada:** Aunque tanto Módulo 1 (`1240`) como Módulo 2 (`1490`) emiten una única traza e incluyen `"id"` en `customdata`, `sync_plotly_selection` mapea `pt["point_index"]` por posición en `id_list`. Cualquier ordenamiento o división de trazas por generación rompería el mapeo; además `if indices:` impide deseleccionar cuando el usuario limpia la selección en el gráfico.
- **Recomendación:** Migrar `sync_plotly_selection` para extraer `id` directamente desde `customdata` (igual que `sync_pool_plotly_customdata_selection`) y permitir limpiar la selección de forma consistente.

#### H-18 — Cobertura insuficiente de pruebas automatizadas de UI
- **Dimensión:** D6 | **Ubicación:** [`tests/test_ui_session_state.py:24-78`](../tests/test_ui_session_state.py#L24-L78)
- **Evidencia observada:** Existe un único test (`AppTest`) que valida render inicial, ingesta básica, MSA, sincronía de bloqueos, resets de sidebar y verificación C0–C4. No cubre filtros de Módulo 2, invariancia Conformal/AD en *reruns*, *roundtrip* de sesión con NNAAs, handoff `M3/P5→P4`, `Motor A/B` + reinyección, ni Panel 5.
- **Recomendación:** Incorporar una batería de regresión UI por flujo crítico aprovechando páginas desacopladas para reducir tiempos de ejecución de 44 s a pocos segundos por módulo.

---

## 4. Auditoría por Flujo de Usuario (*Journey Maps* E2E)

| Flujo Crítico | Qué intenta hacer el usuario | Fricciones / Quiebres observados | Mejora esperada |
| :--- | :--- | :--- | :--- |
| **A. Ingesta, NNAAs y Semilla (`P0 → M1`)** | Cargar secuencias o SMILES, truncar a 20–23 aa, generar biblioteca semilla y validar hélice $\alpha$. | Archivo cargado eclipsa texto; errores silenciosos; `seed=42` duplica al re-ejecutar; tabla de 49 cols; scatter ilegible con `N=71`; si guarda y recarga sesión, pierde propiedades NNAA en la rueda. | Selector explícito texto/archivo, errores visibles, deduplicación canónica, vistas de tabla por perfil y persistencia fiel de NNAAs. |
| **B. Criba Funcional y Confianza (`M1 → M2`)** | Evaluar potencia AMP/ACP y seguridad (`HC50`, `Tox+Hemo`) según objetivo terapéutico y filtrar candidatos confiables. | Sliders inactivos siguen editables; eje X fijo en `acp_score` en modo AMP; gráficos QSAR indistinguibles de ML; *rerun* borra penalización `AD/OOD` y deja `OOD` como `VIABLE`. | Semáforo epistémico claro (`QSAR` vs `Conformal 90%`), eje y sliders dinámicos por `TARGETING_PROFILES`, y preservación estricta de guardia `AD/OOD`. |
| **C. Vacíos Químicos y Evolución (`M3 → P4 → M1`)** | Detectar un `UnexploredHotspot`, fijarlo como diana `(X*, Y*)`, generar mutantes $\le 5$ mutaciones y reinyectar `Gen_N+1`. | Recálculo conjunto `UMAP+KDE+SOM` lento; `DRAMP` inactivo; coordenadas `(X*, Y*)` no sobrescriben ediciones previas en Motor B; sin salto directo a Módulo 1 ni vista de linaje. | Cálculo solo del motor activo, sincronización reactiva de `infill_target_point`, navegación directa `P4 → M1` y grafo de linaje. |
| **D. Validación 3D y Ciclo *Wet-Lab* (`P5 → Vault → M2/P4`)** | Plegar Top-K en 3D, seleccionar lote diverso, ingestar CSV experimental, recalibrar ML y lanzar nueva ronda BO. | `upload_pdb` multiselección degrada candidatos `>0` a idealizado; `3D-HM` queda aislado; ingestar *wet-lab* no actualiza el pool activo; `Optuna BO` sufre el mismo bloqueo de `number_input`. | Restricción/carga por candidato en PDB, badges de plegamiento real vs idealizado, reconciliación automática *wet-lab* → pool y handoff reactivo `BO → P4`. |

---

## 5. Matriz de Priorización y Hoja de Ruta de Remediación

| Ola | Objetivo | Hallazgos Incluidos | Impacto en Negocio | Esfuerzo Estimado |
| :--- | :--- | :--- | :---: | :---: |
| **Ola 1 — Blindaje Científico y Seguridad** | Evitar decisiones erróneas de laboratorio y pérdida accidental de datos. | **H-01**, **H-02**, **H-03**, **H-04** | Muy Alto | Bajo–Medio |
| **Ola 2 — Arquitectura Multipágina y Continuidad DBTL** | Eliminar latencia de 44 s/rerun y reparar todos los handoffs entre módulos. | **H-05**, **H-06**, **H-07**, **H-08**, **H-09**, **H-10**, **H-11** | Muy Alto | Medio–Alto |
| **Ola 3 — Claridad Visual y Ergonomía a Escala** | Hacer manejables campañas reales (`N >= 50–100`), unificar tema y pulir ingesta. | **H-12**, **H-13**, **H-14**, **H-15**, **H-16** | Alto | Medio |
| **Ola 4 — Consistencia de Selección y Pruebas E2E** | Blindar contra regresiones futuras en UI y contratos de sesión. | **H-17**, **H-18** | Medio–Alto | Bajo–Medio |

---

## 6. Checklist de Criterios de Aceptación para Futuras Remediaciones

- [ ] **Invariancia AD/Conformal:** Un péptido evaluado como `Out-of-Domain` mantiene intacta su penalización en `conservative_desirability` tras cualquier interacción/rerun en la UI y no figura como candidato óptimo listo para síntesis.
- [ ] **Transparencia epistémica:** Todo usuario distingue a primera vista si los puntajes del pool provienen de `QSAR Heurístico`, `PLM + Conformal 90%` (incluyendo `n_train` y métricas de calibración) o `Evidencia Wet-Lab`.
- [ ] **Fidelidad de sesión con NNAAs:** Guardar y cargar una sesión con `[Orn]`, `[dK]`, `Ac-` y `-NH2` produce valores idénticos (`< 1e-6`) de `mu_h`, `phi_polar` y `helix_propensity_pct`.
- [ ] **Cero borrados accidentales:** `Vaciar Pool`, `Restaurar Controles`, `Eliminar Sel.` y `Depurar Pool` requieren confirmación modal (`@st.dialog`) y permiten deshacer el último cambio.
- [ ] **Handoff reactivo `M3/P5 → P4`:** Fijar cualquier `UnexploredHotspot` o blanco `Optuna BO` actualiza inmediatamente los inputs `(X*, Y*)` de Motor B, incluso tras ediciones manuales previas.
- [ ] **Cierre *wet-lab* real:** Ingestar resultados experimentales actualiza el estado y métricas visibles de los péptidos coincidentes en el pool activo.
- [ ] **Consistencia de perfiles:** En `AMP_FOCUSED`, la UI y `plot_viability_quadrants` evalúan el eje de potencia AMP (sin ocultar péptidos con `acp_score < 1.2`).
- [ ] **Rendimiento reactivo:** Navegar entre módulos o seleccionar filas/puntos no dispara cálculos UMAP/SOM/k-NN de otros paneles.
- [ ] **Legibilidad con `N >= 70`:** Tablas por vista con `column_config` y gráficos 2D sin superposición masiva de etiquetas ni conflictos Claro/Oscuro.
- [ ] **Suite UI ampliada:** `tests/test_ui_session_state.py` valida todos los criterios anteriores en CI.

---

## 7. Anexo Técnico: Propuesta de Arquitectura Multipágina (`Streamlit 1.67`) y Wireframes de Flujo

### A. Descomposición Modular Recomendada de `app.py`

Con `Streamlit 1.67.0` ya disponible en el entorno, se recomienda transformar el archivo único [`app.py`](../app.py) (3.876 líneas) en un enrutador ligero con páginas bajo demanda (`st.navigation` + `st.Page`):

```text
pepdesign-alpha/
├── .streamlit/
│   └── config.toml                # Tema unificado (contraste consistente con Plotly/tablas)
├── app.py                         # ~120 líneas: page_config, init_session_state, barra superior de campaña, st.navigation
├── ui/
│   ├── __init__.py
│   ├── state.py                   # Gestión de session_state, snapshot undo, invalidación de cachés
│   ├── components.py              # Tablas column_config por vista, sync_plotly_selection por ID, diálogos @st.dialog
│   ├── sidebar.py                 # Plan terapéutico, toggles Gen_#, sesión rápida y controles del sistema
│   └── pages/
│       ├── p0_ingest.py           # Panel 0 (con @st.fragment para truncamiento y semilla)
│       ├── m1_descriptors.py      # Módulo 1 (vistas tabulares, rueda α, 2D/3D, clustering, linaje)
│       ├── m2_functional.py       # Módulo 2 (semáforo epistémico, Conformal+AD, filtros por perfil)
│       ├── m3_database.py         # Módulo 3 (sync DBAASP/DRAMP, k-NN, topología bajo demanda, MSA RasMol)
│       ├── p4_mutator.py          # Panel 4 (Motor A + Motor B + sincronización infill_target_point)
│       ├── p5_validation.py       # Panel 5 (3D Top-K + Active Learning + Wet-Lab + Optuna BO)
│       └── manual.py              # Manual y fórmulas LaTeX
```

### B. Wireframes Funcionales de Flujo Crítico

#### 1. Barra Superior Persistente de Contexto de Campaña (en todas las páginas)
```text
+---------------------------------------------------------------------------------------------------+
| 🧬 CAD-Peptides | Proyecto: N4-2AC | Pool visible: 71/71 | Plan: MIXED_DUAL                       |
| Evidencia: ⚠️ QSAR Local (Conformal sin ejecutar) | Diana (X*,Y*): Q=+6.51, μH=0.93 [Ir a Panel 4] |
| [↩️ Deshacer último cambio]                                                                        |
+---------------------------------------------------------------------------------------------------+
```

#### 2. Módulo 2 — Semáforo Epistémico y Controles Adaptativos por Perfil
```text
+---------------------------------------------------------------------------------------------------+
| Nivel de Evidencia Activo:                                                                        |
| [⚠️ QSAR Heurístico: 71]  [🧠 Conformal 90% In-Domain: 0]  [🚫 OOD: 0]  [🧪 Wet-Lab: 0]           |
| Nota: Suite Conformal calibrada sobre n_train=63 / n_cal=29 (AUROC ACP=0.72).                     |
| [🧠 Evaluar Pool con ESM-2 + Conformal 90%]   [x] Excluir Out-of-Domain de Viables                |
+---------------------------------------------------------------------------------------------------+
| Filtros Activos (Plan: AMP_FOCUSED):                                                              |
| [ACP: Desactivado en este perfil] | [AMP >= 0.75] | [Tox+Hemo <= 0.70] | [HC50 >= 120 µM]         |
+---------------------------------------------------------------------------------------------------+
| Vista de Tabla: (•) Decisional   ( ) 5x ACP + 5x AMP   ( ) Conformal + AD   ( ) Completa (34 cols)|
+---------------------------------------------------------------------------------------------------+
```

#### 3. Continuidad del Bucle Cíclico (`M3 / P5 → Panel 4 → Módulo 1`)
```mermaid
flowchart LR
    M3["Módulo 3: Fijar Hotspot KDE-01"] -->|"Actualiza infill_target_id + toast"| P4["Panel 4 Motor B: X*, Y* sincronizados"]
    P5["Panel 5: Enviar Blanco Optuna BO-02"] -->|"Actualiza infill_target_id + st.switch_page"| P4
    P4 -->|"Reinyectar Gen_N+1 + Botón Ir a Módulo 1"| M1["Módulo 1: Comparar Gen_N+1 vs Padre en Linaje"]
```
