# Documentación de Referencia Técnica por Módulo (`ref/`)

Esta carpeta reúne los informes de referencia técnica y científica de **CAD-Peptides** (*Characterize, Analyze, Design & Predict Peptides*), desagregados por módulo funcional y capa transversal. Cada informe sigue una estructura homogénea de ocho secciones (**Definiciones básicas**, **Detalle metodológico**, **Detalle de las características y funcionalidades**, **Fundamentos teóricos y científicos con soportes**, **Qué elementos se asumen como verdades**, **Fronteras de uso**, **Manual de usuario / lógica de negocio** e **Interrelación con los demás módulos**), documentando ecuaciones exactas, parámetros por defecto, restricciones biofísicas del dominio, flujos operativos y referencias bibliográficas verificadas en el repositorio.

---

## Arquitectura cíclica DBTL entre módulos

El diseño racional de péptidos antimicrobianos (AMP) y anticancerígenos (ACP) sigue un bucle **Design–Build–Test–Learn (DBTL)** trazable mediante linaje (`id`, `parent_id`, `generation`, `origin_module`) sobre `peptide_pool`:

```mermaid
flowchart LR
    P0["Panel 0: Ingesta, Quimica y Truncamiento"] --> M1["Modulo 1: Descriptores y Desarrollabilidad"]
    M1 --> M2["Modulo 2: PLM, Conformal y Selectividad"]
    M2 --> M3["Modulo 3: Boveda DuckDB, Topologia y MSA"]
    M3 --> P4["Panel 4: Mutador Dirigido y Vanguard MOEA"]
    P4 -->|"Reinyectar Gen N+1"| M1
    M2 --> P5["Panel 5: Validacion 3D y Active Learning"]
    P5 -->|"Retroalimentacion Wet-Lab"| M2
    P0 --> P6["Panel 6: Autopilot DBTL y Calibracion"]
    P6 -->|"Orquestacion y Calibracion por Familia"| M2
    INF["Infraestructura Transversal (Esquemas, Storage, Sesiones, Reportes, UI)"] -.-> P0
    INF -.-> M1
    INF -.-> M2
    INF -.-> M3
    INF -.-> P4
    INF -.-> P5
    INF -.-> P6
```

---

## Índice maestro de informes

| N.º | Informe | Módulo / Capa | Paquetes `src/` y `ui/` cubiertos | Alcance principal |
| :---: | :--- | :--- | :--- | :--- |
| 00 | [Panel 0 — Ingesta y Química](00_panel0_ingesta_quimica.md) | Panel 0 | `src/ingest_panel0.py`, `data/monomers/`, `ui/sections/p0_sections.py` | Ingesta (`FASTA`, `MOD_INLINE`, `BILN`, `HELM`, `SMILES`), traducción de modificaciones, descriptores atómicos RDKit, truncamiento por ventana deslizante (`20–23 aa` / `12–18 aa`) y diversificación semilla ($\le 5$ mutaciones). |
| 01 | [Módulo 1 — Descriptores y Desarrollabilidad](01_modulo1_descriptores_desarrollabilidad.md) | Módulo 1 | `src/descriptors/`, `src/developability.py`, `ui/sections/m1_sections.py` | 48 descriptores 1D/2D, carga Henderson–Hasselbalch (pH 7.4, 7.0 y 6.4), momento hidrofóbico de Eisenberg ($\mu_H$), rueda helicoidal, superficies 3D, clustering y desarrollabilidad preclínica (proteólisis, AGGRESCAN, solubilidad, SPPS). |
| 02 | [Módulo 2 — Predicción Funcional Calibrada](02_modulo2_prediccion_funcional_plm_conformal.md) | Módulo 2 | `src/embeddings_plm.py`, `src/ml_predictors_mod2.py`, `src/acp_mtl_predictor.py`, `src/acp_benchmarks.py`, `src/functional/`, `src/external_predictors.py`, `src/predictor_runners/` | Embeddings híbridos `ESM-2` + `ECFP6` quiral + biofísica, splits por identidad ($\le 40\%$), Split Conformal Prediction (IC 90%), Dominio de Aplicabilidad ($k$-NN coseno), fusión multifidelidad, vida media de Cavaco ($t_{1/2}$), deseabilidad de Derringer–Suich y runners CLI externos. |
| 03 | [Módulo 3 — Bóveda, Topología y MSA](03_modulo3_boveda_topologia_msa.md) | Módulo 3 | `src/vault/`, `src/msa/`, `scripts/update_peptide_vault.py`, `ui/sections/m3_*.py` | Bóveda DuckDB (`PeptideVaultDB`), sincronización DBAASP v3 / DRAMP y carga local `data/dbs_raw/`, búsqueda `k-NN` y homología, proyección UMAP + KDE acotado al Convex Hull (`UnexploredHotspot`), MiniSom, y alineamiento global múltiple (`BLOSUM62` + `UPGMA` Gotoh / `clustalo`) con visor RasMol. |
| 04 | [Panel 4 — Mutagénesis y Vanguard MOEA](04_panel4_mutagenesis_vanguard_moea.md) | Panel 4 | `src/mutator/`, `ui/sections/p4_*.py` | Regla estricta de $\le 5$ mutaciones y cero bloqueos por defecto; Motor A (mutador estratificado por intencionalidad, escaneo D-aa y `ESM-2` LLR); Motor B v2 (`pymoo` `SMS-EMOA` / `NSGA-II` / `NSGA-III`, `MAP-Elites`, *Pareto Knee Points*, alfabeto SPPS) y reinyección cíclica `Gen_N+1`. |
| 05 | [Panel 5 — Validación 3D y Active Learning](05_panel5_validacion_3d_active_learning.md) | Panel 5 | `src/structure/`, `src/al/`, `ui/sections/p5_*.py` | Plegamiento 3D (`ESMFold v1` local, API remota, importación PDB `PEP-FOLD4`/`AlphaFold3`, hélice idealizada de respaldo), `3D-HM`, $R_g$, $d_{\text{EE}}$, `pLDDT`, ingesta CSV *wet-lab* con datos censurados, consolidación GM-MIC, selección MaxMin y optimización bayesiana con `Optuna`. |
| 06 | [Panel 6 — Autopilot DBTL y Calibración](06_panel6_autopilot_dbtl_calibracion.md) | Panel 6 | `src/autopilot/`, `src/calibration/`, `scripts/run_campaign.py`, `ui/sections/p6_*.py` | Campañas autónomas desde una semilla única: diagnóstico de 9 cuellos de botella, enrutamiento de optimización, asignación de lotes (`SEED_CONTROL`, `EXPLOIT_TOP`, `EXPLORE_UNCERTAIN`), runner CLI reproducible y `FamilyCalibrator` JSON sin `pickle`. |
| 07 | [Infraestructura Transversal, Sesiones, Reportes y UI](07_infraestructura_sesiones_reportes_storage.md) | Transversal | `src/models.py`, `src/exceptions.py`, `src/constants.py`, `src/storage/`, `src/session_manager.py`, `src/reporting/`, `app.py`, `ui/` | Contrato `PeptideRecord` y `FilterConfig`, jerarquía de excepciones, migraciones DuckDB (`schema_version`), integridad SHA-256 de artefactos ML, sesiones JSON v2.0 atómicas, exportador ejecutivo (`PDF` + `ZIP` + `HTML` offline) y UI multipágina tipada (`AppSessionState`). |
| QA | [Auditoría de Validación, Sesgos e Integridad Científica](AUDIT_VALIDACION_Y_SESGOS.md) | Transversal (`ref/` ↔ `tests/test_ref_*.py`) | `tests/test_ref_00_*.py` .. `tests/test_ref_07_*.py` | Matriz de validación (`61/61` pruebas de conformidad + `5/5` invariantes), divergencias código vs. documentación, taxonomía de sesgos y plan de acciones `P0`/`P1`/`P2`. |

---

## Convención estructural común

Todos los informes de esta carpeta (`00_` a `07_`) contienen exactamente estas ocho secciones estandarizadas:

1. **Definiciones básicas:** glosario de términos biofísicos/computacionales, unidades y entidades de datos clave.
2. **Detalle metodológico:** flujo operativo, diagramas, formulación matemática exacta verificada en código fuente, constantes y estrategias de respaldo (*fallback*).
3. **Detalle de las características y funcionalidades:** tabla de capacidades, parámetros configurables con valores por defecto, restricciones del dominio, visualizaciones y contratos de integración.
4. **Fundamentos teóricos y científicos (con soportes):** justificación científica de las decisiones de diseño acompañada de referencias bibliográficas numeradas verificadas en [`CITATIONS.md`](../CITATIONS.md).
5. **Qué elementos se asumen como verdades:** tabla de supuestos axiomáticos, biofísicos, químicos, estadísticos y operativos, impacto si fallan y mecanismos de mitigación en el software.
6. **Fronteras de uso:** matriz de alcance real (*Dentro de frontera*, *Uso con cautela*, *Fuera de frontera*) con límites numéricos/químicos/muestrales verificados en código.
7. **Manual de usuario (lógica de negocio):** prerrequisitos, flujo operativo paso a paso en UI/CLI, interpretación de semáforos/métricas, criterios de decisión y solución de advertencias frecuentes.
8. **Interrelación con los demás módulos:** tabla bidireccional (*Upstream* y *Downstream*) con contratos exactos (`PeptideRecord`, `AppSessionState`, tablas DuckDB, archivos) y efecto en cascada dentro del ciclo DBTL.
