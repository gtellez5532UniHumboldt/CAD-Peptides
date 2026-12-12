# Informe de Referencia Técnica — Panel 5: Validación Estructural 3D y Ciclo *Wet-Lab* Active Learning

El Panel 5 conecta el diseño computacional con la verificación estructural tridimensional y la experimentación en laboratorio húmedo (*wet-lab*), cerrando las fases **Build–Test–Learn** del ciclo DBTL en **CAD-Peptides** [1]. En su primera vertiente, pliega e inspecciona los finalistas Top-$K$ mediante modelos 3D reales (`ESMFold v1` local en GPU/CPU, API remota de `ESMFold` o archivos `.pdb` importados de `PEP-FOLD4` / `AlphaFold3` / `ColabFold`, con respaldo geométrico idealizado etiquetado explícitamente) y calcula descriptores tridimensionales exactos sobre coordenadas atómicas (`3D-HM`, $R_g$, $d_{\text{EE}}$, porcentaje de hélice $\alpha$ 3D y `pLDDT`). En su segunda vertiente, prioriza lotes diversos y de alto valor informativo para síntesis experimental mediante *Active Learning* (**MaxMin** con incertidumbre conformal 90%), ingesta resultados experimentales multi-blanco con datos censurados (`>`, `<`) en DuckDB (`wetlab_assays`), consolida métricas `GM-MIC` y techo de seguridad humano hacia `PeptideVaultDB`, recalibra la suite predictiva y sugiere nuevos blancos biofísicos óptimos con `Optuna` (`NSGAIISampler`) para retroalimentar al Panel 4.

| Campo | Detalle |
| :--- | :--- |
| **Módulos / archivos fuente** | [`src/structure_3d.py`](../src/structure_3d.py) y [`src/active_learning.py`](../src/active_learning.py) (fachadas públicas); [`src/structure/folding.py`](../src/structure/folding.py), [`src/structure/geometry.py`](../src/structure/geometry.py), [`src/structure/viewer.py`](../src/structure/viewer.py); [`src/al/wetlab_log.py`](../src/al/wetlab_log.py), [`src/al/csv_ingest.py`](../src/al/csv_ingest.py), [`src/al/acquisition.py`](../src/al/acquisition.py), [`src/al/bayesian_bo.py`](../src/al/bayesian_bo.py) |
| **Interfaz UI / CLI** | [`ui/pages/p5_validation.py`](../ui/pages/p5_validation.py), [`ui/sections/p5_structure_3d.py`](../ui/sections/p5_structure_3d.py), [`ui/sections/p5_active_learning.py`](../ui/sections/p5_active_learning.py) |
| **Entradas principales** | Candidatos Top-$K$ de `peptide_pool`, archivos `.pdb`/`.ent` externos opcionales, parámetros de adquisición AL (`strategy`, `batch_size`), CSV/TSV experimentales en formato Largo Multi-Blanco o Ancho Resumen y registros consolidados de `PeptideVaultDB` |
| **Salidas principales** | `Structure3DReport` (sincronizado en `record.helical`), archivos `.pdb` cacheados/descargables, visores `py3Dmol` y `Plotly 3D`, lista priorizada `ActiveLearningCandidate`, plantillas CSV para laboratorio, registros en `data/wetlab_assays.duckdb`, actualización de `PeptideVaultDB` y `BayesianTargetSuggestion` (`BO-##`) enviada a `infill_target_point` |
| **Dependencias opcionales y fallback** | `torch`/`transformers` (`facebook/esmfold_v1`) y `httpx` (API ESMFold): degradan al constructor determinista `build_idealized_alpha_helix_pdb` marcado con `is_fallback=True`; `py3Dmol`: degrada a visor `Plotly` 3D 100% offline; `duckdb`: degrada a `sqlite3`; `optuna`: degrada a búsqueda aleatoria uniforme sobre el mismo espacio acotado |

---

## 1. Definiciones básicas

| Término / Símbolo | Definición técnica en el contexto del Panel 5 | Unidad / Rango |
| :--- | :--- | :--- |
| **Momento Hidrofóbico 3D (`3D-HM`)** | Magnitud del vector promedio de hidrofobicidad de Eisenberg proyectado perpendicularmente al eje principal de inercia de la estructura 3D real del péptido [2]. | Adimensional ($\ge 0$) |
| **Radio de Giro ($R_g$)** | Desviación cuadrática media de las coordenadas de carbono alfa ($C_\alpha$) respecto a su centroide geométrico; mide compacidad global. | $\text{\AA}$ |
| **Distancia extremo-a-extremo ($d_{\text{EE}}$)** | Distancia euclidiana entre el primer y el último carbono alfa ($C_{\alpha,1}$ y $C_{\alpha,N}$) del modelo PDB. | $\text{\AA}$ |
| **`pLDDT` medio** | Confianza local por residuo extraída de la columna *B-factor* de archivos PDB predictivos (`ESMFold`, `AlphaFold3`, `ColabFold`); normalizada automáticamente a $[0, 100]$ si el modelo reporta $[0, 1]$. | $[0, 100]$ (`None` en respaldo idealizado) |
| **Adquisición de *Active Learning*** | Función escalar que pondera explotación conservadora ($D_{\text{cons}}$, desarrollabilidad y validación 3D), incertidumbre epistémica (ancho conformal $90\%$ y desacuerdo entre canales) y penalización por Dominio de Aplicabilidad (`Out-of-Domain`). | $[0, 1]$ |
| **Diversidad MaxMin** | Selección secuencial codiciosa que multiplica la adquisición por $(0.65 + 0.35 \cdot d_{\min})$ respecto a los candidatos ya elegidos en el lote en espacio de embeddings `ESM-2` (o M1 estandarizados). | Factor de ganancia $[0, 1]$ |
| **Datos censurados (`>`, `<`, `>=`, `<=`)** | Mediciones experimentales fuera del límite superior o inferior de cuantificación del ensayo (ej. `>128 uM` en `PBMCs` o `hRBC`), almacenadas preservando `value_operator` e `is_censored`. | Operador $\in \{=, >, <\}$ |
| **`GM-MIC` y Techo de Seguridad ($S_{\text{seguro}}$)** | Media geométrica de las concentraciones inhibitorias mínimas (`MIC`) entre múltiples cepas bacterianas y cota mínima conservadora entre `HC50` (eritrocitos `hRBC`) y `CC50` (células sanas/`PBMCs`). | $\mu\text{M}$ |
| **Sugerencia Bayesiana (`BO-##`)** | Vector óptimo de $5$ descriptores biofísicos (`BAYESIAN_TARGET_FEATURES`) hallado por `Optuna NSGAIISampler` sobre modelos sustitutos ponderados $5\times$ hacia evidencia *wet-lab* real. | Diccionario de descriptores M1 |

### Entidades de datos y contratos clave

- **`Structure3DReport`** ([`src/structure/geometry.py`](../src/structure/geometry.py#L64-L100)): almacena secuencia, `source_backend`, bandera explícita `is_fallback`, texto PDB completo, `n_residues`, `mean_plddt`, `hydrophobic_moment_3d`, `mu_3d_vector`, `radius_of_gyration_a`, `end_to_end_distance_a`, `helix_content_3d_pct`, `amphipathic_3d_ratio`, `warnings`, `cache_path` y `residue_details`. Al sincronizarse con `attach_structure_3d_to_record`, actualiza los campos 3D en `PeptideRecord.helical`.
- **`WetLabAssayRecord`** ([`src/al/wetlab_log.py`](../src/al/wetlab_log.py#L55-L82)): fila validada de medición experimental con `batch_id`, `assay_type` (`MIC`, `IC50_TUMOR`, `CC50_HEALTHY`, `HC50`, `WIDE_SUMMARY`), `target_name`, `measured_value_um`, valores tipificados por blanco, `value_operator`, `is_censored`, `campaign_id`, `round_num` y `seed_id`.
- **`ActiveLearningCandidate`** ([`src/al/wetlab_log.py`](../src/al/wetlab_log.py#L84-L117)): registro de priorización con `exploit_score`, `uncertainty_score`, `ad_status`, `ad_distance`, `acquisition_score`, `diversity_gain`, `selected_for_batch`, `batch_rank` y `rationale`.
- **`BayesianTargetSuggestion`** ([`src/al/wetlab_log.py`](../src/al/wetlab_log.py#L120-L129)): propuesta Pareto de `Optuna` con `suggestion_id` (`BO-01`, ...), `predicted_potency`, `predicted_hc50_um`, `ad_support_score` y `target_descriptors`.

---

## 2. Detalle metodológico

### 2.1 Flujo operativo de validación 3D y bucle *Wet-Lab* DBTL

```mermaid
flowchart LR
    POOL["Candidatos Top-K (PeptidePool)"] --> FOLD{"Backend 3D (predict_structure_3d)"}
    FOLD -- "PDB Externo" --> PARSE["parse_pdb_residues"]
    FOLD -- "Local CUDA/CPU" --> ESM_L["LocalESMFoldEngine (facebook/esmfold_v1)"]
    FOLD -- "API Remota" --> ESM_A["ESMFold API + Cache Disco"]
    FOLD -- "Sin red / sin pesos" --> IDH["build_idealized_alpha_helix_pdb (is_fallback=True)"]
    ESM_L --> PARSE
    ESM_A --> PARSE
    IDH --> PARSE
    PARSE --> GEOM["analyze_pdb_structure (3D-HM, Rg, d_EE, % Helice, pLDDT)"]
    GEOM --> SYNC3D["attach_structure_3d_to_record (record.helical)"]
    SYNC3D --> AL["rank_candidates_active_learning (MaxMin + Conformal)"]
    AL --> TPL["Plantillas CSV (Largo Multi-Blanco / Ancho)"]
    TPL --> LAB["Laboratorio Humedo (MIC, IC50_TUMOR, CC50_HEALTHY, HC50)"]
    LAB --> ING["parse_wetlab_assay_csv + WetLabAssayLog (DuckDB)"]
    ING --> CONS["ingest_wetlab_results_to_vault (GM-MIC + Techo Seguro)"]
    CONS --> RECAL["Recalibracion PLM Conformal + apply_wetlab_evidence_to_pool"]
    CONS --> BO["suggest_bayesian_descriptor_targets (Optuna NSGAIISampler)"]
    BO -- "infill_target_point" --> P4["Panel 4 (Motor B)"]
```

### 2.2 Backends de plegamiento 3D y respaldo honesto

La función `predict_structure_3d` ([`src/structure/folding.py`](../src/structure/folding.py#L171-L256)) aplica una cascada estricta de resolución sin ocultar degradaciones:

1. **Importación directa de PDB externo (`uploaded_pdb_text`):** analiza inmediatamente archivos `.pdb`/`.ent` generados en `PEP-FOLD4` (sensible a pH y fuerza iónica) [3], `AlphaFold3` o `ColabFold` (`is_fallback=False`). En UI se restringe al primer candidato seleccionado para evitar respaldos silenciosos en el resto.
2. **ESMFold local (`LocalESMFoldEngine`, `facebook/esmfold_v1`):** detecta pesos locales en `data/models/esmfold_v1_safetensors/` (`model.safetensors` + `config.json`) o descarga bajo demanda desde HuggingFace [4]. En GPU CUDA convierte el tronco lingüístico `model.esm` a `half()` (`fp16`), configura `model.trunk.set_chunk_size(64)` y ejecuta con `num_recycles=3` (límite $\le 400$ residuos). Cachea por hash SHA-256 en `data/cache/structures_3d/esmfold_local_<hash>.pdb`.
3. **ESMFold API remota (`fetch_esmfold_pdb`):** consulta `https://api.esmatlas.com/foldSequence/v1/pdb/` (`timeout_s=25.0`, máx. $400$ residuos) con caché en `data/cache/structures_3d/esmfold_<hash>.pdb`.
4. **Respaldo geométrico determinista (`build_idealized_alpha_helix_pdb`):** si fallan los motores previos o se elige `idealized`, construye átomos `N, CA, C, O, CB` en hélice $\alpha$ ideal ($r_{C_\alpha} = 2.30\;\text{\AA}$, ascenso $= 1.50\;\text{\AA}$, giro $= 100^\circ/\text{residuo}$), desplazamiento radial específico de cadena lateral `_SIDECHAIN_RADIAL_OFFSET_A` ($0.0\;\text{\AA}$ en `G` hasta $3.55\;\text{\AA}$ en `R`), sesgo axial para D-aminoácidos (`z_bias = -0.35` frente a `+0.15`) y quiebre acumulativo de Prolina interna (`22.0°` en el plano $XZ$ mediante `_apply_proline_kink`). Marca obligatoriamente `is_fallback=True`, `mean_plddt=None` y añade advertencia explícita tanto en la cabecera PDB como en `warnings`.

### 2.3 Descriptores geométricos 3D exactos sobre coordenadas PDB

A partir de los registros `ATOM` de la primera cadena (`parse_pdb_residues`), extrayendo el carbono alfa $\mathbf{r}_{C_\alpha, i}$ y el centroide de átomos pesados de la cadena lateral $\mathbf{r}_{\text{sc}, i}$ (o $\mathbf{r}_{C_\alpha, i}$ en Glicina), `analyze_pdb_structure` calcula:

1. **Radio de giro ($R_g$) y distancia extremo-a-extremo ($d_{\text{EE}}$):**
   $$R_g = \sqrt{\frac{1}{N}\sum_{i=1}^{N} \left\|\mathbf{r}_{C_\alpha, i} - \bar{\mathbf{r}}_{C_\alpha}\right\|_2^2}, \qquad d_{\text{EE}} = \left\|\mathbf{r}_{C_\alpha, N} - \mathbf{r}_{C_\alpha, 1}\right\|_2$$
2. **Eje principal de inercia y Momento Hidrofóbico 3D (`3D-HM`, Reißer et al. [2]):** para $N \ge 4$, ejecuta SVD sobre las coordenadas centradas $(\mathbf{r}_{C_\alpha} - \bar{\mathbf{r}}_{C_\alpha}) = U \Sigma V^\top$. Si el primer valor singular domina ($\sigma_1 > 1.3\,(\sigma_2 + 10^{-6})$), define el eje helicoidal $\hat{\mathbf{a}} = \mathbf{v}_1 / \|\mathbf{v}_1\|_2$ y proyecta cada vector de cadena lateral al plano ortogonal:
   $$\mathbf{r}_{\perp, i} = (\mathbf{r}_{\text{sc}, i} - \bar{\mathbf{r}}_{C_\alpha}) - \big((\mathbf{r}_{\text{sc}, i} - \bar{\mathbf{r}}_{C_\alpha}) \cdot \hat{\mathbf{a}}\big)\,\hat{\mathbf{a}}, \qquad \hat{\mathbf{u}}_i = \frac{\mathbf{r}_{\perp, i}}{\|\mathbf{r}_{\perp, i}\|_2}$$
   $$\mathbf{v}_{\text{3D-HM}} = \frac{1}{N}\sum_{i=1}^{N} H_i\,\hat{\mathbf{u}}_i, \qquad \text{3D-HM} = \|\mathbf{v}_{\text{3D-HM}}\|_2$$
   Además calcula la razón anfipática 3D (`amphipathic_3d_ratio`) como $\bar{H}(\hat{\mathbf{u}}_i \cdot \hat{\mathbf{v}}_{\text{3D-HM}} \ge 0) - \bar{H}(\hat{\mathbf{u}}_i \cdot \hat{\mathbf{v}}_{\text{3D-HM}} < 0)$.
3. **Contenido helicoidal $\alpha$ 3D geométrico (`_compute_geometric_helix_content`):** sin depender de binarios DSSP externos, marca los tramos $[i, i+4)$ como helicoidales cuando se cumplen simultáneamente las distancias reales:
   $$4.30\;\text{\AA} \le d(\mathbf{r}_{C_\alpha, i}, \mathbf{r}_{C_\alpha, i+3}) \le 5.95\;\text{\AA} \quad \land \quad 5.20\;\text{\AA} \le d(\mathbf{r}_{C_\alpha, i}, \mathbf{r}_{C_\alpha, i+4}) \le 7.00\;\text{\AA}$$
   reportando el porcentaje medio de residuos helicoidales.
4. **Advertencias químicas:** si existen D-aminoácidos o NNAAs (`non_natural_positions`), emite una advertencia explícita indicando que el PDB canónico modela únicamente L-aminoácidos estándar; si `mean_plddt < 65.0`, alerta confianza estructural moderada/baja.

### 2.4 Active Learning multiobjetivo y selección diversa MaxMin

En [`src/al/acquisition.py`](../src/al/acquisition.py), `rank_candidates_active_learning` puntúa cada candidato combinando explotación, incertidumbre y Dominio de Aplicabilidad:

- **Explotación ($\text{Exploit}_i$):** toma $D_{\text{base}} = 0.65\,D + 0.35\,D_{\text{cons}}$ (cuando hay intervalos conformales) multiplicado por factores de desarrollabilidad (`0.84` si falla `developability_pass`, `0.88` si agregación $> 1.0$, `0.90` si solubilidad $< 0.30$, `0.88` si SPPS $> 60.0$) y factores 3D reales (`0.82` si `pLDDT < 65`, `0.85` si hélice 3D $< 35\%$), más $+0.08$ si supera los filtros de viabilidad M2 (o $-0.05$).
- **Incertidumbre ($\text{Uncert}_i$):** a partir de los anchos conformales al $90\%$ normalizados ($w_{\text{ACP}} = \Delta\text{ACP}/3.0$, $w_{\text{AMP}} = \Delta\text{AMP}$, $w_{\text{HC}} = \Delta\text{HC}_{50}/250.0$) ponderados según `targeting_mode` (`0.35/0.35/0.30` en `MIXED_DUAL`, `0.50` al objetivo primario en modos enfocados), sumando el desacuerdo epistémico entre canales ($0.25 \min(1, 2.5\,\text{epistemic\_disagreement})$). Sin suite conformal, usa la dispersión estándar entre los 5 predictores ACP y los 5 predictores AMP.
- **Adquisición base y selección codiciosa MaxMin:**
  $$\text{Acq}_i = \text{clip}\!\left((w_{\text{exp}}\,\text{Exploit}_i + w_{\text{unc}}\,\text{Uncert}_i) \cdot m_{\text{AD}}(i),\; 0,\; 1\right)$$
  donde $m_{\text{AD}}$ vale `1.00` (`In-Domain`), `0.96` (`Borderline`), `ood_weight` (`Out-of-Domain`) o `0.90` (`Not Evaluated`). En cada paso $r = 1 \dots K$, selecciona el candidato no elegido que maximiza:
  $$i^* = \arg\max_{i \notin S} \; \text{Acq}_i \cdot \Big(0.65 + 0.35 \cdot \min_{j \in S} \tilde{d}(i, j)\Big)$$
  donde $\tilde{d}(i, j) \in [0, 1]$ es la distancia euclidiana normalizada sobre embeddings `ESM-2` (o sobre 6 descriptores M1 estandarizados como respaldo).

### 2.5 Ingesta *Wet-Lab* multi-blanco, consolidación y Optimización Bayesiana (`Optuna`)

1. **Parsing con censura y conversión de unidades (`parse_wetlab_assay_csv`):** detecta automáticamente delimitador (`,`, `;`, `\t`) y formato (Largo Multi-Blanco o Ancho Resumen). `_parse_censored_value` extrae operadores (`>`, `>=`, `≥`, `<`, `<=`, `≤`), toma el punto medio de rangos (ej. `4-8` $\rightarrow 6.0$) y convierte $\mu\text{g}/\text{mL}$ a $\mu\text{M}$ usando la masa molecular real resuelta por química del péptido (`exact_mw_atomic` o `mw`):
   $$C_{\mu\text{M}} = \frac{C_{\mu\text{g/mL}} \cdot 1000}{\text{MW}_{\text{Da}}}$$
2. **Consolidación y registro (`WetLabAssayLog` $\rightarrow$ `PeptideVaultDB`):** guarda cada ensayo individual en `data/wetlab_assays.duckdb` (clave primaria `batch_id::canonical_sequence::modification_signature::assay_type::target_key`). Al consolidar por péptido y firma química hacia `PeptideVaultDB`, calcula la media geométrica de potencia y el techo conservador de seguridad humana:
   $$\text{GM-MIC} = \exp\!\left(\frac{1}{m}\sum_{k=1}^{m} \ln(\text{MIC}_k)\right), \qquad S_{\text{seguro}} = \min\big(\min(\text{HC}_{50,\text{hRBC}}),\; \min(\text{CC}_{50,\text{sanas/PBMCs}})\big)$$
   Además, `apply_wetlab_evidence_to_pool` guarda la instantánea previa (`prediction_snapshot_pre_wetlab`), actualiza los candidatos equivalentes en `peptide_pool` con `is_experimental_ref=True`, recalcula el Índice de Selectividad experimental ($\text{SI} = S_{\text{seguro}} / \text{Potencia}_{\text{ef}}$) y re-evalúa filtros de viabilidad. Si `retrain_suite=True`, reentrena `ConformalPLMSuite` y re-evalúa el pool.
3. **Optimización Bayesiana Multiobjetivo (`suggest_bayesian_descriptor_targets`):** entrena dos regresores sustitutos `RandomForestRegressor` (`n_estimators=60`, `max_depth=6`) sobre `BAYESIAN_TARGET_FEATURES` (`net_charge_ph7_4`, `mu_h`, `hydrophobic_ratio`, `aliphatic_index`, `boman_index`) escalados con `StandardScaler`, asignando peso muestral **$5.0$** a registros `WetLab_*` y **$1.0$** a registros previos de la bóveda. Un tercer objetivo estima el soporte en el Dominio de Aplicabilidad mediante `NearestNeighbors` ($k=3$) respecto al percentil $80$ de distancias internas $d_{\text{ref}}$:
   $$S_{\text{AD}}(\mathbf{x}) = \text{clip}\!\left(1 - \frac{\bar{d}_{3\text{-NN}}(\mathbf{x})}{\max(1.0,\; 2\,d_{\text{ref}})},\; 0,\; 1\right)$$
   `optuna.samplers.NSGAIISampler` [5] maximiza simultáneamente `(Potencia, HC50, Soporte_AD)` dentro de los percentiles $5\text{–}95\%$ de la bóveda (con respaldo a muestreo aleatorio si `optuna` no está instalado) y filtra sugerencias con separación mínima $\ge 0.45$ en espacio estandarizado.

---

## 3. Detalle de las características y funcionalidades

| Funcionalidad / Componente | Parámetros configurables y valores por defecto | Formatos I/O y visualizaciones |
| :--- | :--- | :--- |
| **Validación 3D Top-$K$** (`predict_structure_3d`) | `backend="auto"` (`esmfold_local`, `auto`, `idealized`, `upload_pdb`), `allow_network=True`, `allow_local_esmfold=False`, `num_recycles=3` (local), `timeout_s=25.0` (API) | Lee/cachea `.pdb` (`.ent` en carga); botón de descarga `{name}_3d.pdb` |
| **Visores 3D interactivos** (`src/structure/viewer.py`) | `color_scheme="hydrophobicity"` o `"plddt"`, `width=720` (UI `620`), `height=440` (UI `460`) | WebGL `py3Dmol` [6] con flecha naranja `3D-HM` + gráfico `Plotly` `Scatter3d` offline (`Cα`, centroides laterales y vector `3D-HM`) |
| **Priorización Active Learning** (`rank_candidates_active_learning`) | `batch_size=5` (UI: `1–20`), `strategy="balanced"` (`w_exploit=0.62, w_uncert=0.38, ood_weight=0.45`), `exploitation` (`0.85/0.15/0.35`), `exploration` (`0.30/0.70/0.85`) | Tabla rankeada + diagrama de dispersión `Plotly` Explotación LCB vs. Incertidumbre Conformal coloreado por `AD` |
| **Plantillas y parser *Wet-Lab*** (`generate_wetlab_assay_template_csv`, `parse_wetlab_assay_csv`) | `batch_id="DBTL-R1"`, `template_format="wide"` o `"long"`, cepas por defecto (`E. coli ATCC 25922`, `S. aureus ATCC 29213`, `P. aeruginosa PAO1`), `MCF-7`, `PBMCs` | Exporta/ingesta `.csv` y `.tsv`; reconoce automáticamente aliases de columnas y prefijos de células sanas (`pbmc`, `hek293`, `hacat`, `vero`, `mrc-5`, etc.) |
| **Bitácora y recalibración** (`WetLabAssayLog`, `ingest_wetlab_results_to_vault`) | `db_path="data/wetlab_assays.duckdb"`, `retrain_suite=False` (UI: `True`) | Migraciones automáticas v1/v2 en DuckDB (fallback SQLite) y tabla resumen consolidada por péptido |
| **Optimización Bayesiana** (`suggest_bayesian_descriptor_targets`) | `n_trials=60` (UI: `30–150`), `n_suggestions=5`, `random_seed=42`, `targeting_mode="MIXED_DUAL"` | Tabla de sugerencias `BO-01..BO-05` y botón de envío directo a `st.session_state["infill_target_point"]` (Panel 4) |

---

## 4. Fundamentos teóricos y científicos (con soportes)

La evaluación estructural en tres dimensiones es indispensable para filtrar falsos positivos heredados de modelos 1D/2D. Un péptido con alta propensión teórica en hélice ideal puede sufrir quiebres conformacionales, colapso hidrofóbico o pérdida de segregación anfipática en solución acuosa. La formulación del vector `3D-HM` introducida por Reißer et al. [2] resuelve esta limitación al calcular el momento dipolar hidrofóbico directamente sobre las posiciones atómicas reales de las cadenas laterales proyectadas ortogonalmente al eje de la hélice, permitiendo verificar si la cara apolar continua existe en la conformación plegada por `ESMFold v1` [4] o `PEP-FOLD4` [3]. Asimismo, conservar el historial de confianza local `pLDDT` y reportar de forma transparente la bandera `is_fallback` en modelos idealizados evita confundir una geometría sintética con una predicción *de novo* [4, 6].

En la transición del espacio *in silico* al laboratorio húmedo, la teoría de *Active Learning* conformal demuestra que seleccionar candidatos únicamente por puntuación media maximiza la redundancia y expone la campaña a fallos fuera del Dominio de Aplicabilidad [7, 8]. Combinar la deseabilidad conservadora LCB ($D_{\text{cons}}$) con el ancho de los intervalos conformales al $90\%$ [7, 8] y la selección **MaxMin** sobre embeddings `ESM-2` [4] equilibra el rendimiento inmediato del lote de síntesis con la reducción de incertidumbre epistémica en regiones vecinas. Por último, la consolidación mediante media geométrica (`GM-MIC`) refleja la distribución log-normal estándar de las diluciones seriadas en microbiología, mientras que tomar el mínimo entre `HC50` eritrocitaria y `CC50` en células sanas/PBMCs impone un techo toxicológico estricto antes de reponderar $5\times$ los modelos sustitutos de `Optuna NSGAIISampler` [5] para guiar la siguiente ronda de mutagénesis en el Panel 4.

### Soportes bibliográficos

[1] Téllez Ramirez, G. A. (2026). *CAD-Peptides: Characterize, Analyze, Design & Predict Amphipathic Alpha-Helical Antimicrobial and Anticancer Peptides* (v1.0.0). Corporación Universitaria Empresarial Alexander Von Humboldt (Licencia Apache-2.0).

[2] Reißer, S., Strandberg, E., Steinbrecher, T., & Ulrich, A. S. (2014). 3D Hydrophobic Moment Vectors as a Tool to Characterize the Surface Polarity of Amphiphilic Peptides. *Biophysical Journal*, 106(11), 2385–2394. DOI: `10.1016/j.bpj.2014.04.020`.

[3] Rey, J., Murail, S., de Vries, S., Derreumaux, P., & Tuffery, P. (2023). PEP-FOLD4: a pH-dependent force field for peptide structure prediction in aqueous solution. *Nucleic Acids Research*, 51(W1), W432–W437. DOI: `10.1093/nar/gkad376`.

[4] Lin, Z., Akin, H., Rao, R., Hie, B., Zhu, Z., Lu, W., Smetanin, N., Verkuil, R., Kabeli, O., Shmueli, Y., dos Santos Costa, A., Fazel-Zarandi, M., Sercu, T., Candido, S., & Rives, A. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science*, 379(6637), 1123–1130. DOI: `10.1126/science.ade2574`.

[5] Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD '19)*, 2623–2631. DOI: `10.1145/3292500.3330701`.

[6] Rego, N., & Koes, D. (2015). 3Dmol.js: molecular visualization with WebGL. *Bioinformatics*, 31(8), 1322–1324. DOI: `10.1093/bioinformatics/btu829`.

[7] Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer; Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized Quantile Regression. *Advances in Neural Information Processing Systems (NeurIPS)*.

[8] Taquet, V., Blot, V., Morzadec, T., Lacombe, L., & Brunel, N. (2022). MAPIE: an open-source library for distribution-free uncertainty quantification. *arXiv:2207.12274*.

---

## 5. Qué elementos se asumen como verdades

Las capacidades de validación estructural 3D y de aprendizaje activo experimental del Panel 5 descansan sobre las siguientes hipótesis de modelado y estadística experimental:

| Supuesto | Categoría | Impacto si se incumple | Mitigación o señal en el software |
| :--- | :--- | :--- | :--- |
| **Plegamiento monomérico en vacío/fase acuosa de cadena L-canónica** | Biofísico / Estructural | `ESMFold v1` modela una sola cadena de L-aminoácidos estándar sin bicapas lipídicas, oligomerización tipo poro ni modificaciones no canónicas; puede subestimar la helicidad inducida por membrana. | `analyze_pdb_structure` emite advertencia explícita cuando existen D-aminoácidos o NNAAs (`non_natural_positions`); el usuario puede importar PDB de `PEP-FOLD4` (dependiente de pH/fuerza iónica) o `AlphaFold3`. |
| **Separación limpia entre predicción *de novo* y geometría idealizada** | Integridad científica | Tratar una hélice idealizada offline como validación estructural real induciría falsos positivos conformacionales (ocultando quiebres reales). | `build_idealized_alpha_helix_pdb` marca `is_fallback=True`, fija `mean_plddt=None`, inserta encabezados `REMARK` explícitos y la UI despliega un banner de advertencia diferenciando respaldo geométrico de plegamiento real. |
| **Criterio geométrico `3D-HM` basado en eje SVD de inercia** | Geométrico / Estructural | En péptidos globulares o altamente flexibles donde el primer valor singular no domina ($\sigma_1 \le 1.3\,\sigma_2$), no existe un eje cilíndrico único de hélice. | `analyze_pdb_structure` detecta la condición $\sigma_1 > 1.3\,(\sigma_2 + 10^{-6})$ y, si falla, proyecta respecto al centroide global en lugar de forzar un eje espurio. |
| **Comparabilidad experimental inter-ensayo en CSV *wet-lab*** | Experimental / Datos | Mezclar mediciones de cepas muy dispares, tiempos de incubación incompatibles o valores censurados tratados como exactos puede sesgar `GM-MIC` y el reentrenamiento. | `WetLabAssayLog` preserva `assay_type`, `target_name`, `value_operator` e `is_censored` por ensayo individual; `apply_wetlab_evidence_to_pool` guarda `prediction_snapshot_pre_wetlab` para trazabilidad. |
| **Distribución log-normal de `MIC`/`IC50` y cota conservadora de seguridad** | Estadístico / Toxicológico | Un promedio aritmético sobre diluciones seriadas quedaría dominado por valores altos; promediar toxicidad en `PBMCs` y `hRBC` ocultaría toxicidad crítica en un tejido. | `summarize_wetlab_by_peptide` usa media geométrica (`GM-MIC`, `GM-IC50`) para potencia y el mínimo estricto $\min(\text{HC}_{50}, \text{CC}_{50,\text{sanas}})$ como techo de seguridad. |

El Panel 5 asume además que la calibración iterativa del ciclo DBTL requiere volumen mínimo de evidencia en la bóveda antes de ajustar sustitutos bayesianos, protegiendo las recomendaciones `BO-##` con estimación explícita del soporte en el Dominio de Aplicabilidad (`ad_support_score`).

---

## 6. Fronteras de uso

La matriz siguiente especifica las fronteras operativas reales verificadas en `src/structure/` y `src/al/`:

| Escenario o entrada | Estado | Límite técnico real en código | Comportamiento esperado o advertencia |
| :--- | :--- | :--- | :--- |
| **Plegamiento 3D de péptidos canónicos Top-$K$ ($\le 400$ aa)** | `Dentro de frontera` | `len(seq) <= 400` en `LocalESMFoldEngine` y `fetch_esmfold_pdb`; `n_res >= 5` para cálculo de `% Hélice 3D`. | Pliega (o lee caché SHA-256 en `data/cache/structures_3d/`), calcula `3D-HM`, $R_g$, $d_{\text{EE}}$, `pLDDT` y sincroniza `record.helical`. |
| **Péptidos con D-aa, NNAAs o `Ac-/-NH2` en `ESMFold`** | `Uso con cautela` | `_clean_seq` extrae únicamente aminoácidos canónicos en `AA1_TO_AA3`; `build_idealized_alpha_helix_pdb` solo desplaza `CB` (`z_bias = -0.35`) en D-aa. | Emite advertencia `"ESMFold/PDB canónico solo modela L-aminoácidos estándar"`; la topología real de NNAAs requiere importación `.pdb` externa o modelado molecular externo. |
| **Modo `upload_pdb` con múltiples candidatos seleccionados** | `Uso con cautela` | `target_3d_ids = chosen_3d_ids[:1]` en `_execute_p5_3d_folding`. | Evalúa únicamente el primer candidato seleccionado para impedir que los restantes reciban respaldos idealizados silenciosos. |
| **Valores censurados (`>128`, `<0.5`) y rangos (`4-8`) en CSV *wet-lab*** | `Uso con cautela` | `_parse_censored_value` registra `value_operator` (`>`, `<`) e `is_censored=True`, pero `_safe_float` extrae el umbral numérico (o punto medio en rangos) para cálculo de `GM-MIC` y modelos. | Útil para priorización y alertas, pero un `>128 uM` entra numéricamente como `128.0 uM` en el cálculo de `SI` experimental y sustitutos `RandomForestRegressor`. |
| **Priorización MaxMin y Optimización Bayesiana (`Optuna BO`)** | `Dentro de frontera` / `Uso con cautela` | `rank_candidates_active_learning`: `batch_size` en UI `1–20`; `suggest_bayesian_descriptor_targets`: exige `len(vault_df) >= 8` y `len(cols) >= 3`, más `int(np.sum(hc50_mask)) >= 6` para entrenar `rf_hc` (`Optuna` `n_trials` UI `30–150`). | Con $< 8$ registros en bóveda retorna `"Sin suficientes registros experimentales (n < 8)"`; con $< 6$ datos `HC50` usa heurística lineal de respaldo; sin `optuna` cae a muestreo aleatorio uniforme. |
| **Uso de `Idealized_AlphaHelix_3D_Fallback` como prueba de plegamiento** | `Fuera de frontera` | `is_fallback=True`, `mean_plddt=None`, cabecera PDB `"NOT AN ESMFOLD OR PEP-FOLD4 DE NOVO FOLDING PREDICTION"`. | Nunca debe interpretarse como evidencia de estructura terciaria ni de estabilidad en solución; solo sirve para inspección geométrica de rueda y momento 3D idealizados. |
| **Secuencia vacía o $> 400$ residuos en `ESMFold`** | `Fuera de frontera` | `len(seq) > 400` aborta inferencia local y remota en `folding.py` / `structure_3d.py`. | Retorna error informativo en `failure_notes` y degrada al constructor idealizado (si hay residuos canónicos) o reporte vacío sin registros `ATOM`. |

---

## 7. Manual de usuario (lógica de negocio)

### 7.1 Prerrequisitos
1. Contar con candidatos evaluados en `st.session_state["peptide_pool"]` (idealmente tras ejecutar el Módulo 2 con `PLM_Conformal_90%` para disponer de intervalos conformales y estado `AD`).
2. Para plegamiento `ESMFold` local: disponer de `torch`, `transformers` y conectividad inicial (descarga $\sim 2.7\text{ GB}$ la primera vez) o los pesos locales en `data/models/esmfold_v1_safetensors/`.
3. Para ingesta *wet-lab* y `Optuna BO`: contar con archivo CSV/TSV de ensayos y al menos $8$ registros consolidados en `PeptideVaultDB`.

### 7.2 Flujo operativo paso a paso en la interfaz
1. **Pestaña 1 — Validación Estructural 3D Top-$K$ (`render_p5_structure_3d_tab`):**
   - Seleccionar los candidatos Top-$K$ (preselecciona por defecto los 3 mejores por `conservative_desirability` / `desirability_score` y `hc50_um`).
   - Elegir el motor de plegamiento: `ESMFold Local GPU/CPU` (si `HAS_LOCAL_ESMFOLD`), `ESMFold API Remota`, `Hélice Alfa Idealizada 3D` o `Importar PDB Externo` (subiendo `.pdb`/`.ent` de `PEP-FOLD4` / `AlphaFold3` / `ColabFold`).
   - Elegir esquema de color (`Hidrofobicidad (Caras)` o `Confianza pLDDT`) y pulsar **🧬 Ejecutar Validación Estructural 3D**.
   - Revisar la tabla comparativa, métricas (`3D-HM`, `Hélice α 3D %`, `Rg`, `d_EE`, `pLDDT Medio`), visores `py3Dmol` + `Plotly 3D` (flecha naranja = vector `3D-HM`) y descargar el `.pdb` si se requiere análisis externo.
2. **Pestaña 2 — Priorización Active Learning (`_render_p5_al_prioritization`):**
   - Seleccionar política (`Balanceado` $0.62/0.38$, `Explotación Segura` $0.85/0.15$ o `Exploración Informativa` $0.30/0.70$), tamaño de lote $K$ (`1–20`) e ID de ronda DBTL (defecto `DBTL-R1`).
   - Pulsar **🧪 Priorizar Lote de Síntesis (MaxMin Diverso)** para generar la tabla rankeada y el gráfico Explotación LCB vs. Incertidumbre Conformal (coloreado por `AD`).
   - Descargar la plantilla lista para laboratorio en **Formato Largo Multi-Blanco** (`wetlab_multitarget_<batch>.csv`) o **Formato Resumen** (`wetlab_summary_<batch>.csv`).
3. **Pestaña 2 — Ingesta *Wet-Lab* y Recalibración (`_render_p5_wetlab_ingest`):**
   - Pegar el CSV o subir un archivo `.csv`/`.tsv` con resultados (`MIC`, `IC50_TUMOR`, `CC50_HEALTHY` en `PBMCs`/células sanas, `HC50` en `hRBC`), definir etiqueta de lote por defecto y mantener marcado `Recalibrar Suite PLM + Conformal 90% inmediatamente tras ingestar`.
   - Pulsar **📥 Ingestar Ensayos Wet-Lab en Bóveda**. El sistema registra filas en `data/wetlab_assays.duckdb`, consolida hacia `PeptideVaultDB`, recalibra el modelo conformal, actualiza el pool (`is_experimental_ref=True`) y expone la bitácora auditable en el desplegable inferior.
4. **Pestaña 2 — Optimización Bayesiana de Blancos (`_render_p5_optuna_bo`):**
   - Ajustar el número de evaluaciones (`30–150`, defecto `60`) y pulsar **🎯 Sugerir Blancos Biofísicos Pareto (Siguiente Ronda DBTL)**.
   - Elegir una propuesta `BO-##` y pulsar **🚀 Enviar Blanco Bayesiano al Motor B (Panel 4)** (y opcionalmente **🧬 Abrir Panel 4 (Motor B)**) para iniciar la siguiente generación evolutiva.

### 7.3 Errores frecuentes y acciones correctivas

| Síntoma / Mensaje en UI | Causa técnica probable | Acción correctiva recomendada |
| :--- | :--- | :--- |
| *"Modelo Geométrico Idealizado (`Idealized_AlphaHelix_3D_Fallback`)"* al pedir `auto` o `esmfold_local` | Sin acceso de red a `api.esmatlas.com`, caché vacía, o falta de pesos/GPU local para `facebook/esmfold_v1`. | Verificar conectividad o pesos en `data/models/esmfold_v1_safetensors/`, o generar `.pdb` externamente en `PEP-FOLD4`/`ColabFold` e importarlo con `Importar PDB Externo`. |
| *"Sin Conformal (usar Módulo 2 PLM para mayor precisión)"* en la columna `rationale` de AL | Los péptidos del pool fueron evaluados solo con QSAR heurístico sin ejecutar `ConformalPLMSuite`. | Ir al Módulo 2 y ejecutar la evaluación PLM + Conformal 90% antes de priorizar el lote de síntesis. |
| *"No se pudieron parsear filas válidas del CSV"* al ingestar *wet-lab* | Secuencias con $< 5$ residuos canónicos, columna de secuencia ausente o valores numéricos vacíos/inválidos en formato largo. | Usar las plantillas descargadas del propio Panel 5 respetando columnas (`raw_sequence`, `assay_type`, `value`, `unit`). |
| No aparecen sugerencias tras pulsar `🎯 Sugerir Blancos Biofísicos Pareto` | Menos de $8$ registros experimentales totales en `PeptideVaultDB`. | Sincronizar bases de datos públicas en el Módulo 3 o ingestar al menos $8$ péptidos experimentales antes de lanzar `Optuna BO`. |

---

## 8. Interrelación con los demás módulos

| Dirección | Módulo enlazado | Contrato / artefacto exacto | Propósito en el ciclo DBTL |
| :--- | :--- | :--- | :--- |
| **Upstream** | [Panel 0 — Ingesta y Química](00_panel0_ingesta_quimica.md) | `parse_modified_sequence_string`, `load_monomer_dictionary`, `PeptideRecord.chem_info` | Resuelve la masa molecular exacta (`exact_mw_atomic` / `mw`) para convertir concentraciones experimentales $\mu\text{g}/\text{mL} \rightarrow \mu\text{M}$ y preservar `modification_signature` en ensayos *wet-lab*. |
| **Upstream** | [Módulo 1 — Descriptores y Desarrollabilidad](01_modulo1_descriptores_desarrollabilidad.md) | `compute_descriptors`, `EISENBERG_SCALE`, `DevelopabilityReport`, `HelicalVectorResult` (`hydrophobic_moment_3d`, `helix_content_3d_pct`, `mean_plddt_3d`, `structure_3d_backend`, `structure_3d_is_fallback`) | Provee la escala de Eisenberg para `3D-HM`, aporta penalizaciones de desarrollabilidad a `Exploit` en Active Learning y recibe de vuelta los descriptores 3D sincronizados en `record.helical`. |
| **Bidireccional** | [Módulo 2 — Predicción Funcional Calibrada](02_modulo2_prediccion_funcional_plm_conformal.md) | `FunctionalPrediction` (intervalos conformales `90%`, `ad_status`, `epistemic_disagreement`, `conservative_desirability`), `get_or_train_conformal_suite`, `evaluate_pool_with_plm_conformal`, `apply_viability_filters_to_pool`, `PLMEmbeddingEngine.embed_sequences` | Alimenta la explotación e incertidumbre de Active Learning y la distancia MaxMin en `ESM-2`; tras ingestar datos *wet-lab*, el Panel 5 dispara el reentrenamiento de la suite conformal y actualiza `peptide_pool`. |
| **Bidireccional** | [Módulo 3 — Bóveda, Topología y MSA](03_modulo3_boveda_topologia_msa.md) | `PeptideVaultDB` (`upsert_entries`, `count_entries`), `compute_entry_m1_descriptors`, `_safe_float`, `vault_version` | Almacena de forma persistente los registros experimentales consolidados (`WetLab_<batch>`) e incrementa `vault_version`, sirviendo de fuente de entrenamiento para `Optuna BO` y futuras búsquedas `k-NN`/UMAP. |
| **Downstream** | [Panel 4 — Mutagénesis y Vanguard MOEA](04_panel4_mutagenesis_vanguard_moea.md) | `BayesianTargetSuggestion.target_descriptors` vía `set_infill_target_point` (`st.session_state["infill_target_point"]`) | Fija las coordenadas objetivo $(X^*, Y^*)$ en el Motor B del Panel 4 para orientar la generación evolutiva `Gen_N+1` hacia regiones biofísicas prometedoras. |
| **Upstream / Par** | [Panel 6 — Autopilot DBTL y Calibración](06_panel6_autopilot_dbtl_calibracion.md) | `rank_candidates_active_learning`, `parse_wetlab_assay_csv`, `ingest_wetlab_results_to_vault`, `WetLabAssayLog`, `apply_wetlab_evidence_to_pool` | El orquestador de campañas autónomas reutiliza directamente la lógica de adquisición MaxMin y el pipeline de ingesta/consolidación *wet-lab* del Panel 5. |
| **Transversal** | [Infraestructura Transversal, Sesiones, Reportes y UI](07_infraestructura_sesiones_reportes_storage.md) | `AppSessionState` (`p5_structure_3d_reports`, `p5_al_candidates`, `p5_al_sig`, `p5_bo_result`), `src/storage/migrations.py`, `invalidate_derived_caches` | Gestiona las migraciones DuckDB v1/v2 de `wetlab_assays.duckdb`, mantiene los reportes 3D en sesión durante reinyecciones y expone métricas 3D y *wet-lab* al exportador global PDF/ZIP/HTML. |

**Efectos en cascada ante cambios de parámetros:** activar un nuevo lote de validación 3D actualiza `record.helical` y modifica inmediatamente el término `struct_mult` dentro de `_score_single_al_candidate` en Active Learning; ingestar un CSV *wet-lab* incrementa `ctx.state.vault_version`, invalida el caché de tabla de la bóveda (`load_vault_df_cached`), dispara el reentrenamiento de `ConformalPLMSuite` (si está activo), sobreescribe métricas experimentales reales en `peptide_pool` conservando `prediction_snapshot_pre_wetlab` e invalida los resultados cacheados de M3/P4; finalmente, enviar un blanco `BO-##` incrementa `infill_target_version` para refrescar automáticamente los controles $(X^*, Y^*)$ en el Panel 4.

---
[← Anterior: Panel 4](04_panel4_mutagenesis_vanguard_moea.md) | [Índice de Referencia](README.md) | [Siguiente: Panel 6 →](06_panel6_autopilot_dbtl_calibracion.md)
