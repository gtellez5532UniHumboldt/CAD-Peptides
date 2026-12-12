# Informe de Referencia Técnica — Módulo 2: Predicción Funcional Calibrada (PLM + Conformal Prediction), Vida Media y Selectividad

El **Módulo 2** resuelve la evaluación funcional multiobjetivo de candidatos peptídicos antimicrobianos (AMP) y anticancerígenos (ACP) estimando simultáneamente potencia antitumoral (`acp_score`, $\text{IC}_{50}$), espectro antimicrobiano (`amp_ensemble_prob`, actividad por cepa y $\text{MIC}$), riesgo toxicológico y hemolítico (`toxicity_prob`, `hemolysis_prob`, $\text{HC}_{50}$), vida media proteolítica sérica ($t_{1/2}$ de Cavaco), intervalos de confianza libres de distribución mediante *Split Conformal Prediction* ($1 - \alpha = 90\%$) y pertenencia al Dominio de Aplicabilidad (`AD`). Dentro del ciclo **Design–Build–Test–Learn (DBTL)** de **CAD-Peptides**, este módulo actúa como compuerta cuantitativa entre la caracterización biofísica del **Módulo 1** y la optimización evolutiva del **Panel 4**, aportando tanto las restricciones de factibilidad y la deseabilidad conservadora ($D_{\text{cons}}$) para la selección de variantes como la recalibración epistémica tras la validación experimental del **Panel 5** y el **Panel 6**.

| Campo | Detalle |
| :--- | :--- |
| **Módulos / archivos fuente** | [`src/embeddings_plm.py`](../src/embeddings_plm.py), [`src/ml_predictors_mod2.py`](../src/ml_predictors_mod2.py), [`src/acp_mtl_predictor.py`](../src/acp_mtl_predictor.py), [`src/acp_benchmarks.py`](../src/acp_benchmarks.py), [`src/functional_mod2.py`](../src/functional_mod2.py), [`src/functional/connectors.py`](../src/functional/connectors.py), [`src/functional/fusion.py`](../src/functional/fusion.py), [`src/functional/plots.py`](../src/functional/plots.py), [`src/external_predictors.py`](../src/external_predictors.py), [`src/predictor_runners/`](../src/predictor_runners/) (`_common.py`, `run_hemopi2.py`, `run_pyampa.py`, `run_toxinpred3.py`) |
| **Interfaz UI / CLI** | [`ui/pages/m2_functional.py`](../ui/pages/m2_functional.py), [`ui/sections/m2_controls.py`](../ui/sections/m2_controls.py), [`ui/sections/m2_charts.py`](../ui/sections/m2_charts.py); reentrenamiento CLI vía [`scripts/update_peptide_vault.py`](../scripts/update_peptide_vault.py) |
| **Entradas principales** | `PeptideRecord` (`canonical_sequence`, `chem_info.smiles`, `descriptors`, `helical`, `developability`), `PeptideVaultDB`, benchmarks `mACPpred 2.0` / `AntiCP 2.0` (`data/benchmarks/`), `FilterConfig` y `FamilyCalibrator` opcional |
| **Salidas principales** | `FunctionalPrediction` enriquecido en `peptide_pool`, `ConformalPredictionResult`, suite serializada `data/models/plm_conformal_suite.joblib` (SHA-256), caché `data/cache/esm2_cache.duckdb`, tablas semáforo y gráficos `Plotly` |
| **Dependencias opcionales y fallback** | `torch` + `transformers` (`ESM-2 8M`/`650M`) con respaldo `_fallback_deterministic_embedding` (320d); `rdkit` (`rdFingerprintGenerator`) con respaldo nulo; `lightgbm` con respaldo `LogisticRegression`/`Ridge`; `duckdb` con respaldo en RAM; sidecars `.predictors/` y CLIs (`anticp2`, `toxinpred3`) con respaldo QSAR local regulado |

---

## 1. Definiciones básicas

### 1.1 Glosario técnico

| Término | Definición técnica | Unidad / Rango |
| :--- | :--- | :--- |
| **Embedding PLM (`ESM-2`)** | Representación contextual densa extraída mediante *mean pooling* sobre la última capa oculta de `facebook/esm2_t6_8M_UR50D` (excluyendo tokens `<cls>` y `<eos>`), normalizada en norma $L_2$. | Vector $\mathbb{R}^{320}$, $\|e\|_2 = 1$ |
| **Fingerprint ECFP6 quiral** | Huella molecular atómica de conteo Morgan (`radius=3`, `includeChirality=True`) escalada con $\ln(1 + c)$ sobre el grafo `SMILES` real para distinguir D-aminoácidos, residuos no naturales (NNAAs) y modificaciones terminales. | Vector $\mathbb{R}^{128}$ (`log1p`) |
| **Clúster de identidad ($\le 40\%$)** | Agrupamiento voraz tipo CD-HIT que impide que secuencias homólogas con identidad global $\ge 40\%$ coexistan entre los conjuntos de entrenamiento y calibración conformal. | Identidad $[0, 100]\%$ |
| **Split Conformal Prediction** | Método de cuantificación de incertidumbre libre de distribución que calibra un cuantil de muestra finita $q_{1-\alpha}$ sobre residuos de un conjunto independiente para garantizar cobertura marginal $\ge 1 - \alpha$. | IC $90\%$ ($\alpha = 0.10$) |
| **Dominio de Aplicabilidad (`AD`)** | Clasificación de novedad química basada en la distancia coseno media a los $k$ vecinos más cercanos en el espacio normalizado `[ESM-2 | 0.35 * ECFP6]` respecto al conjunto de entrenamiento. | `In-Domain`, `Borderline`, `Out-of-Domain` |
| **Vida media de Cavaco ($t_{1/2}$)** | Estimación analítica de la estabilidad proteolítica en suero basada en composición apolar, presencia de Trp/Tyr y punto isoeléctrico, ajustada por bloqueos terminales, D-aa y NNAAs. | Minutos ($\text{min}$) |
| **Índice de Selectividad ($\text{SI}$)** | Cociente entre la concentración hemolítica $\text{HC}_{50}$ predicha frente a eritrocitos y la potencia efectiva estimada ($\text{MIC}$ o $\text{IC}_{50}$) según el modo de direccionamiento. | Adimensional ($\ge 0$) |
| **Deseabilidad ($D$ y $D_{\text{cons}}$)** | Media geométrica ponderada de Derringer y Suich sobre 5 objetivos terapéuticos. $D_{\text{cons}}$ evalúa las cotas pesimistas del intervalo conformal al $90\%$ penalizadas por el estado de `AD`. | $[0, 1]$ |
| **Guardia *anti-reward-hacking*** | Penalización biofísica determinista en $[0, 0.60]$ que degrada puntuaciones de secuencias extremas inviables (p. ej., homopolímeros de Arg, baja anfipaticidad o agregación severa). | $[0, 0.60]$ |
| **Desacuerdo epistémico** | Desviación estándar agregada entre canales predictivos independientes (modelos publicados locales y suite PLM) que cuantifica la divergencia entre arquitecturas para priorizar *Active Learning*. | $[0, \approx 0.5]$ |
| **Banderas de brecha química** | Lista diagnóstica (`chemistry_gap_flags`) que advierte explícitamente qué modificaciones (`Ac-`, `-NH2`, D-aa, NNAAs) no son modeladas de forma nativa por predictores L-canónicos basados únicamente en texto FASTA. | Lista textual |

### 1.2 Entidades de datos clave y contratos

Las interfaces de transferencia entre capas se definen mediante `dataclasses` tipadas en [`src/models.py`](../src/models.py) y [`src/ml_predictors_mod2.py`](../src/ml_predictors_mod2.py):

1. **`ConformalPredictionResult` (`src/ml_predictors_mod2.py`):** encapsula la salida cruda por secuencia de `ConformalPLMPredictorSuite.predict_batch`, incluyendo estimaciones puntuales (`acp_prob`, `amp_prob`, `tox_prob`, `hc50_um`), cotas conformales (`acp_ci_low`, `acp_ci_high`, `amp_ci_low`, `amp_ci_high`, `tox_ci_high`, `hc50_ci_low`, `hc50_ci_high`), métricas de dominio (`ad_distance`, `ad_status`, `conformal_alpha=0.10`) y metadatos de trazabilidad (`embedding_backend`, `model_summary`).
2. **`FunctionalPrediction` (`src/models.py`):** estructura maestra asociada a cada `PeptideRecord.functional`. Almacena los 5 canales ACP (`anticp2_prob`, `mlacp2_prob`, `xdeep_acpep_prob`, `acp_bc_prob`, `ennaact_prob`, `tissue_ic50_um`), los 5 canales AMP (`amp_probability`, `macrel_amp_prob`, `ampeppy_prob`, `campr4_prob`, `dbaasp_pga_prob`, `cpp_probability`, `strain_activities`), seguridad y estabilidad (`toxicity_prob`, `hemolysis_prob`, `tox_hemo_sum`, `hc50_um`, `half_life_min`, `estimated_mic_um`, `estimated_ic50_um`, `selectivity_index`), síntesis multiobjetivo (`desirability_score`, `conservative_desirability`, `passes_exclusion_filters`, `filter_reasons`), trazabilidad multifidelidad (`channel_predictions`, `connector_backends`, `prediction_source`, `is_heuristic_fallback`, `epistemic_disagreement`, `chemistry_gap_flags`) y calibración familiar (`calibrated_by_family_id`, `family_calibration_deltas`).
3. **`FilterConfig` (`src/models.py`):** define las reglas de exclusión activas y el modo de direccionamiento (`targeting_mode` $\in \{\text{MIXED\_DUAL}, \text{AMP\_FOCUSED}, \text{ACP\_FOCUSED}\}$), con umbrales por defecto `min_acp_score = 2.5`, `min_amp_prob = 0.75`, `max_tox_hemo_sum = 0.7`, `min_hc50_um = 120.0` y `exclude_out_of_domain = True`.

---

## 2. Detalle metodológico

### 2.1 Flujo operativo y arquitectura multifidelidad

El Módulo 2 opera con una arquitectura desacoplada en tres capas de fidelidad que convergen en `fuse_functional_predictions`: (a) la suite supervisada local `ConformalPLMPredictorSuite` entrenada sobre `PeptideVaultDB` y benchmarks curados; (b) predictores publicados reales ejecutados por lotes en entornos *sidecar* aislados o PyTorch nativo (`MTL-Peptide`); y (c) canales QSAR locales deterministas con guardia *anti-reward-hacking* como respaldo continuo sin fallos.

```mermaid
flowchart TD
    IN["PeptideRecord (Secuencia canonica, SMILES, Descriptores M1)"] --> ARH["Guardia Anti-Reward-Hacking + Vida Media Cavaco"]
    IN --> PLM["Suite PLM + Conformal (ESM-2 320d + ECFP6 128d + PhysChem 12d)"]
    IN --> EXT["Runners Publicados (MTL-Peptide 650M, Macrel, amPEPpy, PyAMPA, ToxinPred3, HemoPI2, AntiCP2)"]
    IN --> QSAR["Canales QSAR Locales de Respaldo (5x ACP + 5x AMP + Tox + Hemo)"]

    DB["PeptideVaultDB + Benchmarks mACPpred2 / AntiCP2"] --> CLUST["Clustering <= 40% Identidad + Split Disjunto"]
    CLUST --> PLM

    PLM --> FUSE["fuse_functional_predictions (Consenso, CIs Conformales y Calibracion Familiar)"]
    EXT --> FUSE
    QSAR --> FUSE
    ARH --> FUSE

    FUSE --> DS["Derringer-Suich (D y D_cons) + Indice de Selectividad (SI)"]
    DS --> GATE["Filtros de Viabilidad + Bloqueo Out-of-Domain (AD)"]
    GATE --> OUT["FunctionalPrediction en peptide_pool (Decision Advisor, Panel 4 y Panel 5)"]
```

### 2.2 Representación híbrida PLM + quimioinformática

La función `extract_hybrid_feature_matrix` ([`src/embeddings_plm.py`](../src/embeddings_plm.py)) y la clase `ConformalPLMPredictorSuite` ([`src/ml_predictors_mod2.py`](../src/ml_predictors_mod2.py)) construyen un vector híbrido de **460 dimensiones** concatenando tres bloques complementarios:

1. **Embeddings contextuales `ESM-2` (320 dimensiones):** `PLMEmbeddingEngine` carga perezosamente `facebook/esm2_t6_8M_UR50D` (`max_length=128`, `batch_size=32`) verificando compatibilidad CUDA mediante `detect_safe_torch_device` (sonda mínima de kernel para evitar fallos en arquitecturas antiguas como Pascal `sm_61` o fallback a CPU). Para cada secuencia, extrae los estados ocultos finales $\mathbf{H} \in \mathbb{R}^{T \times 320}$, excluye los tokens especiales `<cls>` (índice $0$) y `<eos>` (índice $T-1$), calcula la media por residuo y normaliza en norma $L_2$:
   $$\mathbf{e}_{\text{ESM}}(s) = \frac{\bar{\mathbf{h}}(s)}{\|\bar{\mathbf{h}}(s)\|_2}, \qquad \bar{\mathbf{h}}(s) = \frac{1}{L}\sum_{t=1}^{L} \mathbf{H}_{t,:}$$
   Los vectores y los perfiles *zero-shot* MLM se persisten en `data/cache/esm2_cache.duckdb` (tablas `esm2_embeddings` y `esm2_zero_shot`). Si `torch` o `transformers` no están disponibles, `_fallback_deterministic_embedding` genera un vector $L_2$-normalizado de 320 dimensiones combinando frecuencias de los 20 aminoácidos estándar (posiciones $0\dots 19$) y una proyección modular determinista de dipéptidos `(i1 * 20 + i2) % 300` (posiciones $20\dots 319$).
2. **Fingerprints atómicos `RDKit` Morgan / ECFP6 (128 dimensiones):** `compute_rdkit_morgan_fingerprint` utiliza `rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=128, includeChirality=True)` sobre el `SMILES` molecular completo y aplica compresión logarítmica sobre el vector de conteos $\mathbf{c}$:
   $$\mathbf{f}_{\text{ECFP6}}(\text{SMILES}) = \ln\!\left(1 + \mathbf{c}\right)$$
   El uso de conteos, radio $3$ y quiralidad permite distinguir cambios sutiles en cadenas laterales (p. ej. `[Orn]` frente a `K` en secuencias ricas en lisina), modificaciones terminales (`Ac-`, `-NH2`) y centros quirales D/L.
3. **Vector biofísico compacto (12 dimensiones):** `build_physchem_feature_vector` extrae `[length, mw, net_charge_ph7_4, delta_charge_tumor_blood, charge_density, mu_h, mu_h_global, hydrophobic_ratio, aliphatic_index, boman_index, gravy, helix_propensity_pct]`.

En `_fit_transform_features`, el bloque de 448 dimensiones `[ESM-2 | ECFP6]` se estandariza con `StandardScaler` y se comprime mediante `PCA` adaptativa con $n_{\text{comp}} = \min\!\left(24\text{ si } n_{\text{train}} < 200 \text{ else } 48,\; \max(4, n_{\text{train}} - 4),\; 448\right)$, concatenándose luego con el bloque biofísico de 12 dimensiones estandarizado de forma independiente.

### 2.3 Partición libre de fuga por clústeres ($\le 40\%$), entrenamiento y Split Conformal Prediction

Para evitar fuga de datos entre secuencias homólogas durante el entrenamiento y la calibración conformal, `cluster_sequences_by_identity` ejecuta un agrupamiento voraz estilo CD-HIT con umbral por defecto $\tau_{\text{id}} = 40.0\%$:

1. Ordena las secuencias por longitud descendente y mantiene una matriz de frecuencias 1-mer de los representantes.
2. Aplica dos filtros exactos de cota superior sin falsos negativos antes del alineamiento global: (a) cota 1-mer $\frac{100 \sum_{a=1}^{20}\min(c_{1,a}, c_{2,a})}{\max(L_1, L_2)} \ge \tau_{\text{id}}$; y (b) cota *bit-parallel* de subsecuencia común más larga (LCS de Allison–Dix en $O(L_2)$) $\frac{100 \cdot \text{LCS}(s_1, s_2)}{\max(L_1, L_2)} \ge \tau_{\text{id}}$.
3. Solo los pares que superan ambas cotas se verifican mediante alineamiento global exacto Needleman–Wunsch (`compute_pairwise_identity_pct`).

La función `split_clusters_train_calibration` asigna clústeres completos de forma disjunta (`cal_fraction = 0.28`, `random_seed = 42`, mínimo $2$ clústeres de calibración), asegurando además que cada cabeza binaria disponga de ambas clases en `train_idx`. En `_build_training_rows`, cuando la bóveda contiene al menos $25$ valores experimentales reales de $\text{HC}_{50}$ (`strict_vault_masking`), las cabezas no anotadas (p. ej., registros `APD3`/`DRAMP` sin $\text{IC}_{50}$ ni etiqueta ACP) se enmascaran como `None` en lugar de asumirse negativas; además, se incorporan `18` controles negativos fisiológicos curados (`CURATED_NEGATIVE_CONTROLS`), se pondera cualquier registro procedente de laboratorio (`source_db` con prefijo `wetlab`) con `wetlab_sample_weight = 5.0` y se acotan las muestras FASTA puras y benchmarks a un máximo combinado (`5200` / `5800` filas).

Las arquitecturas supervisadas se adaptan al tamaño muestral efectivo por cabeza:
- **Clasificación binaria (`ACP`, `AMP`, `Tox`):** `LogisticRegression(C=0.6, max_iter=1000, class_weight="balanced")` cuando $n_{\text{train}} < 160$ o `lightgbm` no está disponible; `LGBMClassifier(n_estimators=120, max_depth=4, num_leaves=12, lr=0.05)` si $160 \le n_{\text{train}} < 500$; y `LGBMClassifier(n_estimators=220, max_depth=6, num_leaves=24, lr=0.05)` si $n_{\text{train}} \ge 500$.
- **Regresión cuantitativa (`HC50`):** entrena sobre el objetivo transformado $y_{\log} = \ln(1 + \text{clip}(\text{HC}_{50}, 1.0, 500.0))$ un modelo `Ridge(alpha=5.0)` promediado $0.50 / 0.50$ con `LGBMRegressor(n_estimators=80, max_depth=3, num_leaves=8, lr=0.05)` cuando $n_{\text{train\_hc50}} \ge 35$.

Sobre el conjunto de calibración disjunto $I_{\text{cal}}$ de tamaño $n_{\text{cal}}$, se calcula el cuantil exacto de *Split Conformal Prediction* de muestra finita ($\alpha = 0.10$, cobertura objetivo $90\%$) [2], [4]:

$$q_{1-\alpha} = \text{Quantile}_{\text{higher}}\!\left(\left\{r_i\right\}_{i \in I_{\text{cal}}},\; \min\!\left(1.0,\; \frac{\lceil (n_{\text{cal}} + 1)(1 - \alpha)\rceil}{n_{\text{cal}}}\right)\right)$$

donde los residuos de no conformidad son $r_i = |y_i - \hat{p}_i|$ para las cabezas binarias (acotando $q \le 0.45$) y $r_i = |y_{\log,i} - \hat{y}_{\log,i}|$ para $\text{HC}_{50}$ (acotando $q_{\log} \le 1.6$). En inferencia, las predicciones se acotan a intervalos $\text{clip}(\hat{p} \pm q \cdot \gamma(x), 0, 1)$ y $\text{expm1}(\hat{y}_{\log} \pm q_{\log} \cdot \gamma(x))$.

### 2.4 Dominio de Aplicabilidad ($k$-NN coseno) y factor de ensanchamiento $\gamma(x)$

`ConformalPLMPredictorSuite` construye el espacio de Dominio de Aplicabilidad normalizando en norma $L_2$ la concatenación ponderada:

$$\mathbf{z}_{\text{AD}}(x) = \frac{[\mathbf{e}_{\text{ESM}}(x) \mid 0.35 \cdot \mathbf{f}_{\text{ECFP6}}(x)]}{\|[\mathbf{e}_{\text{ESM}}(x) \mid 0.35 \cdot \mathbf{f}_{\text{ECFP6}}(x)]\|_2}$$

Durante el ajuste, calcula las distancias coseno *leave-one-out* medias $\bar{d}_{\text{LOO}}$ sobre los $k = \min(5, \max(2, N - 1))$ vecinos más cercanos y calibra dos umbrales empíricos: $\tau_{\text{in}} = \max(0.08,\; P_{80}(\bar{d}_{\text{LOO}}))$ y $\tau_{\text{out}} = \max(\tau_{\text{in}} + 0.05,\; P_{96}(\bar{d}_{\text{LOO}}))$. Para cada péptido evaluado con distancia media $d_{\text{AD}}(x)$, se asigna su estado y el factor multiplicativo $\gamma(x)$ que ensancha los intervalos conformales fuera de dominio:

$$\gamma(x) = \begin{cases} 1.00, & d_{\text{AD}}(x) \le \tau_{\text{in}} \quad (\texttt{In-Domain}) \\ 1.20, & \tau_{\text{in}} < d_{\text{AD}}(x) \le \tau_{\text{out}} \quad (\texttt{Borderline}) \\ \min\!\left(2.20,\; 1.35 + 1.20 \cdot \dfrac{d_{\text{AD}}(x) - \tau_{\text{out}}}{\max(\tau_{\text{out}}, 0.05)}\right), & d_{\text{AD}}(x) > \tau_{\text{out}} \quad (\texttt{Out-of-Domain}) \end{cases}$$

### 2.5 Extractor profundo `MTL-Peptide` (`ESM-2 650M`) y benchmarks curados

El módulo [`src/acp_mtl_predictor.py`](../src/acp_mtl_predictor.py) implementa la arquitectura de `tuankg1028/MTL-Peptide-Classifier` (licencia MIT):
- **Codificador compartido:** `facebook/esm2_t33_650M_UR50D` congelado ($\text{hidden\_dim} = 1280$) combinado con una tabla aprendible `nn.Embedding(33, 1280)` mediante $\mathbf{x} = 0.90\,\mathbf{h}_{\text{ESM650M}} + 0.10\,\mathbf{h}_{\text{base}}$.
- **Extractor paralelo dual:** rama global de 4 capas `nn.TransformerEncoder` ($8$ cabezas, `dim_feedforward = 5120`, `dropout = 0.3`) concatenada con una rama local `Conv1d(1280, 1280, kernel_size=7, padding=3)` seguida de `LayerNorm`, produciendo tensores de $2560$ dimensiones.
- **Cabezas multitarea:** capas `SequenceHead` (`2560 -> 256 -> 128 -> 2` con `ReLU`, `dropout = 0.3` y *masked average pooling*) para 6 tareas (`Anticancer`, `Anticancer_alt`, `Antimicrobial`, `Antibacterial`, `Toxicity`, `AntiMRSA`), sintetizando `acp_prob = 0.5 * p_main + 0.5 * p_alt`.

El módulo [`src/acp_benchmarks.py`](../src/acp_benchmarks.py) gestiona la descarga y separación libre de fuga de los conjuntos curados de **mACPpred 2.0** (`Training.fasta` con $2{,}352$ péptidos; `Independent.fasta` con $3{,}370$ péptidos reservado estrictamente como *holdout* tras eliminar cualquier secuencia presente en entrenamiento) y **AntiCP 2.0** (`pos_train_main`, `neg_train_main` preservado como `is_acp=0, is_amp=1`, `pos_train_alternate` y `neg_train_alternate` como `is_acp=0, is_amp=0`).

### 2.6 Ecuación analítica de vida media proteolítica ($t_{1/2}$ de Cavaco et al.)

La función `compute_cavaco_half_life_detailed` ([`src/functional/connectors.py`](../src/functional/connectors.py)) calcula exactamente el modelo lineal en escala logarítmica de Cavaco et al. [6]:

$$\ln(t_{1/2}) = 2.226 + 0.053 \cdot \text{NP}_{\%} - 1.515 \cdot W_{\text{flag}} + 1.290 \cdot Y_{\text{flag}} - 1.052 \cdot \text{IP}_{\text{flag}}, \qquad t_{1/2,\text{base}} = e^{\ln(t_{1/2})}\;(\text{min})$$

donde $\text{NP}_{\%} = \frac{100}{L}\sum_{i=1}^{L}\mathbb{I}[aa_i \in \{\text{A, C, G, I, L, M, F, P, W, Y, V}\}]$, $W_{\text{flag}} = \mathbb{I}[N_W \ge 1]$, $Y_{\text{flag}} = \mathbb{I}[N_Y \ge 2]$ e $\text{IP}_{\text{flag}} = \mathbb{I}[\text{pI} > 10.0]$.

Sobre el valor base se aplica un factor multiplicativo de estabilización química (`t_half_modified_min`) que acumula:
- Bloqueo N-terminal (`Ac`, `For`, `Myr`): $\times 1.35$.
- Bloqueo C-terminal (`NH2`, `OMe`): $\times 1.25$.
- D-aminoácidos posicionales (`d_count`): $\times \left(1 + 2.5\,\min\!\left(1, \frac{d}{L}\right) + 0.10\,\frac{\min(d, 3)}{3}\right)$ (o $\times 1.35$ cuando solo existe bandera booleana).
- Residuos no naturales bloqueantes de proteasas (`Orn`, `Dab`, `Dap`, `Aib`, `Nle`, `Nva`, `Cha`, `Cit`, `Hyp`): $\times \left(1 + 1.15\,\min\!\left(1, \frac{n_{\text{NNAA}}}{L}\right)\right)$.
- Protección de clivaje verificada en `DevelopabilityReport` (`proteolysis_protection_pct`): $\times \left(1 + 0.25 \cdot \frac{\min(100, \text{prot\_pct})}{100}\right)$.

### 2.7 Índice de Selectividad ($\text{SI}$), Deseabilidad ($D$ / $D_{\text{cons}}$) y fusión multifidelidad

En [`src/functional/fusion.py`](../src/functional/fusion.py), la potencia efectiva se estima a partir de las salidas consolidadas mediante relaciones exponenciales decrecientes:

$$\text{MIC}_{\text{est}} = \text{clip}\!\left(220.0\,e^{-4.15\,\text{AMP}_{\text{eff}}},\; 1.5,\; 256.0\right)\;\mu\text{M}, \qquad \text{IC}_{50,\text{est}} = \text{clip}\!\left(190.0\,e^{-3.65\,(\text{ACP}_{\text{score}} / 3.0)},\; 2.0,\; 256.0\right)\;\mu\text{M}$$

Seleccionando $\text{Potencia}_{\text{eff}} = \text{MIC}_{\text{est}}$ en `AMP_FOCUSED`, $\text{IC}_{50,\text{est}}$ en `ACP_FOCUSED` y $\min(\text{MIC}_{\text{est}}, \text{IC}_{50,\text{est}})$ en `MIXED_DUAL`, el Índice de Selectividad resulta:

$$\text{SI} = \frac{\text{HC}_{50,\text{predicha}}}{\max(0.5,\; \text{Potencia}_{\text{eff}})}$$

La **Deseabilidad Geométrica Ponderada de Derringer y Suich** ($D \in [0, 1]$) [7] agrega cinco deseabilidades individuales $d_j \in [0.02, 1.0]$:

$$D = \exp\!\left(\frac{\sum_{j=1}^{5} w_j \ln(d_j)}{\sum_{j=1}^{5} w_j}\right)$$

con funciones rampa $d_{\max}(y; L, T, s) = \text{clip}\!\left(\left(\frac{y - L}{T - L}\right)^s, 0.02, 1.0\right)$ y $d_{\min}(y; T, U, s) = \text{clip}\!\left(\left(\frac{U - y}{U - T}\right)^s, 0.02, 1.0\right)$. Su variante **Conservadora Conformal ($D_{\text{cons}}$)** sustituye cada argumento por su cota pesimista al $90\%$ (`acp_ci_low`, `amp_ci_low`, `hc50_ci_low` y `tox_ci_high + hemo_ucb`, donde `hemo_ucb` escala desde `hemopi2_hemo` o desde $44 / (\text{hc50}_{\text{low}} + 15) + 0.2 \cdot \text{ar\_pen}$) y aplica un factor multiplicativo de riesgo por Dominio de Aplicabilidad: $\times 1.0$ (`In-Domain`), $\times 0.88$ (`Borderline`) y $\times 0.65$ (`Out-of-Domain`).

La función `fuse_functional_predictions` consolida los canales registrados en `channel_predictions` respetando una jerarquía explícita de fidelidad:
1. **AMP:** promedio de modelos locales publicados (`macrel_amp`, `ampeppy_amp`, `pyampa_amp`) $\rightarrow$ `plm_amp` $\rightarrow$ respaldo QSAR.
2. **ACP:** promedio de `anticp2_acp` y `mtl_acp` (`acp_score = clip(acp_ensemble_prob * 3.01, 0.15, 3.00)`) $\rightarrow$ `plm_acp` $\rightarrow$ respaldo QSAR.
3. **Toxicidad y Hemólisis:** promedio de `toxinpred3_tox`, `pyampa_tox` y `mtl_tox` $\rightarrow$ `plm_tox`; para $\text{HC}_{50}$ prioriza `hemopi2_hc50` sobre `plm_hc50`, y para hemólisis prioriza `hemopi2_hemo` $\rightarrow$ `macrel_hemo` $\rightarrow$ inversión analítica `44.0 / (hc50 + 15.0) + 0.2 * ar_pen`.
4. **Recentrado conformal y calibración familiar:** `_recenter_conformal_bounds` conserva las semiamplitudes y razones conformales calibradas al actualizar la media puntual con modelos publicados, y si existe un `FamilyCalibrator` ajustado aplica sus desplazamientos por familia (`family_calibration_deltas`).

---

## 3. Detalle de las características y funcionalidades

### 3.1 Catálogo de conectores predictivos y runners sidecar

| Conector / Herramienta | Arquitectura y fuente | Modo de ejecución en CAD-Peptides | Entorno / Salida principal |
| :--- | :--- | :--- | :--- |
| **Suite PLM + Conformal** | `ESM-2 8M` + `ECFP6` + `PhysChem` + `LightGBM`/`Linear` | Nativo en `.venv` (GPU/CPU) con caché DuckDB y `joblib` SHA-256 | `acp_prob`, `amp_prob`, `tox_prob`, `hc50_um` + IC $90\%$ + `AD` |
| **MTL-Peptide** [1] | `ESM-2 650M` congelado + `Transformer` 4L + `Conv1d` | Nativo PyTorch (`src/acp_mtl_predictor.py`), descarga bajo demanda desde HF | `acp_main_prob`, `acp_alt_prob`, `amp_prob`, `antibacterial_prob`, `tox_prob` |
| **AntiCP 2.0** [13] | *Extra-Trees* sobre AAC/DPC + motivos `MERCI` | CLI en `PATH` (`anticp2 -m 1 -d 2`) en lote FASTA; si ausente, QSAR local | `anticp2_prob` y escaneo de motivos `MERCI_ACP` / `MERCI_NON_ACP` |
| **PyAMPA** [19] | 5 modelos *Random Forest* 2-mers + regresión $\text{MIC}$ | Runner `run_pyampa.py` en sidecar `.predictors/sk122` (`sklearn 1.2.2`) | `amp_prob`, `cpp_prob`, `hemo_prob`, `tox_prob`, `strain_mic` (11 cepas) |
| **Macrel 1.6.1** [16] | *Random Forest* ONNX sobre 22 descriptores (baja tasa FP) | Subproceso `macrel peptides` en `.predictors/macrel` | `amp_prob`, `hemo_prob` |
| **amPEPpy 1.1.0** | *Random Forest* sobre descriptores CTD (`amPEP.model`) | Subproceso `ampep predict` en `.predictors/sk131` (`sklearn 1.3.1`) | `ampeppy_prob` |
| **ToxinPred 3.0** [14] | *Extra-Trees* sobre AAC/DPC | Runner `run_toxinpred3.py` en `.predictors/sk122` o CLI `toxinpred3` en `PATH` | `tox_prob` |
| **HemoPI 2.0** [15] | Clasificación RF + Regresión $\text{HC}_{50} = \exp(-\hat{y})$ (trunca a 40 aa) | Runner `run_hemopi2.py` en `.predictors/sk131` (`sklearn 1.3.1`) | `hemo_prob`, `hc50_um` |
| **MLACP 2.0 / xDeep-AcPEP / ACP-BC / ENNAACT / CAMPr4 / DBAASP-PGA** | Herramientas web/legacy sin CLI instalable (`has_external_adapter=False`) | Canales QSAR locales parametrizados con guardia *anti-reward-hacking* | `mlacp2_prob`, `xdeep_acpep_prob`, `tissue_ic50_um` (6 tejidos), `acp_bc_prob`, `ennaact_prob`, `campr4_prob`, `dbaasp_pga_prob` |

### 3.2 Parámetros configurables, perfiles de deseabilidad y reglas de exclusión

Los perfiles de ponderación de `TARGETING_PROFILES` y los parámetros de las rampas de Derringer–Suich implementados en `src/functional/fusion.py` son:

| Objetivo ($j$) | Dirección | `MIXED_DUAL` | `AMP_FOCUSED` | `ACP_FOCUSED` | Límites ($L \rightarrow T$ o $T \rightarrow U$) y exponente $s$ |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. `acp` (`acp_score`)** | Maximizar | `0.25` | `0.05` | `0.38` | $L = 1.80,\; T = 2.85,\; s = 1.2$ |
| **2. `amp` (`amp_ensemble_prob`)** | Maximizar | `0.25` | `0.35` | `0.05` | $L = 0.50,\; T = 0.95,\; s = 1.0$ |
| **3. `safety_tox_hemo` (`tox_hemo_sum`)** | Minimizar | `0.20` | `0.25` | `0.25` | $T = 0.20,\; U = 0.85,\; s = 1.2$ |
| **4. `hc50` (`hc50_um`)** | Maximizar | `0.20` | `0.25` | `0.25` | $L = 80.0,\; T = 280.0\;\mu\text{M},\; s = 1.0$ |
| **5. `half_life` (`half_life_min`)** | Maximizar | `0.10` | `0.10` | `0.07` | $L = 5.0,\; T = 40.0\text{ min},\; s = 0.8$ |

Reglas de exclusión en `FilterConfig` (valores por defecto):
1. **Potencia anticancerígena (`acp_score`):** debe cumplir `acp_score > 2.5` (rango UI `1.0–2.95`, paso `0.05`; desactivada en modo `AMP_FOCUSED`).
2. **Potencia antimicrobiana (`amp_ensemble_prob`):** debe cumplir `amp_ensemble_prob > 0.75` (rango UI `0.40–0.95`, paso `0.05`; desactivada en modo `ACP_FOCUSED`).
3. **Riesgo toxicológico-hemolítico (`tox_hemo_sum`):** debe cumplir `tox_hemo_sum < 0.7` (rango UI `0.20–1.50`, paso `0.05`).
4. **Seguridad eritrocitaria (`hc50_um`):** debe cumplir `hc50_um > 120.0` $\mu\text{M}$ (rango UI `40.0–250.0`, paso `5.0`).
5. **Guardia de Dominio de Aplicabilidad (`exclude_out_of_domain = True`):** bloquea la etiqueta `VIABLE` para cualquier candidato clasificado como `Out-of-Domain`.

### 3.3 Restricciones de guardia, visualizaciones e integración DBTL

- **Guardia *anti-reward-hacking* (`_compute_anti_reward_hack_penalty`):** suma penalizaciones acumulativas hasta un techo de `0.60` cuando `hydrophobic_ratio < 0.22` o `> 0.65`, `mu_h < 0.22`, `charge_density > 0.45`, `net_charge_ph7_4 > 11.5`, fracción de arginina $> 0.35$, `max_aggregation_window > 1.05` o `solubility_score < 0.28`, impidiendo que los optimizadores evolutivos exploten secuencias degeneradas.
- **Visualizaciones interactivas (`src/functional/plots.py` y `ui/sections/m2_charts.py`):**
  - *Tabla semáforo multi-vista:* cuatro vistas (`Decisional`, `Conformal + AD`, `5x ACP + 5x AMP`, `Completa`) ordenadas por viabilidad, deseabilidad $D$ e índice $\text{SI}$, con columna `advisor_suggestion` generada por `suggest_next_best_action`.
  - *Barras de consenso redundante:* `plot_redundant_predictors_comparison` para los 5 canales ACP y los 5 canales AMP.
  - *Cuadrantes de viabilidad:* `plot_viability_quadrants` (`HC50` vs. `acp_score` o `amp_ensemble_prob`) con sombreado de zona viable y selección sincronizada con el pool.
  - *Radar multiobjetivo:* `plot_multiobjective_radar` sobre los 8 mejores candidatos en 6 ejes normalizados.
  - *Mapas de calor específicos:* `plot_xdeep_acpep_tissues_heatmap` (6 tejidos tumorales) y `plot_pyampa_strain_heatmap` (11 cepas patógenas: *E. coli*, *S. aureus*, *P. aeruginosa*, *C. albicans*, *B. subtilis*, *S. epidermidis*, *S. typhimurium*, *M. luteus*, *K. pneumoniae*, *E. faecalis*, *A. baumannii*).
  - *Desglose de Cavaco:* `plot_cavaco_halflife_breakdown` y tabla matemática de términos individuales (`np_pct`, `w_flag`, `y_flag`, `ip_flag`, `t_half_min`, `t_half_modified_min`).
- **Contratos DBTL:** `evaluate_pool_with_plm_conformal` y `evaluate_pool_with_external_predictors` actualizan el `peptide_pool` en bloque y disparan la invalidación selectiva de cachés (`invalidate_derived_caches`); la suite `ConformalPLMPredictorSuite` se persiste con manifiesto SHA-256 mediante `save_verified_joblib`.

---

## 4. Fundamentos teóricos y científicos (con soportes)

1. **Representación híbrida de lenguaje proteico y quimioinformática quiral:** Los modelos de lenguaje proteico basados en Transformer (`ESM-2`) capturan restricciones evolutivas, motivos anfipáticos y propensión secundaria de largo alcance directamente desde la secuencia mediante modelado de lenguaje enmascarado [1]. Sin embargo, el alfabeto canónico de 20 aminoácidos es ciego a modificaciones sintéticas habituales en péptidos terapéuticos (amidación C-terminal, acetilación N-terminal, D-enantiómeros y NNAAs). La fusión con *fingerprints* de conteo Morgan/ECFP6 quirales de radio $3$ generados con `RDKit` [8] resuelve esta limitación en el espacio atómico real, mientras los 12 descriptores biofísicos aportan escala absoluta de carga, hidrofobicidad y momento hidrofóbico helicoidal.
2. **Validación sin fuga de homología y cuantificación conformal:** La partición aleatoria de péptidos sobreestima artificialmente el desempeño cuando variantes con un par de sustituciones aparecen tanto en entrenamiento como en prueba. Agrupar por clústeres de identidad $\le 40\%$ antes de separar calibración replica el rigor tipo CD-HIT. Sobre esa partición disjunta, *Split Conformal Prediction* [2]–[4] garantiza una cobertura marginal finita de al menos $1 - \alpha = 90\%$ sin supuestos paramétricos sobre los residuos de `LightGBM` [5] o regresión lineal, mientras la distancia coseno $k$-NN escala el ancho del intervalo ante desplazamiento covariable (`Out-of-Domain`).
3. **Estabilidad sérica analítica y deseabilidad multiobjetivo:** La degradación proteolítica en suero es un cuello de botella primario en la traslación clínica de AMPs y ACPs; la ecuación empírica de Cavaco et al. [6] modela la contribución cuantitativa de la fracción apolar, el clivaje quimotríptico mediado por triptófano ($W_{\text{flag}}$) y la carga básica excesiva ($\text{pI} > 10$), complementada por factores protectores documentados para bloqueos terminales y estereoquímica D. Finalmente, la optimización terapéutica exige equilibrar potencia, toxicidad sistémica y selectividad eritrocitaria simultáneamente; la función geométrica de Derringer y Suich [7] penaliza de forma no compensatoria cualquier objetivo cercano al límite inaceptable, y su evaluación sobre cotas conformales pesimistas ($D_{\text{cons}}$) previene la promoción de candidatos con falsa apariencia de viabilidad debida a alta incertidumbre epistémica.
4. **Consenso multimodelo de actividad y seguridad:** La integración de herramientas especializadas independientes —`AntiCP 2.0` [13], `MLACP 2.0` [18], `xDeep-AcPEP` [17], `MTL-Peptide` [1], `PyAMPA` [19], `Macrel` [16], `amPEPpy` [20], `ToxinPred 3.0` [14] y `HemoPI 2.0` [15]— junto con modelos de aprendizaje multitarea sobre `mACPpred 2.0` [21] mitiga sesgos de conjunto de entrenamiento de cada algoritmo individual y permite medir desacuerdo epistémico real entre enfoques basados en composición, árboles de decisión y redes neuronales profundas.

### Soportes bibliográficos

[1] Lin, Z. et al. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science*, 379(6637), 1123–1130. DOI: `10.1126/science.ade2574`. (Backbone `ESM-2` 8M y 650M; adaptado también en `tuankg1028/MTL-Peptide-Classifier`).

[2] Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.

[3] Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized Quantile Regression. *Advances in Neural Information Processing Systems (NeurIPS)*.

[4] Taquet, V. et al. (2022). MAPIE: an open-source library for distribution-free uncertainty quantification. *arXiv:2207.12274*.

[5] Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.

[6] Cavaco, M. et al. (2021). Estimating Peptide Half-Life in Serum from Tunable, Sequence-Related Physicochemical Properties. *ChemMedChem*, 16(18), 2825–2832. DOI: `10.1002/cmdc.202100237`.

[7] Derringer, G., & Suich, R. (1980). Simultaneous Optimization of Several Response Variables. *Journal of Quality Technology*, 12(4), 214–219.

[8] Landrum, G. et al. RDKit: Open-source cheminformatics. `https://www.rdkit.org`.

[9] Pirtskhalava, M. et al. (2021). DBAASP v3: database of antimicrobial/cytotoxic activity and structure of peptides as a resource for development of new therapeutics. *Nucleic Acids Research*, 49(D1), D288–D297.

[10] Shi, G. et al. (2022). DRAMP 3.0: an enhanced comprehensive data repository of antimicrobial peptides. *Nucleic Acids Research*, 50(D1), D488–D496.

[11] Wang, G., Li, X., & Wang, Z. (2016). APD3: the antimicrobial peptide database as a tool for research and education. *Nucleic Acids Research*, 44(D1), D1087–D1093.

[12] Tyagi, A. et al. (2015). CancerPPD: a database of anticancer peptides and proteins. *Nucleic Acids Research*, 43(D1), D837–D843.

[13] Agrawal, P. et al. (2021). AntiCP 2.0: an updated model for predicting anticancer peptides. *Briefings in Bioinformatics*, 22(3), bbaa153.

[14] Rathore, A. S. et al. (2024). ToxinPred 3.0: An improved method for predicting the toxicity of peptides. *Computers in Biology and Medicine*, 179, 108926.

[15] Chaudhary, K. et al. (2016). A Web Server and Mobile App for Computing Hemolytic Potency of Peptides (HemoPI / Raghava Lab HemoPI 2.0 framework). *Scientific Reports*, 6, 22843. DOI: `10.1038/srep22843`.

[16] Santos-Júnior, C. D. et al. (2020). Macrel: antimicrobial peptide screening in genomes and metagenomes. *PeerJ*, 8, e10555.

[17] Chen, J. et al. (2021). xDeep-AcPEP: Deep Learning Method to Predict Anticancer Peptide Activity Based on Applicability Domain. *Journal of Chemical Information and Modeling*, 61(8), 3789–3802.

[18] Shoombuatong, W. et al. (2022). MLACP 2.0: An updated machine learning tool for anticancer peptide prediction. *Computational and Structural Biotechnology Journal*, 20, 4473–4482.

[19] Ramos-Llorens, M. et al. (2024). PyAMPA: a high-throughput prediction and optimization tool for antimicrobial peptides. *mSystems*, 9(3).

[20] Lawrence, T. J. et al. `amPEPpy 1.1.0` (`tlawrence3/amPEPpy`: Random Forest antimicrobial peptide classifier based on composition–transition–distribution descriptors).

[21] Pham, N. T. et al. `mACPpred 2.0` (`nhattruongpham/mACPpred2`: conjuntos curados `Training.fasta` e `Independent.fasta` integrados en `src/acp_benchmarks.py`).

## 5. Qué elementos se asumen como verdades

Las predicciones funcionales, las cotas conformales y los filtros de viabilidad del **Módulo 2** descansan sobre premisas biofísicas, estadísticas y de anotación de datos cuya validez condiciona la interpretación correcta de las salidas.

| Supuesto | Categoría | Impacto si se incumple | Mitigación o señal en el software |
| :--- | :--- | :--- | :--- |
| **Intercambiabilidad (*exchangeability*) en Split Conformal** | Estadística | Las muestras fuera de la distribución calibrada pierden la garantía marginal de cobertura del $90\%$, generando intervalos insuficientes. | `ConformalPLMPredictorSuite` ensancha $\gamma(x)$ hasta $2.20\times$ en `Out-of-Domain`, penaliza $D_{\text{cons}}$ ($\times 0.65$) y activa `exclude_out_of_domain`. |
| **Separación evolutiva adecuada mediante clústeres $\le 40\%$** | Validación ML | Familias cortas con convergencia funcional pero identidad $< 40\%$ pueden compartir sesgos de composición, inflando métricas de calibración. | Evaluación independiente adicional sobre `mACPpred2_Independent` (`holdout_metrics`) y seguimiento del desacuerdo epistémico. |
| **Equivalencia parcial del esqueleto L-canónico en `ESM-2` y CLIs** | Química / PLM | Los embeddings `ESM-2` (`8M`/`650M`) y los runners (`PyAMPA`, `Macrel`, `amPEPpy`, `ToxinPred3`, `HemoPI2`, `AntiCP2`) leen únicamente los 20 L-aminoácidos canónicos. | `RDKit ECFP6` quiral (`radius=3`) captura modificaciones en la suite conformal, `Cavaco`/`HemoPI2-QSAR` ajustan estabilidad y `chemistry_gap_flags` advierte la brecha. |
| **Etiquetado coherente y representatividad de `PeptideVaultDB`** | Datos / Curado | Si la bóveda contiene pocos registros $\text{HC}_{50}$ reales ($< 25$), registros `AMP`/`ACP` no evaluados contra tumores o bacterias pueden quedar etiquetados como negativos por defecto. | Con $\ge 25$ valores $\text{HC}_{50}$ se activa `strict_vault_masking` (enmascara cabezas sin dato en `None`); se añaden 18 `CURATED_NEGATIVE_CONTROLS`. |
| **Linealidad logarítmica y aditividad de la estabilidad sérica (Cavaco)** | Biofísica | La ecuación de Cavaco asume péptidos lineales en suero; ciclaciones complejas o formulaciones liposomales no se modelan con el mismo factor multiplicativo. | Se reportan por separado `t_half_min` base y `t_half_modified_min` con trazabilidad de los multiplicadores aplicados. |
| **Monotonicidad exponencial $\text{MIC}/\text{IC}_{50}$ desde probabilidades** | Calibración | Las conversiones `estimated_mic_um` y `estimated_ic50_um` aproximan potencia continua desde probabilidades calibradas y pueden diferir de ensayos de cepas específicas. | La ingesta *wet-lab* del Panel 5 y `FamilyCalibrator` en el Panel 6 reemplazan o recalibran las estimaciones con mediciones experimentales reales. |
| **Aproximación QSAR en ausencia de paquetes externos** | Arquitectura | Péptidos atípicos evaluados sin `ESM-2` ni runners publicados dependen de fórmulas paramétricas orientadas a hélices catiónicas anfipáticas. | El semáforo epistémico muestra `is_heuristic_fallback=True` y `render_m2_epistemic_metrics` emite advertencia explícita en la parte superior del panel. |

En conjunto, el módulo asume que el usuario emplea la suite conformal (`PLM_Conformal_90%`) junto con los runners publicados locales como filtro de priorización cuantitativa, y que toda secuencia con modificaciones no canónicas extensas o estatus `Out-of-Domain` será interpretada considerando `chemistry_gap_flags` y validada mediante *wet-lab* antes de asumir linealidad terapéutica.

---

## 6. Fronteras de uso

La matriz siguiente delimita los regímenes operativos en los que el Módulo 2 ofrece garantías estadísticas válidas frente a escenarios donde sus resultados deben tomarse únicamente como guía exploratoria o ser bloqueados.

| Escenario o entrada | Estado | Límite técnico real en código | Comportamiento esperado o advertencia |
| :--- | :--- | :--- | :--- |
| **Péptidos lineales $\alpha$-helicoidales canónicos ($10\text{–}40$ aa) dentro de `AD`** | Dentro de frontera | `ad_distance <= ad_threshold_in` ($\max(0.08, P_{80})$); longitudes válidas de entrenamiento $[5, 60]$ aa y `n_train >= 160` para `LightGBM`. | Predicción `In-Domain` con $\gamma(x) = 1.0$, cobertura conformal nominal $90\%$ y evaluación directa en runners publicados. |
| **Péptidos con modificaciones puntuales (`Ac-`, `-NH2`, $1\text{–}3$ D-aa o NNAAs)** | Uso con cautela | `ESM-2` tokeniza hasta `max_length=128` sobre el esqueleto canónico; `ECFP6` (`128` bits) sí distingue quiralidad y cadenas laterales; `HemoPI2` trunca secuencias a $40$ aa (`clean[:40]`). | Válido en la suite híbrida (`ESM-2 + ECFP6`) y en Cavaco/`HemoPI2-QSAR`; se añaden advertencias en `chemistry_gap_flags` para los predictores L-canónicos. |
| **Entrenamiento con tamaño muestral reducido ($12 \le n_{\text{total}} < 160$)** | Uso con cautela | `fit_from_dataframe` exige $\ge 12$ filas; con `n_train < 160` `_make_classifier` desactiva `LightGBM` y usa `LogisticRegression`; `HC50` desactiva `LGBMRegressor` si $n_{\text{train\_hc50}} < 35$. | La interfaz muestra alerta en `_render_suite_metadata_captions` recomendando ampliar la bóveda en Módulo 3 o ingestar ensayos *wet-lab*; los intervalos conformales se ensanchan. |
| **Candidatos en frontera (`Borderline`) o alejados del entrenamiento (`Out-of-Domain`)** | Uso con cautela / Fuera de frontera | $\tau_{\text{in}} < d_{\text{AD}} \le \tau_{\text{out}}$ (`ood_scale = 1.20`, $D_{\text{cons}} \times 0.88$) o $d_{\text{AD}} > \tau_{\text{out}}$ (`ood_scale` hasta `2.20`, $D_{\text{cons}} \times 0.65$). | Con `exclude_out_of_domain=True` (defecto), todo candidato `Out-of-Domain` queda marcado `EXCLUIDO` (`Fuera de Dominio de Aplicabilidad`) aunque su puntuación puntual supere los umbrales. |
| **Canales web sin adaptador local (`MLACP 2.0`, `xDeep-AcPEP`, `ACP-BC`, `ENNAACT`, `CAMPr4`, `DBAASP-PGA`)** | Uso con cautela | `has_external_adapter = False` en `CONNECTOR_METADATA`; sus probabilidades y `tissue_ic50_um` provienen de ecuaciones QSAR locales parametrizadas. | Se etiquetan en `connector_backends` como aproximaciones QSAR locales; si el objetivo es estrictamente antibacteriano, se recomienda seleccionar `AMP_FOCUSED` para priorizar `Macrel`/`amPEPpy`/`PyAMPA`. |
| **Secuencias extremas (homopolímeros de Arg, carga neta $> 11.5$, $\text{HR} < 0.22$ o $> 0.65$)** | Fuera de frontera | `_compute_anti_reward_hack_penalty` aplica hasta `0.60` de penalización sobre probabilidades ACP/AMP, $\text{HC}_{50}$ y toxicidad; `hc50_um` se recorta en `[8.0, 420.0]` $\mu\text{M}$ (`PLM`) o `[18.0, 420.0]` $\mu\text{M}$ (`HemoPI2-QSAR`). | Degradación automática de `desirability_score` y `conservative_desirability`, impidiendo que el optimizador MOEA explote artefactos estadísticos. |
| **Secuencias $< 5$ aa o péptidos puramente `SMILES` sin esqueleto peptídico mapeable** | Fuera de frontera | Runners externos y `ConformalPLMPredictorSuite` requieren `len(clean) >= 5`; `MTL-Peptide` trunca a `max_length=128`; si `torch`/`transformers` faltan, `_fallback_deterministic_embedding` sustituye a `ESM-2`. | Los runners devuelven diccionario vacío sin colapsar; si `canonical_sequence` está vacía, el registro se omite en evaluación PLM por lotes y conserva su estado previo. |

---

## 7. Manual de usuario (lógica de negocio)

### 7.1 Prerrequisitos operativos

1. **Pool activo poblado:** cargar o truncar al menos un péptido en el Panel 0 para contar con `PeptideRecord` enriquecido con descriptores del Módulo 1 (`descriptors`, `helical`, `developability` y `chem_info.smiles`).
2. **Bóveda de referencia disponible:** contar con `data/peptide_vault.duckdb` poblada (automáticamente desde `data/dbs_raw/` o ampliada en el Módulo 3) para entrenar/cargar `data/models/plm_conformal_suite.joblib`.
3. **Modelos externos opcionales:** si se desean evaluaciones publicadas locales además de la suite `PLM + Conformal`, instalar los entornos *sidecar* en `.predictors/` (`sk122`, `sk131`, `macrel`) o descargar los pesos de `MTL-Peptide` (`data/models/mtl_peptide_classifier/`).

### 7.2 Flujo operativo paso a paso en la interfaz y CLI

1. **Revisar el semáforo de evidencia epistémica (`render_m2_epistemic_metrics`):** al abrir `ui/pages/m2_functional.py`, inspeccionar los cinco contadores superiores: `Con Canales QSAR`, `Modelos Publicados`, `Conformal 90% (In/Border)`, `Out-of-Domain (AD)` y `Ref. Experimental`. Si existen candidatos marcados solo con QSAR, el sistema emite una advertencia guiando hacia la evaluación con modelos reales.
2. **Ejecutar modelos publicados locales en lote (`render_m2_external_connectors`):** desplegar el panel de conectores, verificar qué herramientas figuran como `Modelo Oficial Local` en la tabla de estado (`get_connectors_status`), seleccionar los conectores deseados en `m2_ext_connectors_sel` y pulsar **Evaluar Pool con Modelos Publicados Locales (Batch Real)**. Internamente se ejecuta `evaluate_pool_with_external_predictors` en lote FASTA y se consolidan las salidas mediante `fuse_functional_predictions`.
3. **Evaluar o reentrenar la suite híbrida PLM + Conformal (`render_m2_conformal_suite`):**
   - Pulsar **Evaluar Pool (ESM-2 + Conformal 90%)** (`btn_eval_plm_pool`) para cargar o entrenar `get_or_train_conformal_suite` y ejecutar `evaluate_pool_with_plm_conformal` sobre el pool activo, obteniendo intervalos al $90\%$ y clasificación `AD`.
   - Pulsar **Reentrenar Suite desde Bóveda** (`btn_retrain_plm_suite`) únicamente tras sincronizar nuevas secuencias en el Módulo 3 o ingestar ensayos *wet-lab* en el Panel 5 (también disponible por CLI ejecutando `python scripts/update_peptide_vault.py`).
4. **Ajustar reglas de exclusión y plan de direccionamiento (`render_m2_exclusion_filters`):** configurar los deslizadores de corte (`m2_min_acp_slider`, `m2_min_amp_slider`, `m2_max_tox_slider`, `m2_min_hc50_slider`) y la casilla **Excluir candidatos Out-of-Domain (AD) de Viables** (`m2_exclude_ood_chk`). El cambio reevalúa instantáneamente `apply_viability_filters_to_pool` sin sobrescribir los intervalos conformales. Opcionalmente, activar **Mostrar solo candidatos VIABLES en la tabla** o depurar el pool (`btn_m2_prune_pool`).
5. **Inspeccionar tabla decisional y gráficos (`render_m2_semaphore_table`, `render_m2_redundant_and_quadrant_charts`, `render_m2_tissue_strain_heatmaps`, `render_m2_cavaco_halflife`):** alternar entre las vistas `Decisional`, `Conformal + AD`, `5x ACP + 5x AMP` y `Completa`; revisar la columna `advisor_suggestion` (`suggest_next_best_action`); seleccionar candidatos directamente en la tabla o en el gráfico de cuadrantes (`plt_m2_quad`) para sincronizar `selected_peptide_ids`; y revisar los mapas de calor de 6 tejidos, 11 cepas y el desglose de términos de Cavaco.

### 7.3 Interpretación de indicadores y resolución de problemas frecuentes

| Indicador o síntoma en UI | Significado técnico | Acción recomendada |
| :--- | :--- | :--- |
| **`In-Domain` vs. `Borderline` vs. `Out-of-Domain`** | `In-Domain` ($d_{\text{AD}} \le \tau_{\text{in}}$): vecindario bien representado; `Borderline` ($\tau_{\text{in}} < d_{\text{AD}} \le \tau_{\text{out}}$): incertidumbre $+20\%$, $D_{\text{cons}} \times 0.88$; `Out-of-Domain`: extrapolación severa, excluido por defecto. | Si un candidato prometedor cae en `Out-of-Domain`, incorporar secuencias análogas en la bóveda (Módulo 3) o acercarlo al espacio calibrado en el Panel 4 (`Motor B AD-Guarded`). |
| **`TARGETING_PROFILES` (`MIXED_DUAL`, `AMP_FOCUSED`, `ACP_FOCUSED`)** | Cambia los pesos de Derringer–Suich y desactiva el corte ACP en `AMP_FOCUSED` o el corte AMP en `ACP_FOCUSED`. | Seleccionar el perfil acorde al objetivo terapéutico en la barra lateral para evitar descartes innecesarios por el eje no prioritario. |
| **Advertencia de tamaño muestral (`n_train < 160`)** | La suite operó con `LogisticRegression` en lugar de `LightGBM`, produciendo cuantiles conformales amplios. | Ejecutar `scripts/update_peptide_vault.py` o sincronizar `DBAASP` + `APD3` + `CancerPPD 2.0` en el Módulo 3 y reentrenar la suite. |
| **Valores `HC50` o `Tox` sin actualizar tras correr conectores** | El predictor seleccionado no está instalado en `.predictors/` o la secuencia tenía $< 5$ aa canónicos. | Verificar la columna `Estado` en el expansor de conectores y consultar `chemistry_gap_flags` para modificaciones no canónicas. |
| **Cero candidatos `VIABLE` tras aplicar filtros** | Ninguna secuencia supera simultáneamente potencia, seguridad, $\text{HC}_{50} > 120\;\mu\text{M}$ y guardia `AD`. | Revisar `advisor_suggestion` en la tabla decisional: normalmente indica truncar ($> 24$ aa), modular hidrofobicidad apolar (subir $\text{HC}_{50}$) o aumentar carga polar en el Panel 4. |

---

## 8. Interrelación con los demás módulos

El Módulo 2 actúa como núcleo de evaluación funcional y cuantificación de incertidumbre dentro del flujo DBTL de **CAD-Peptides**, consumiendo representaciones fisicoquímicas previas y suministrando señales restringidas hacia los módulos de exploración, optimización y validación experimental.

| Dirección | Módulo enlazado | Contrato / artefacto exacto | Propósito en el ciclo DBTL |
| :--- | :--- | :--- | :--- |
| **Upstream** | [Panel 0 — Ingesta y Química](00_panel0_ingesta_quimica.md) | `PeptideRecord` (`canonical_sequence`, `chem_info.smiles`, `n_term_mod`, `c_term_mod`, `non_natural_positions`) | Provee el grafo `SMILES` para los fingerprints `ECFP6` quirales y las modificaciones que modulan `t_half_modified_min` y `chemistry_gap_flags`. |
| **Upstream** | [Módulo 1 — Descriptores y Desarrollabilidad](01_modulo1_descriptores_desarrollabilidad.md) | `PhysicochemicalDescriptors`, `HelicalVectorResult` y `DevelopabilityReport` (`proteolysis_protection_pct`, `max_aggregation_window`, `solubility_score`) | Aporta el vector biofísico de 12 dimensiones a `ConformalPLMPredictorSuite`, alimenta la guardia *anti-reward-hacking* y aporta la protección proteolítica para `Cavaco`. |
| **Upstream** | [Módulo 3 — Bóveda, Topología y MSA](03_modulo3_boveda_topologia_msa.md) | `PeptideVaultDB` (`data/peptide_vault.duckdb`, tabla `reference_peptides`) y `vault_version` | Suministra secuencias curadas con evidencia experimental real (`MIC`, `IC50`, `HC50`) para entrenar y calibrar `ConformalPLMPredictorSuite`. |
| **Downstream** | [Panel 4 — Mutagénesis y Vanguard MOEA](04_panel4_mutagenesis_vanguard_moea.md) | `ConformalPLMPredictorSuite`, `PLMEmbeddingEngine`, `FilterConfig`, `apply_conformal_plm_result_to_record`, `FunctionalPrediction` (`passes_exclusion_filters`, `conservative_desirability`, `ad_status`) | Evalúa por lotes cada generación del optimizador discreto (`Motor B AD-Guarded`) imponiendo restricciones duras $g_1(s) \le 0$ y maximizando potencia/seguridad conformal. |
| **Bidireccional** | [Panel 5 — Validación 3D y Active Learning](05_panel5_validacion_3d_active_learning.md) | `FunctionalPrediction` (`acp_ci_low/high`, `hc50_ci_low/high`, `conservative_desirability`, `ad_status`, `prediction_snapshot_pre_wetlab`), `get_or_train_conformal_suite(force_retrain=True)` | *Downstream:* usa $D_{\text{cons}}$ y el ancho conformal para selección MaxMin de lotes de síntesis. *Upstream:* la ingesta *wet-lab* actualiza la bóveda y reentrena la suite con peso $5.0\times$. |
| **Bidireccional** | [Panel 6 — Autopilot DBTL y Calibración](06_panel6_autopilot_dbtl_calibracion.md) | `evaluate_pool_with_plm_conformal`, `evaluate_pool_with_external_predictors`, `fuse_functional_predictions(..., family_calibrator=...)`, `FamilyCalibrator` | Orquesta campañas autónomas en modo lote e inyecta calibración empírica por familia (`family_calibration_deltas`) dentro de `fuse_functional_predictions`. |
| **Transversal** | [Infraestructura, Sesiones, Reportes y UI](07_infraestructura_sesiones_reportes_storage.md) | `AppSessionState` (`conformal_plm_suite`, `filter_config`, `m2_last_ext_batch_summary`), `save_verified_joblib`, `invalidate_derived_caches` y exportador PDF/ZIP | Persiste con integridad SHA-256 el modelo conformal, propaga cambios de filtros a los cachés derivados y exporta las métricas y gráficos funcionales al reporte ejecutivo. |

**Efecto en cascada ante cambios de parámetros:** modificar `FilterConfig` (`min_acp_score`, `min_amp_prob`, `max_tox_hemo_sum`, `min_hc50_um`, `targeting_mode` o `exclude_out_of_domain`) recalcula inmediatamente `passes_exclusion_filters`, `selectivity_index`, `desirability_score` y `conservative_desirability` sobre todo `peptide_pool`, dispara `invalidate_derived_caches` e invalida los frentes y selecciones previas en el **Módulo 3**, **Panel 4** y **Panel 5**. De forma análoga, reentrenar `ConformalPLMPredictorSuite` tras una actualización de la bóveda redefine los cuantiles conformales $q_{1-\alpha}$ y las fronteras $\tau_{\text{in}}/\tau_{\text{out}}$ de `AD`, exigiendo reevaluar el pool para mantener coherencia en los lotes de síntesis y campañas del **Panel 6**.

---
[← Anterior: Módulo 1](01_modulo1_descriptores_desarrollabilidad.md) | [Índice de Referencia](README.md) | [Siguiente: Módulo 3 →](03_modulo3_boveda_topologia_msa.md)
