# 📖 Manual de Usuario, Funciones y Fórmulas Bioinformáticas — CAD-Peptides

**CAD-Peptides** (*Characterize, Analyze, Design & Predict Peptides*) es una plataforma modular y cíclica para el diseño racional, caracterización fisicoquímica multidimensional, predicción funcional multimodelo con incertidumbre conformal, rastreo topológico en bases de datos, optimización evolutiva y validación estructural 3D + *Active Learning* de péptidos catiónicos anfipáticos en hélice $\alpha$ (AMPs y ACPs).

---

## 🔄 Arquitectura y Flujo Cíclico de Trabajo (Ciclo DBTL Completo)

La aplicación mantiene un conjunto activo centralizado (`st.session_state["peptide_pool"]`) con trazabilidad de linaje (`id`, `parent_id`, `generation`, `origin_module`). Esto permite diseñar en bucle continuo tanto *in silico* (Panel 4 $\rightarrow$ Módulo 1) como en ciclo cerrado *Design–Build–Test–Learn* (*wet-lab* Panel 5 $\rightarrow$ Módulo 2 y Panel 4):

```mermaid
flowchart LR
    P0["📥 Panel 0\nIngesta, NNAAs,\nTruncamiento 20-23 aa"] --> M1["📊 Módulo 1\nDescriptores 1D/2D,\nRueda α, Desarrollabilidad"]
    M1 --> M2["🎯 Módulo 2\nESM-2 + Conformal 90%,\n5x ACP/AMP, t1/2, D_cons"]
    M2 --> M3["🌐 Módulo 3\nDuckDB, k-NN,\nUMAP/KDE Hull y SOM"]
    M3 --> P4["🧬 Panel 4\nMotor A (6 modos)\nMotor B (NSGA-II AD-Guarded)"]
    P4 -- "Reinyección Gen_N+1" --> M1
    P4 --> P5["🔬 Panel 5\n3D Top-K (ESMFold/PDB),\nActive Learning y Wet-Lab BO"]
    P5 -- "Blancos BO (Optuna)" --> P4
    P5 -- "Recalibración Wet-Lab" --> M2
```

| Pestaña / Componente | Propósito Principal | Entrada | Salida Clave |
| :--- | :--- | :--- | :--- |
| **📥 Panel 0** | Cargar secuencias naturales o modificadas, recortar por longitud de membrana y crear biblioteca semilla | FASTA, `Ac-...-NH2`, `[Orn]`, `[dK]`, BILN, HELM, SMILES | `PeptideRecord` en `Gen_0` o subsecuencias `20–23 aa` / `12–18 aa` |
| **📊 Módulo 1** | Caracterizar 48 descriptores, carga a pH 7.4/7.0/6.4 ($\Delta Z$), vector $\mu_H$ en hélice $\alpha$, desarrollabilidad y clustering | `peptide_pool` | Tablas cromáticas, rueda $100^\circ/\text{residuo}$, mapas 2D/3D y dendrogramas |
| **🎯 Módulo 2** | Predecir actividad ACP/AMP, toxicidad, `HC50`, `t1/2`, intervalos Conformales 90%, Dominio de Aplicabilidad y selectividad | Embeddings `ESM-2` + `ECFP6` + descriptores M1 | `Score ACP`, `HC50`, `t1/2`, `SI`, `Deseabilidad D` / `D_cons` y semáforo de viabilidad |
| **🌐 Módulo 3** | Comparar contra bases de datos públicas y detectar vacíos químicos confiables | `peptide_pool` + `data/dbs_raw/` + API DBAASP | Vecinos `k-NN`, identidad Needleman-Wunsch, mapas `UMAP/KDE Hull/SOM` y `UnexploredHotspot` |
| **🧬 Panel 4** | Rediseñar candidatos respetando bloqueos manuales y máximo 5 mutaciones simultáneas | Semilla + bloqueos o diana $(X^*, Y^*)$ | Mutantes rankeados (Motor A 6 modos / Frente de Pareto NSGA-II) listos para `Gen_N+1` |
| **🔬 Panel 5** | Validar estructura 3D de finalistas Top-K, priorizar lotes de síntesis y cerrar el ciclo *wet-lab* DBTL | Candidatos Top-K + archivos `.pdb` / CSV *wet-lab* | Modelos 3D (`ESMFold`/`PDB`), `3D-HM`, `pLDDT`, lote diverso MaxMin y blancos Pareto `Optuna` |
| **📖 Manual y Fórmulas** | Referencia interactiva de ecuaciones biofísicas, métricas ML y criterios de diseño | — | Documentación descargable (`.md`) y referencia rápida LaTeX |
| **✅ Controles del Sistema** *(panel oculto en barra lateral)* | Autoverificación silenciosa en tiempo real de exactitud numérica y filtrado | Controles internos `C0` (negativo) y `C1–C4` (positivos) | Botón verde `✅ Controles del Sistema: OK` con diagnóstico desplegable bajo demanda |

---

## 📥 Panel 0: Ingesta, Modificaciones Químicas y Ajuste Racional de Longitud

### 1. Formatos Soportados y Traductor de Monómeros (`data/monomers/`)
- **FASTA:** Secuencias estándar de 20 aminoácidos canónicos (`>Nombre` + secuencia).
- **MOD_INLINE:** Notación abreviada para modificaciones terminales y aminoácidos no naturales (NNAAs) o D-aminoácidos:
  - **N-terminal:** `Ac-` (acetilación), `For-` (formilación), `Myr-` (miristoilación).
  - **C-terminal:** `-NH2` (amidación), `-OMe` (éster metílico).
  - **Monómeros entre corchetes:** `[Orn]`, `[Dab]`, `[Dap]`, `[Aib]`, `[Nle]`, `[dK]`, `[dR]`, `[dL]`, `[dF]`.
- **BILN / HELM / SMILES:** Interpretados mediante `pyPept` / `RDKit` (o el diccionario atómico interno cuando los paquetes opcionales no están activos) para calcular descriptores atómicos reales:
  - `exact_mw_atomic`: Masa molecular exacta sobre el grafo molecular.
  - `crippen_logp`: Coeficiente de partición octanol/agua (lipofilicidad atómica de Wildman-Crippen).
  - `crippen_mr`: Refractividad molar de Crippen.
  - `tpsa`: Área superficial polar topológica ($\text{\AA}^2$).
  - `fraction_csp3`: Fracción de carbonos con hibridación $sp^3$.

### 2. Escáner de Truncamiento por Acoplamiento Hidrofóbico de Membrana
Evalúa todas las subsecuencias contiguas por ventana deslizante según el mecanismo biofísico elegido:
- **Poro Transmembrana / Barril-Duela / Toroidal (`20–23 aa`, ideal $22.5\text{ aa}$):** Longitud óptima para atravesar la bicapa lipídica evitando el desajuste hidrofóbico positivo de cadenas excesivamente largas ($\ge 27\text{ aa}$).
- **Modelo de Alfombra / Superficie (`12–18 aa`, ideal $15.0\text{ aa}$):** Péptidos cortos de alta densidad catiónica que actúan paralelamente a la superficie de la membrana.

Cada ventana recibe un **Puntaje de Acoplamiento de Membrana** (`membrane_matching_score`):

$$\text{Matching Score} = 0.35 \cdot \min\left(\frac{\mu_H}{0.80},\, 1.2\right) + 0.25 \cdot \frac{\%\text{Hélice}}{100} + 0.20 \cdot \min\left(\frac{\max(Q_{7.4}, 0)}{7.5},\, 1.2\right) + 0.10 \cdot S_{\text{len}} + 0.10 \cdot S_{\text{anclaje}}$$

donde:
- $S_{\text{len}} = \max\left(0,\, 1 - \frac{|L - L_{\text{ideal}}|}{6}\right)$
- $S_{\text{anclaje}} \in [0, 1]$ suma $+0.30$ si coincide con motivos ancla opcionales definidos por el usuario (`anchor_motifs`, sin sesgo fijo por familia), $+0.30$ si contiene residuos aromáticos de anclaje (`F`, `W`, `Y`) en los primeros 4 aminoácidos, y $+0.40$ si posee $\ge 2$ residuos básicos (`K`, `R`) en los últimos 4 aminoácidos.

### 3. Biblioteca Semilla Inicial
Genera variantes aleatorias exploratorias alrededor de una secuencia base respetando estrictamente **máximo 5 mutaciones simultáneas** y las posiciones bloqueadas manualmente por el usuario.

---

## 📊 Módulo 1: Descriptores Fisicoquímicos 1D/2D, Topografía Helicoidal y Desarrollabilidad

### 1. Descriptores Globales y Selectividad por pH
| Descriptor | Fórmula o Método de Cálculo | Interpretación Biofísica |
| :--- | :--- | :--- |
| **Masa Molecular (`mw`, Da)** | $\sum \text{MW}_{\text{residuo}} + 18.015 + \Delta\text{MW}_{\text{N/C}} + \Delta\text{MW}_{\text{NNAA}}$ | Tamaño peptídico total corregido por modificaciones químicas. |
| **Carga Neta Fisiológica (`net_charge_ph7_4`) y Tumoral (`net_charge_ph6_4`)** | Ecuación de Henderson-Hasselbalch con $\text{p}K_a$ de Lehninger evaluada a pH `7.4`, `7.0` y `6.4`. `Ac/For/Myr` anulan la carga N-terminal; `NH2/OMe` anulan el carboxilo C-terminal. | Mayor carga positiva ($+5$ a $+9$) favorece la atracción electrostática hacia membranas aniónicas. El diferencial $\Delta Z = Z_{6.4} - Z_{7.4}$ cuantifica la activación catiónica selectiva por Histidinas en el microambiente tumoral ácido. |
| **Densidad de Carga (`charge_density`)** | $Q_{7.4} / L$ | Concentración de carga catiónica por residuo. |
| **Punto Isoeléctrico (`pi`)** | Bisección numérica ($60$ iteraciones en $[0, 14]$) buscando $Q(\text{pH}) = 0$ con la escala $\text{p}K_a$ de EMBOSS. | pH al cual la carga neta del péptido es cero. |
| **Índice Alifático (`aliphatic_index`)** | $\text{AI} = X_A + 2.9 X_V + 3.9 (X_I + X_L)$ (Ikai, 1980), donde $X_{\text{aa}}$ es el porcentaje molar. | Volumen relativo de cadenas laterales alifáticas; correlaciona con termoestabilidad e inserción hidrofóbica. |
| **GRAVY (`gravy`)** | $\frac{1}{L}\sum_{i=1}^L H_{\text{Kyte-Doolittle}}(i)$ | Hidropatía promedio; valores negativos indican mayor hidrofilicidad global. |
| **Razón Hidrofóbica (`hydrophobic_ratio`)** | $\frac{N(A, C, F, I, L, M, V)}{L}$ | Fracción de residuos hidrofóbicos (`0.35–0.55` suele equilibrar potencia y baja hemólisis). |
| **Índice de Boman (`boman_index`, kcal/mol)** | $-\frac{1}{L}\sum_{i=1}^L \Delta G_{\text{solvatación}}(i)$ (escala de Boman) | Estima la afinidad de unión a proteínas ($\ge 2.48$ sugiere alta capacidad de interacción proteína-proteína). |
| **Inestabilidad (`instability_index`)** | $\frac{10}{L}\sum_{i=1}^{L-1} \text{DIWV}(aa_i, aa_{i+1})$ (Guruprasad, 1990) | Valores **$< 40$** predicen estabilidad estructural/metabólica en solución. |
| **Aromaticidad (`aromaticity`)** | $\frac{N(F) + N(W) + N(Y)}{L}$ (Lobry, 1994) | Proporción de anillos aromáticos (anclaje interfacial en bicapas). |
| **Flexibilidad (`flexibility_avg`)** | $\frac{1}{L}\sum_{i=1}^L \text{Flex}_{\text{Vihinen}}(i)$ | Movilidad promedio del esqueleto peptídico. |
| **Entropía de Shannon (`shannon_entropy`)** | $H = -\sum_{aa} p_{aa} \log_2(p_{aa})$ (bits) | Diversidad composicional de la secuencia (valores bajos indican repetición excesiva). |
| **Extinción Molar (`extinction_coeff_reduced`)** | $1490 \cdot N(Y) + 5500 \cdot N(W)\;(\text{M}^{-1}\text{cm}^{-1})$ | Absorbancia teórica a $280\text{ nm}$ para cuantificación experimental por espectrofotometría. |
| **Costo Energético (`biosynthesis_energy_cost`)** | Promedio por residuo del costo metabólico en ATP (escala de Akashi). | Carga metabólica estimada para expresión recombinante. |

### 2. Geometría de Hélice Alfa ($100^\circ/\text{residuo}$) y Momento Hidrofóbico de Eisenberg ($\mu_H$)
Asumiendo una hélice $\alpha$ ideal ($3.6$ residuos por vuelta, paso angular $\Delta\delta = 100^\circ$ por residuo), cada residuo $i \in \{1, \dots, L\}$ tiene un ángulo:

$$\delta_i = 100^\circ \cdot (i - 1) \pmod{360^\circ}$$

Usando la escala de hidrofobicidad de **Eisenberg** $H_i$ (con soporte para valores personalizados de NNAAs), el vector global y de ventana deslizante ($w = 11$) del momento hidrofóbico es:

$$\mu_x = \frac{1}{w}\sum_{i=1}^{w} H_i \cos(\delta_i), \qquad \mu_y = \frac{1}{w}\sum_{i=1}^{w} H_i \sin(\delta_i), \qquad \mu_H = \sqrt{\mu_x^2 + \mu_y^2}$$

- **Doble reporte ($\mu_H$ ventana vs. $\mu_{H,\text{global}}$):** Si $L \ge 11$, se reporta el máximo momento anfipático local sobre ventana deslizante de Eisenberg (`w = 11`) junto con el momento global (`mu_h_global`) calculado sobre los $L$ residuos.
- **Centro de la Cara Apolar ($\phi_{\text{apolar}}$):** $\phi_{\text{apolar}} = \text{atan2}(\mu_y^{\text{global}},\, \mu_x^{\text{global}}) \pmod{360^\circ}$.
- **Centro de la Cara Polar ($\phi_{\text{polar}}$):** $\phi_{\text{polar}} = (\phi_{\text{apolar}} + 180^\circ) \pmod{360^\circ}$.
- **Desfases Angulares Individuales ($\Delta\phi_{\text{polar}, i}$ y $\Delta\phi_{\text{apolar}, i}$):** Distancia angular mínima en $[0^\circ, 180^\circ]$ de cada residuo respecto al centro de cada cara, utilizada directamente por el **Panel 4** para dirigir mutaciones sobre una cara sin destruir la anfipaticidad.
- **Rueda Helicoidal Interactiva:** Diferencia residuos básicos (`K, R, H`) en azul, ácidos (`D, E`) en rojo, polares neutros en ámbar/verde y **residuos hidrofóbicos + arco de la cara apolar en gris (`#64748B`)**. Las posiciones bloqueadas manualmente se marcan con `🔒`.

### 3. Desarrollabilidad Preclínica (`src/developability.py`)
Evalúa automáticamente en cada candidato del pool:
- **Susceptibilidad proteolítica:** Conteo real de sitios de clivaje para **Tripsina** (`K/R` no seguidos de `P`), **Quimotripsina** (`F/W/Y/L`), **Elastasa** y **Pepsina**, descontando sitios protegidos por **D-aminoácidos**, **NNAAs** o Prolina en posición $P_1'$.
- **Agregación amiloide (`AGGRESCAN`):** Máximo promedio móvil en ventana de 5 residuos (`aggregation_hotspot_score`) para detectar núcleos $\beta$-agregantes.
- **Solubilidad acuosa y dificultad de síntesis `Fmoc-SPPS` (0–100):** Penaliza tramos hidrofóbicos consecutivos ($\ge 5$ aa), agregación en resina, cisteínas libres y residuos difíciles de acoplar.
- **Alertas conformacionales:** Detecta quiebres de hélice por Prolina interna (`P`), exceso de Glicinas (`G`) o sobrecarga catiónica (`charge_density`).

### 4. Visualizaciones Multidimensionales
- **Espacio Químico 2D y Superficie Topográfica 3D:** Cruza cualquiera de las **48 variables** del menú ampliado. La superficie 3D interpola una malla continua con `scipy.interpolate.griddata` (`cubic`/`linear` con relleno `nearest` en bordes).
- **Clustering Jerárquico y Heatmap:** Estandariza cada descriptor a **Z-score** ($z = \frac{x - \bar{x}}{\sigma}$) y agrupa mediante `scipy.cluster.hierarchy.linkage` (`ward`, `complete`, `average`, `single`).

---

## 🎯 Módulo 2: Suite PLM + Conformal Prediction (90%), Vida Media, Selectividad y Deseabilidad

### 1. Suite ML con Embeddings `ESM-2`, Fingerprints `ECFP6`, Conformal 90% y Dominio de Aplicabilidad (`src/embeddings_plm.py` + `src/ml_predictors_mod2.py`)
- **Representación híbrida:** Combina embeddings contextuales **`ESM-2`** (`facebook/esm2_t6_8M_UR50D`, 320 dimensiones, cacheados localmente en `data/cache/esm2_cache.duckdb`), fingerprints atómicos **`RDKit` Morgan/ECFP6** (conteo, `radius=3`, 128 bits, sensibles a quiralidad, D-aminoácidos, NNAAs y modificaciones terminales) y 12 descriptores biofísicos normalizados.
- **Validación libre de fuga de datos:** Agrupa la bóveda en clústeres de identidad de secuencia **$\le 40\%$** antes de particionar entrenamiento y conjunto de calibración conformal.
- **Intervalos Split Conformal ($1 - \alpha = 90\%$):** Para cada predicción puntual $\hat{y}(x)$, calcula el cuantil conformal $q_{1-\alpha}$ de los residuos de calibración escalados por la distancia en el espacio de embeddings:

$$\mathcal{C}_{90\%}(x) = \left[\hat{y}(x) - q_{0.90} \cdot \gamma(x),\; \hat{y}(x) + q_{0.90} \cdot \gamma(x)\right]$$

donde el factor local $\gamma(x) \ge 1$ ensancha el intervalo cuando el candidato se aleja del vecindario conocido.
- **Dominio de Aplicabilidad (AD):** Clasifica cada péptido por distancia coseno $k$-NN en espacio de embeddings frente a la bóveda de entrenamiento en **`In-Domain`**, **`Borderline`** u **`Out-of-Domain`**.
- **Conectores CLI opcionales y QSAR de respaldo:** `AntiCP 2.0` (`anticp2`) y `ToxinPred 3.0` (`toxinpred3`) se ejecutan por lotes (`batch FASTA`) cuando están instalados; los canales QSAR locales (`MLACP 2.0`, `xDeep-AcPEP`, `ACP-BC`, `ENNAACT`, `PyAMPA`, `Macrel`, `amPEPpy`, `CAMPr4`, `DBAASP-PGA`, `HemoPI 2.0`) operan con guardias *anti-reward-hacking* y se etiquetan explícitamente en la tabla de trazabilidad.

### 2. Ecuación Analítica de Vida Media Proteolítica ($t_{1/2}$ de Cavaco et al.)
Estima la estabilidad sérica/proteolítica en minutos:

$$\ln(t_{1/2}) = 2.226 + 0.053 \cdot \text{NP}_{\%} - 1.515 \cdot W_{\text{flag}} + 1.290 \cdot Y_{\text{flag}} - 1.052 \cdot \text{IP}_{\text{flag}}, \qquad t_{1/2,\text{base}} = e^{\ln(t_{1/2})}\;(\text{min})$$

donde:
- $\text{NP}_{\%}$: Porcentaje de residuos no polares (`A, C, G, I, L, M, F, P, W, Y, V`).
- $W_{\text{flag}} = 1$ si el péptido tiene $\ge 1$ triptófano (`W`), $0$ en caso contrario.
- $Y_{\text{flag}} = 1$ si tiene $\ge 2$ tirosinas (`Y`), $0$ en caso contrario.
- $\text{IP}_{\text{flag}} = 1$ si $\text{pI} > 10.0$, $0$ en caso contrario.

**Corrección por modificaciones químicas estabilizantes (`t_half_modified_min`):**
- N-terminal bloqueado (`Ac`, `For`, `Myr`): $\times 1.35$
- C-terminal bloqueado (`NH2`, `OMe`): $\times 1.25$
- D-aminoácidos y NNAAs resistentes a proteasas: escala proporcional a la fracción modificada y al porcentaje real de sitios de clivaje protegidos.

### 3. Índice de Selectividad (`SI`) y Deseabilidad Multiobjetivo de Derringer-Suich ($D$ y $D_{\text{cons}}$)

$$\text{SI} = \frac{\text{HC}_{50,\text{predicha}}\;(\mu\text{M})}{\text{IC}_{50,\text{estimada}}\;(\mu\text{M})}$$

La **Deseabilidad Geométrica Ponderada** ($D \in [0, 1]$) integra los 5 objetivos terapéuticos en conflicto:

$$D = \left(\prod_{j=1}^{5} d_j^{\,w_j}\right)^{\frac{1}{\sum w_j}} = \exp\left(\frac{\sum_{j=1}^5 w_j \ln(d_j)}{\sum_{j=1}^5 w_j}\right)$$

y su versión **Conservadora Conformal ($D_{\text{cons}}$)** evalúa la misma media geométrica usando la **cota inferior 90% (LCB)** para objetivos a maximizar (`acp`, `amp`, `hc50`) y la **cota superior 90% (UCB)** para riesgo (`tox_hemo_sum`), evitando seleccionar falsos positivos con alta incertidumbre.

Cada deseabilidad individual $d_j \in [0.02, 1.0]$ usa funciones rampa:
- **Maximizar ($d_{\max}$):** $0.02$ si $y \le L$; $1.0$ si $y \ge T$; $\max\left(0.02,\, \left(\frac{y - L}{T - L}\right)^s\right)$ si $L < y < T$.
- **Minimizar ($d_{\min}$):** $1.0$ si $y \le T$; $0.02$ si $y \ge U$; $\max\left(0.02,\, \left(\frac{U - y}{U - T}\right)^s\right)$ si $T < y < U$.

| Objetivo ($j$) | Dirección | `MIXED_DUAL` | `AMP_FOCUSED` | `ACP_FOCUSED` | Rango ($L \rightarrow T$ o $T \rightarrow U$) y $s$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. `acp` (`acp_score`)** | Maximizar | `0.25` | `0.05` | `0.38` | $L = 1.80 \rightarrow T = 2.85,\; s = 1.2$ |
| **2. `amp` (`amp_ensemble_prob`)** | Maximizar | `0.25` | `0.35` | `0.05` | $L = 0.50 \rightarrow T = 0.95,\; s = 1.0$ |
| **3. `safety_tox_hemo` (`tox_hemo_sum`)** | Minimizar | `0.20` | `0.25` | `0.25` | $T = 0.20 \rightarrow U = 0.85,\; s = 1.2$ |
| **4. `hc50` (`hc50_um`)** | Maximizar | `0.20` | `0.25` | `0.25` | $L = 80.0 \rightarrow T = 280.0\;\mu\text{M},\; s = 1.0$ |
| **5. `half_life` (`half_life_min`)** | Maximizar | `0.10` | `0.10` | `0.07` | $L = 5.0 \rightarrow T = 40.0\text{ min},\; s = 0.8$ |

### 4. Reglas de Exclusión Multidimensionales (Filtros de Viabilidad)
Un péptido se marca como **`✅ VIABLE`** únicamente cuando cumple **simultáneamente** los umbrales activos (en modo `MIXED_DUAL` por defecto):
1. `acp_score > 2.5` (escala 0 a 3)
2. `amp_ensemble_prob > 0.75` (escala 0 a 1)
3. `tox_hemo_sum < 0.7` (escala 0 a 2)
4. `hc50_um > 120.0` ($\mu\text{M}$)

---

## 🌐 Módulo 3: Bases de Datos, Bóveda Local, k-NN y Topología UMAP / KDE Hull / SOM

### 1. Bóveda Analítica y Sincronización Híbrida
- **Almacén local:** Persiste en `data/peptide_vault.duckdb` mediante **DuckDB** (o SQLite3 en modo WAL cuando se usa `.sqlite`), con clave primaria `entry_key` sensible a modificaciones químicas (`sequence::modification_signature`).
- **Fuentes:** Consulta asíncrona (`httpx.AsyncClient`) a la API REST v3 de **DBAASP** con respaldo offline, más ingesta automática de archivos `.csv`, `.tsv` y `.fasta` ubicados en `data/dbs_raw/` (`APD3`, `CancerPPD 2.0`, `DBAASP`, `DRAMP`, `CAMPr4`).
- **Categorización:** Normaliza registros en `Dual AMP+ACP`, `ACP`, `AMP` y `Hemolytic/Toxic`, precalculando en lote 19 descriptores del Módulo 1.

### 2. Vecinos Más Cercanos (`k-NN`) y Homología de Secuencia
- **Distancia Fisicoquímica (`descriptor_distance`):** Ajusta `StandardScaler` **exclusivamente sobre la base de datos de referencia** (sin fuga de escala por consulta) y aplica `sklearn.neighbors.NearestNeighbors` (`euclidean`, `cosine` o `manhattan`).
- **Identidad Global (`sequence_identity_pct`):** Porcentaje exacto de residuos alineados idénticos mediante Needleman-Wunsch (`Bio.Align.PairwiseAligner`), acompañado de la **distancia de edición exacta de Levenshtein**.

### 3. Mapas Topológicos y Detección de `UnexploredHotspot`
- **Proyección Continua 2D:** `UMAP` con `fit` congelado sobre la bóveda y `transform` sobre el pool activo (sin deriva de coordenadas al filtrar generaciones; respaldo automático a `t-SNE`/`PCA`).
- **Estimación Continua KDE + Convex Hull AD (Motor Recomendado):** Calcula una superficie de densidad kernel gaussiana (`scipy.stats.gaussian_kde`) sobre la proyección `UMAP`/`PCA` (opcionalmente enriquecida con embeddings `ESM-2`) restringida al interior del **Convex Hull (`scipy.spatial.ConvexHull`)** de las secuencias reales. Cada hotspot (`KDE-##`) exige soporte mínimo de $\ge 3$ vecinos reales dentro del radio adaptativo de AD, pondera evidencia experimental real (`MIC`, `IC50`, `HC50`) e interpola coordenadas objetivo M1 mediante ponderación inversa a la distancia (IDW).
- **Red Neuronal de Kohonen (`MiniSom`, Clásico):** Entrena una grilla neuronal ($5\times 5$, $6\times 6$ o $7\times 7$) y calcula ocupación (`occupancy_grid`) y potencial bioactivo (`potential_grid`), compatible con envío directo a `st.session_state["infill_target_point"]`.

### 4. Alineamiento Global Múltiple (Estilo Clustal Omega) y Visor RasMol (`src/msa_alignment.py`)
- **Motor Progresivo Global Nativo (`BLOSUM62` + `UPGMA` + Gotoh):** 100% offline y Apache-2.0. Calcula la matriz de distancias globales por pares (Needleman-Wunsch `BLOSUM62`), construye un árbol guía `UPGMA` con ordenamiento óptimo de hojas, alinea progresivamente perfiles mediante DP de Gotoh con penalización afín de *gaps* y aplica refinamiento iterativo secuencia-contra-perfil. Opcionalmente detecta el binario local `clustalo` en `PATH` con degradación automática.
- **Consenso Oficial Clustal y Conservación:** reporta `*` (100% idéntico), `:` (sustitución fuertemente conservada según grupos Gonnet PAM250), `.` (débilmente conservada), secuencia consenso, Matriz de Identidad por Pares (`PIM`) y conservación por columna $C_j = (1 - g_j)\left(1 - \frac{H_j}{\log_2 20}\right)$.
- **Paleta Canónica RasMol (`amino`):** colorea cada residuo con el esquema oficial RasMol (`D/E` rojo `#E60A0A`, `K/R` azul `#145AFF`, `L/V/I` verde `#0F820F`, `F/Y` azul medio `#3232AA`, `W` rosa `#B45AB4`, `H` azul pálido `#8282D2`, `S/T` naranja `#FA9600`, `N/Q` cian `#00DCDC`, `C/M` amarillo `#E6E600`, `A` gris `#C8C8C8`, `G` gris claro `#EBEBEB`, `P` salmón `#DC9682`), con modo **Completo** y **Diferencial**, marcaje dorado para modificaciones `D-aa`/`NNAA`, y exportación a `.aln`, `.fasta`, `.csv` y `.html` (incluidos automáticamente en el paquete `.ZIP` global).

---

## 🧬 Panel 4: Rediseño Dirigido, Mutador Anfipático, Infill NSGA-II y Bucle Cíclico

### 1. Reglas Obligatorias de Diseño
- **Límite de Mutaciones:** Máximo **5 mutaciones simultáneas** por ronda respecto a la secuencia semilla ($1 \le d_{\text{Hamming}} \le \text{max\_mutations} \le 5$).
- **Cero Bloqueos por Defecto:** Ninguna posición o motivo se bloquea automáticamente (`locked_positions = []`). La tabla guía posicional muestra la fase angular ($\delta_i$), $\Delta\phi_{\text{polar}}$, motivos `MERCI` y conservación Zero-Shot `ESM-2` (opcional, no bloqueante) para que el usuario decida manualmente qué posiciones conservar.

### 2. Motor A — Mutador Guiado por Intencionalidad (Muestreo Estratificado $k = 1\dots\text{max\_mut}$)
| Modo de Intencionalidad | Regla Geométrica y Biofísica Aplicada |
| :--- | :--- |
| **1. Incrementar Cationicidad en Cara Polar (`K`/`R`)** | Filtra **exclusivamente** posiciones libres dentro del hemisferio polar ($\Delta\phi_{\text{polar}, i} \le \theta_{\text{polar}}$, defecto $70^\circ$). Reemplaza aniónicos (`D, E`) o polares neutros (`N, Q, S, T, Y, G, H`) por `K`/`R` preservando la anfipaticidad ($\Delta\mu_H \ge -0.04$). |
| **2. Maximizar Anfipaticidad ($\mu_H$)** | Corrige residuos apolares mal ubicados en la cara polar ($\rightarrow$ `K/R`) y residuos polares/cargados atrapados en la cara apolar ($\rightarrow$ `L, I, A, F`). |
| **3. Modular Hidrofobicidad Apolar (Subir `HC50`)** | Suaviza residuos hiper-hemolíticos (`W, F, L, M, Y`) en la cara apolar ($\Delta\phi_{\text{apolar}, i} \le \theta$) hacia alifáticos moderados (`A, V, I`) para superar `HC50 > 120 µM`. |
| **4. Mejorar Vida Media (`t1/2` Cavaco)** | Elimina triptófanos lábiles (`W_flag`) reemplazándolos por `F/L/Y` e introduce `Y` / residuos apolares sin deteriorar la cara polar. |
| **5. Escaneo Diastereomérico (`D-aa` en Cara Apolar)** | Inserta 1–3 D-enantiómeros en posiciones libres de la cara apolar para modular helicidad local, elevar `HC50` e incrementar la resistencia a proteasas preservando la carga. |
| **6. Guía Evolutiva Zero-Shot `ESM-2` (LLR)** | Ejecuta Masked Language Modeling (MLM) real con `facebook/esm2_t6_8M_UR50D` y propone sustituciones evolutivamente plausibles con Log-Likelihood Ratio favorable en posiciones libres. |

### 3. Motor B — Optimizador Evolutivo Discreto de Vanguardia (`SMS-EMOA` / `NSGA-II` / `NSGA-III` + `ESM-2 LLR` + `MAP-Elites`)
Ejecuta optimización evolutiva multiobjetivo **vectorizada por lotes** (`pymoo.core.problem.Problem`, acelerando la inferencia GPU `ESM-2 + ECFP6 + Conformal 90%` en un único pase por generación) bajo dominancia restringida de Deb (`n_ieq_constr = 2`):

- **Motores evolutivos seleccionables:**
  - **`SMS-EMOA` (Recomendado):** selección de supervivencia por **contribución exacta al Hipervolumen ($HV$)**.
  - **`NSGA-II`:** ordenamiento no dominado rápido y *Crowding Distance*.
  - **`NSGA-III`:** direcciones de referencia estructuradas de **Das-Dennis** para frentes bien distribuidos en 4 objetivos.
- **Operadores biofísicos y guiados por PLM:**
  - **Kernel de Mutación Softmax (`ESM-2 LLR` + Dirección Biofísica):** muestrea sustituciones combinando gramática evolutiva (`LLR` de `ESM-2`) y gradiente direccional hacia $(X^*, Y^*)$ con piso de exploración $\epsilon$:
    $$P(a \mid i) = (1 - \epsilon)\,\text{softmax}\!\left(\frac{w_{\text{LLR}}\cdot \text{LLR}_{i,a} + w_{\text{bio}}\cdot s_{\text{bio}}(i, a, \Delta X, \Delta Y)}{\tau}\right) + \frac{\epsilon}{|\mathcal{A}|}$$
    ponderando las posiciones editables por entropía de Shannon `ESM-2` (sin bloqueos automáticos).
  - **Cruce Epistático por Caras Helicoidales:** recombina la **cara polar** de un progenitor con la **cara apolar** del otro preservando motivos helicoidales $(i, i+3)/(i, i+4)$, complementado con **reparación guiada por calidad** y **warm-start** informado (35% de la generación 0).
  - **Alfabeto Químico SPPS Opcional:** permite co-evolucionar D-aminoácidos (`dK, dR, dL, dF, dV, dA`) y NNAAs (`Orn, Dab, Aib, Nle`) respetando un tope configurable de ediciones no canónicas dentro del máximo de 5 mutaciones.
- **3 Formulaciones Multiobjetivo:**
  1. **Infill 3-Obj:** minimiza $\big(f_1 = \text{dist}_{XY}(s),\; f_2 = d_{\text{Hamming}}(s),\; f_3 = 1 - D_{\text{eff}}(s)\big)$ donde $D_{\text{eff}} = D_{\text{cons}}$ en modo `AD-Guarded`.
  2. **Infill 4-Obj Desacoplado:** minimiza $\big(\text{dist}_{XY},\; d_{\text{Hamming}},\; 1 - \text{Potencia}_{\text{eff}},\; 1 - \text{Seguridad}_{\text{eff}}\big)$ para exponer explícitamente el compromiso **Potencia vs. Hemólisis/Seguridad**.
  3. **Frente Libre 3-Obj (sin diana `XY`):** minimiza $\big(d_{\text{Hamming}},\; 1 - \text{Potencia}_{\text{eff}},\; 1 - \text{Seguridad}_{\text{eff}}\big)$.
- **Restricciones duras de factibilidad:** $g_1(s) \le 0$ (viabilidad funcional M2) y $g_2(s) \le 0$ (desarrollabilidad preclínica + penalización `Out-of-Domain` en `AD-Guarded`).
- **Diagnósticos avanzados de convergencia y diversidad:** curva de **Hipervolumen normalizado ($HV_t$)** por generación con parada temprana opcional por meseta, detección automática de **🏆 *Knee Points*** (distancia ASF al punto utópico en `Rank 1`) y archivo **Calidad-Diversidad `MAP-Elites`** (grilla $5 \times 5$) para evitar colapso a clones.

### 4. Reinyección Cíclica (`Gen_N+1`)
Al pulsar **"🚀 Enviar Mutantes Seleccionados al Módulo 1 (Nueva Generación)"**, los candidatos seleccionados se incorporan a `st.session_state["peptide_pool"]` incrementando `generation = parent.generation + 1` y preservando `parent_id` para continuar el diseño cíclico.

---

## 🔬 Panel 5: Validación Estructural 3D Top-K y Ciclo *Wet-Lab* Active Learning

### 1. Validación Estructural 3D y Descriptores Geométricos Reales (`src/structure_3d.py`)
- **Conectores bajo demanda para finalistas Top-K:**
  - **ESMFold Local GPU/CPU (`facebook/esmfold_v1`):** ejecución local en `transformers` (`fp16` en ESM + trunk `fp32` con *chunking* en CUDA) y caché en disco (`data/cache/structures_3d/`).
  - **ESMFold API Remota** (`https://api.esmatlas.com/foldSequence/v1/pdb/`) con caché en disco.
  - **Importación directa de archivos `.pdb`** generados en **PEP-FOLD4** (sensible a pH y fuerza iónica), **AlphaFold3** o **ColabFold**.
  - **Hélice Alfa Idealizada 3D (`Idealized_AlphaHelix_3D_Fallback`):** constructor determinista offline con átomos `N, CA, C, O, CB` y quiebre por Prolina, etiquetado explícitamente como respaldo idealizado.
- **Ecuaciones geométricas calculadas directamente sobre coordenadas 3D del PDB:**
  - **Momento Hidrofóbico 3D (`3D-HM`):** proyectando cada cadena lateral ($C_\beta$, o $C_\alpha$ en Gly) en el plano perpendicular al eje principal de inercia del péptido ($\hat{\mathbf{r}}_{\perp, i}$):
    $$\mathbf{v}_{\text{3D-HM}} = \frac{1}{N}\sum_{i=1}^{N} H_i\,\hat{\mathbf{r}}_{\perp, i}, \qquad \text{3D-HM} = \|\mathbf{v}_{\text{3D-HM}}\|$$
  - **Radio de Giro ($R_g$, Å):**
    $$R_g = \sqrt{\frac{1}{N}\sum_{i=1}^{N} \|\mathbf{r}_{C_\alpha, i} - \bar{\mathbf{r}}_{C_\alpha}\|^2}$$
  - **Contenido helicoidal $\alpha$ 3D (`%`):** asignación geométrica sobre distancias reales $d(C_{\alpha, i}, C_{\alpha, i+3}) \in [4.3, 5.95]\,\text{\AA}$ y $d(C_{\alpha, i}, C_{\alpha, i+4}) \in [5.2, 7.0]\,\text{\AA}$ (sin requerir binario externo DSSP).
  - **Distancia extremo-a-extremo ($d_{\text{EE}}$, Å)**, **razón anfipática 3D** y **`pLDDT` medio** (extraído de los *B-factors* en modelos predictivos reales), con advertencias explícitas para D-aminoácidos y NNAAs.
- **Visualización:** Visor molecular interactivo **`py3Dmol`** + traza 3D offline en **`Plotly`** con el vector `3D-HM` superpuesto y descarga del `.pdb`.

### 2. Active Learning Multiobjetivo, Consolidación *Wet-Lab* y Optimización Bayesiana (`src/active_learning.py`)
- **Selección diversa de lotes de síntesis (`rank_candidates_active_learning`):** combina explotación conservadora ($D_{\text{cons}}$), incertidumbre epistémica (ancho de intervalos Conformales 90%), penalización `Out-of-Domain` y selección codiciosa **MaxMin** en espacio de embeddings para maximizar la cobertura química del lote de laboratorio:
  $$\text{Acquisition}(x) = (1 - \beta)\,D_{\text{cons}}(x) + \beta\,\overline{U}_{\text{conf}}(x) - \lambda_{\text{OOD}}\cdot \mathbb{I}[\text{OOD}(x)]$$
- **Ingesta *Wet-Lab* multi-blanco y consolidación (`data/wetlab_assays.duckdb`):**
  - Soporta **Formato Largo Multi-Blanco** (`assay_type` $\in$ `MIC`, `IC50_TUMOR`, `CC50_HEALTHY` para PBMCs/células sanas y `HC50` para eritrocitos hRBC, preservando cada cepa/línea celular en `target_name`) y **Formato Resumen** (`mic_um`, `ic50_um`, `cc50_healthy_um`, `hc50_um`), con soporte para rangos (`4-8`), inecuaciones (`>128`) y conversión automática $\mu\text{g/mL} \rightarrow \mu\text{M}$.
  - Consolida hacia `PeptideVaultDB` mediante **media geométrica** para potencia y **techo conservador humano** para seguridad:
    $$\text{GM-MIC} = \exp\left(\frac{1}{m}\sum_{k=1}^{m}\ln(\text{MIC}_k)\right), \qquad S_{\text{seguro}} = \min\left(\text{HC}_{50,\text{hRBC}},\; \text{CC}_{50,\text{PBMCs}}\right)$$
- **Optimización Bayesiana Multiobjetivo (`Optuna NSGAIISampler`):** `suggest_bayesian_descriptor_targets` entrena modelos sustitutos ponderando resultados experimentales *wet-lab* y propone coordenadas objetivo no dominadas (`BO-##`) enviables en un clic al Motor B del Panel 4.

---

## 📦 Gestión de Proyectos, Verificación Silenciosa del Sistema y Reporte Global (`PDF` + `ZIP`)

- **Identificación del Proyecto:** El nombre de la sesión/proyecto activo se muestra permanentemente en la esquina superior derecha junto al conteo del pool visible y el plan de direccionamiento.
- **Empezar de 0 / Nueva Sesión:** Permite reiniciar limpiamente generaciones, pool (en blanco o con controles de referencia `C0–C4`), selecciones y cachés analíticos sin alterar la bóveda local.
- **Control granular del Pool Activo:** Desde la barra lateral se puede activar/desactivar cada generación (`Gen_#`), resaltar secuencias específicas en todos los gráficos, renombrar candidatos, **eliminar secuencias seleccionadas** o **crear un nuevo pool independiente** desde la selección.
- **Verificación Interna del Sistema (`✅ Controles del Sistema: OK`):** Un botón verde compacto en el pie de la barra lateral verifica automáticamente en tiempo real la exactitud numérica y las reglas de exclusión contra los controles internos de calibración (`C0` negativo y `C1–C4` positivos), desplegando un panel oculto de diagnóstico técnico solo cuando el usuario decide consultarlo.
- **Exportador Global (`src/report_exporter.py`):** Genera simultáneamente un **Informe Ejecutivo `.pdf`** (`reportlab` + figuras a 240 DPI en `matplotlib` con tablas M1/M2/3D/k-NN/*Wet-Lab*, ruedas helicoidales, espacio químico y modelos 3D) y un **Paquete Comprimido `.zip`** con el PDF, una **copia HTML interactiva 100% offline de cada panel (`paneles_html/index.html`, Módulos 1–3 y Paneles 4–5 con `plotly.min.js` local embebido)**, todas las tablas `.csv`, gráficos `.png`/`.html`, modelos `.pdb` y la instantánea `sesion_reproducible.json`.

---

## 📜 Licencia, Derechos de Autor y Citación Científica

- **Autoría:** Germán Alberto Téllez Ramirez ([ORCID: 0000-0002-3057-9290](https://orcid.org/0000-0002-3057-9290)), Corporación Universitaria Empresarial Alexander Von Humboldt.
- **Licencia del Código Fuente:** **Apache License, Version 2.0** (`LICENSE` y `NOTICE`). Todas las dependencias Python obligatorias y opcionales son de licencia permisiva compatible con Apache-2.0.
- **Aviso sobre Modelos y Bases de Terceros:** Los pesos opcionales de `facebook/esmfold_v1` (Meta AI) se descargan bajo demanda desde HuggingFace bajo licencia **`CC-BY-NC-4.0`** (uso no comercial); las bases de datos externas (`DBAASP`, `DRAMP`, `APD3`, `CancerPPD 2.0`) y los conectores CLI opcionales mantienen los derechos de autor de sus respectivos autores. Consultar `CITATION.cff`, `CITATIONS.md` y `THIRD_PARTY_NOTICES.md`.
