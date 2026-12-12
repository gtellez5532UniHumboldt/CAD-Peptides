# Informe de Referencia Técnica — Módulo 3: Bóveda Analítica DuckDB, Topología del Espacio Químico y Alineamiento Múltiple (MSA)

El **Módulo 3** resuelve el contraste de los candidatos diseñados en **CAD-Peptides** frente a repositorios experimentales públicos y ensayos locales, cuantificando similitud fisicoquímica y homología de secuencia, proyectando la topología del espacio químico para detectar bolsillos bioactivos subexplorados dentro del Dominio de Aplicabilidad y ejecutando alineamientos globales múltiples con anotación cromática estructural. Dentro del ciclo **Design–Build–Test–Learn (DBTL)**, este módulo cumple un doble papel estratégico: alimenta de secuencias de referencia y evidencia experimental (`MIC`, `IC50`, `HC50`) al entrenamiento conformal del **Módulo 2**, y transfiere tanto vecinos de bases de datos al `peptide_pool` como coordenadas objetivo `UnexploredHotspot` (`st.session_state["infill_target_point"]`) hacia el **Motor B** del **Panel 4** para dirigir la mutagénesis evolutiva hacia zonas vacías confiables.

| Campo | Detalle |
| :--- | :--- |
| **Módulos / archivos fuente** | [`src/database_mod3.py`](../src/database_mod3.py) (fachada), [`src/vault/store_duckdb.py`](../src/vault/store_duckdb.py), [`src/vault/sync_clients.py`](../src/vault/sync_clients.py), [`src/vault/chemspace.py`](../src/vault/chemspace.py), [`src/vault/plots.py`](../src/vault/plots.py), [`src/msa_alignment.py`](../src/msa_alignment.py) (fachada), [`src/msa/engine.py`](../src/msa/engine.py), [`src/msa/viz.py`](../src/msa/viz.py) |
| **Interfaz UI / CLI** | [`ui/pages/m3_database.py`](../ui/pages/m3_database.py), [`ui/sections/m3_sync_and_vault.py`](../ui/sections/m3_sync_and_vault.py), [`ui/sections/m3_topology_and_msa.py`](../ui/sections/m3_topology_and_msa.py); script de sincronización masiva [`scripts/update_peptide_vault.py`](../scripts/update_peptide_vault.py) |
| **Entradas principales** | `peptide_pool`, archivos locales en `data/dbs_raw/` (`.csv`, `.tsv`, `.fasta`, `.fa`), APIs remotas (`DBAASP v3`, `APD3`, `CancerPPD 2.0`, `DRAMP`), archivos subidos por el usuario, `targeting_mode` y descriptores M1 seleccionados |
| **Salidas principales** | Almacén `data/peptide_vault.duckdb` (tabla `reference_peptides`), `List[NeighborHit]`, proyección 2D (`proj_df`), `List[UnexploredHotspot]` (`KDE-##` / `HS-ij`), `infill_target_point`, `MSAResult` (`PIM`, consenso Clustal, conservación) y exportaciones `.aln`, `.fasta`, `.csv`, `.html` |
| **Dependencias opcionales y fallback** | `duckdb` (respaldo a `sqlite3` en modo WAL); `httpx` (respaldo offline `FALLBACK_REMOTE_RECORDS`); `umap-learn` (respaldo a `t-SNE` o `PCA`); `minisom` (respaldo a grilla inversa `PCA`); binario `clustalo` en `PATH` (respaldo al motor nativo `BLOSUM62` + `UPGMA` Gotoh). La búsqueda de homología actual opera con `Biopython` (`PairwiseAligner`) + Levenshtein sin requerir `MMseqs2` |

---

## 1. Definiciones básicas

### 1.1 Glosario técnico

| Término | Definición técnica | Unidad / Rango |
| :--- | :--- | :--- |
| **Bóveda Analítica (`PeptideVaultDB`)** | Almacén columnar local en `DuckDB` (o `SQLite3` WAL) que indexa péptidos de referencia deduplicados por secuencia y firma química con 19 descriptores del Módulo 1 precalculados en lote. | Tabla `reference_peptides` |
| **Clave `entry_key`** | Identificador primario compuesto `sequence::modification_signature` que distingue un péptido canónico de sus análogos con extremos bloqueados, D-aminoácidos o NNAAs. | Texto único (`PRIMARY KEY`) |
| **Distancia $k$-NN (`descriptor_distance`)** | Distancia métrica (`euclidean`, `cosine` o `manhattan`) entre el péptido consulta y cada registro de la bóveda en el espacio Z-score de descriptores M1 ajustado exclusivamente sobre la base de datos. | $[0, \infty)$ |
| **Identidad global (`sequence_identity_pct`)** | Porcentaje de residuos idénticos en el alineamiento global Needleman–Wunsch (`Bio.Align.PairwiseAligner`) entre la consulta y el vecino. | $[0.0, 100.0]\%$ |
| **Distancia de Levenshtein** | Número mínimo de inserciones, eliminaciones o sustituciones de un carácter necesarias para transformar la secuencia consulta en la secuencia vecina. | Entero $\ge 0$ (aa) |
| **Proyección `DB-fit congelado`** | Reducción dimensional (`UMAP` o `PCA`) ajustada exclusivamente sobre la matriz de referencia (`db_scaled`) y aplicada luego mediante `.transform()` al pool activo para evitar deriva de coordenadas entre generaciones. | Coordenadas $(x, y) \in \mathbb{R}^2$ |
| **Frontera `ConvexHull` (AD topológico)** | Envolvente convexa geométrica (`scipy.spatial.ConvexHull` + triangulación `Delaunay`) de las secuencias reales proyectadas en 2D que acota el Dominio de Aplicabilidad de los mapas KDE. | Polígono cerrado en $\mathbb{R}^2$ |
| **`UnexploredHotspot`** | Región de baja densidad de secuencias dentro del `ConvexHull` (modo `KDE-##`) o neurona subocupada de Kohonen (modo `HS-ij`) con soporte vecinal real y alto potencial bioactivo interpolado. | Potencial $[0, 1]$, coordenadas M1 |
| **Alineamiento Progresivo Global** | Alineamiento múltiple de secuencias construido por pares de distancias globales (`BLOSUM62`), árbol guía jerárquico `UPGMA`, programación dinámica perfil-perfil de Gotoh y refinamiento iterativo. | `MSAResult` |
| **Matriz de Identidad (`PIM`)** | Matriz simétrica $N \times N$ con el porcentaje de identidad por pares sobre todas las columnas sin doble *gap* del alineamiento múltiple. | $[0.0, 100.0]\%$ |
| **Conservación de Shannon ($C_j$)** | Métrica de conservación por columna del MSA que combina la fracción de ocupación $(1 - g_j)$ con la entropía normalizada de frecuencias de aminoácidos. | $[0, 1]$ ($0\text{–}100\%$) |
| **Esquema RasMol (`amino`)** | Paleta cromática bioquímica canónica de 20 residuos para inspección visual de alineamientos en modos **Completo** y **Diferencial**, con marcaje dorado inferior para D-aa y NNAAs. | HTML/CSS autocontenido |

### 1.2 Entidades de datos clave y contratos

1. **`DatabasePeptideEntry` (`src/models.py`):** registro normalizado que entra en `reference_peptides`. Contiene metadatos (`db_id`, `name`, `sequence`, `source_db`, `activity_category`, `modification_signature`, `target_organisms`), evidencia experimental en $\mu\text{M}$ (`reported_mic_um`, `reported_ic50_um`, `reported_hc50_um`) y los 19 descriptores M1 precalculados (`DB_DESCRIPTOR_COLUMNS`).
2. **`NeighborHit` (`src/models.py`):** resultado individual de `find_nearest_neighbors`, combinando `descriptor_distance`, `sequence_identity_pct`, `levenshtein_distance`, descriptores clave y evidencia experimental del vecino.
3. **`UnexploredHotspot` (`src/models.py`):** semilla topológica (`hotspot_id`, `som_node`, `proj_x`, `proj_y`, `occupancy_count`, `potential_score`, `target_descriptors`, `nearest_known_peptides`, `rationale`) exportable directamente al Panel 4.
4. **`MSASequenceInput` y `MSAResult` (`src/msa/engine.py`):** estructuras de entrada y salida del alineamiento múltiple, portando `non_natural_positions` para el resaltado químico, `aligned_sequences`, `consensus_sequence`, `clustal_symbols`, `column_conservation`, `column_gap_fraction`, `identity_matrix`, `leaf_order`, `clustal_aln_text` y `aligned_fasta_text`.

---

## 2. Detalle metodológico

### 2.1 Flujo operativo integrado del Módulo 3

```mermaid
flowchart TD
    RAW["Archivos data/dbs_raw/ (.csv, .tsv, .fasta)"] --> VAULT["PeptideVaultDB (DuckDB / SQLite WAL)"]
    API["AsyncDatabaseSyncClient (DBAASP v3, APD3, CancerPPD 2.0, DRAMP)"] --> VAULT
    VAULT -->|"Precalculo M1 (19 cols) y deduplicacion entry_key"| DF["DataFrame de Referencia"]

    POOL["Peptide Pool Activo"] --> KNN["find_nearest_neighbors (StandardScaler DB-fit + k-NN + NW + Levenshtein)"]
    DF --> KNN
    KNN -->|"Anadir vecino como semilla"| POOL

    DF --> SUB["Submuestreo Estratificado (<= 1500 regs, 65% evidencia cuantitativa)"]
    SUB --> MAN["Proyeccion 2D (UMAP DB-fit congelado / t-SNE / PCA)"]
    POOL --> MAN

    MAN --> KDE["KDE + ConvexHull AD (o MiniSom SOM)"]
    KDE --> HS["UnexploredHotspot (KDE-## / HS-ij)"]
    HS -->|"infill_target_point"| P4["Panel 4: Motor B (Infill MOEA)"]

    POOL --> MSA["run_global_msa (BLOSUM62 + UPGMA + Gotoh o clustalo CLI)"]
    KNN --> MSA
    MSA --> VIZ["Visor RasMol HTML, PIM, Perfil Shannon y Exportaciones (.aln/.fasta/.csv)"]
```

### 2.2 Bóveda analítica local, normalización y sincronización híbrida

`PeptideVaultDB` ([`src/vault/store_duckdb.py`](../src/vault/store_duckdb.py)) inicializa `data/peptide_vault.duckdb` mediante migraciones versionadas (`apply_migrations`, migrando automáticamente archivos heredados en formato SQLite tras respaldarlos como `.legacy_sqlite.bak`). Cada secuencia ingresada pasa por `_extract_sequence_and_mod_signature`, que invoca el traductor del Panel 0 si detecta guiones o corchetes (`Ac-`, `-NH2`, `[Orn]`, `[dK]`) para generar la clave primaria `entry_key = f"{sequence}::{modification_signature}"`, filtrando longitudes válidas $5 \le L \le 100$.

Durante la normalización y fusión (`ingest_raw_records` y `upsert_entries`):
- **Categorización (`normalize_activity_category`):** asigna una de cuatro clases (`Dual AMP+ACP`, `ACP`, `AMP`, `Hemolytic/Toxic`), evitando falsos positivos ante etiquetas negadas (`NON-HEMO`, `LOW TOX`). En `ON CONFLICT(entry_key) DO UPDATE`, si una entrada `AMP` recibe evidencia `ACP` (o viceversa), se promueve automáticamente a `Dual AMP+ACP`, y los registros cuyo `source_db` comienza por `WetLab` quedan protegidos contra sobrescritura de metadatos.
- **Conversión de unidades (`_safe_float`):** promedia rangos numéricos (p. ej. `4-8` $\rightarrow 6.0$) y, si detecta concentraciones en $\mu\text{g/mL}$, convierte a micromolar usando la masa molecular del péptido:
  $$C_{\mu\text{M}} = \frac{C_{\mu\text{g/mL}} \cdot 1000}{\text{MW}_{\text{Da}}}$$
- **Sincronización asíncrona (`AsyncDatabaseSyncClient`, [`src/vault/sync_clients.py`](../src/vault/sync_clients.py)):** utiliza `httpx.AsyncClient` para consultar:
  1. **DBAASP v3** (`https://dbaasp.org/peptides`, filtrando `complexity.value = "monomer"` y descargando fichas individuales `/peptides/{id}` con `Semaphore(8)`): `_format_dbaasp_sequence` convierte residuos en minúsculas a anotación D-aminoácido `[dX]` y agrega `Ac-` / `-NH2`; `_extract_dbaasp_target_activities` y `_extract_dbaasp_hemolytic_activities` calculan la mediana de `MIC`, `IC50` tumoral y `HC50` eritrocitaria.
  2. **APD3 / APD6** (`naturalAMPs_APD2024a.fasta`), **CancerPPD 2.0** (`natural.fasta` y opcional `modified.fasta`) y **DRAMP 3.0** (`DRAMP_Antimicrobial_amps.fasta`).
  3. **Respaldo offline y CLI masivo:** ante ausencia de red o de `httpx`, `sync_all_async` activa `FALLBACK_REMOTE_RECORDS` (6 registros verificados con $\text{MIC}/\text{IC}_{50}/\text{HC}_{50}$). Adicionalmente, [`scripts/update_peptide_vault.py`](../scripts/update_peptide_vault.py) descarga por lotes $600$ fichas completas de DBAASP v3 ($350$ `Mammalian Cell` y $250$ `Cancer`), APD3, CancerPPD 2.0 y DRAMP, guarda instantáneas en `data/dbs_snapshots/`, ingesta en `PeptideVaultDB` y reentrena `ConformalPLMPredictorSuite`.

### 2.3 Búsqueda $k$-NN estandarizada y homología de secuencia

La función `find_nearest_neighbors` ([`src/vault/chemspace.py`](../src/vault/chemspace.py)) evalúa simultáneamente similitud fisicoquímica y homología sobre el $100\%$ de la bóveda:
1. **Estandarización sin fuga de escala:** ajusta `StandardScaler` únicamente sobre la matriz `db_mat` de la bóveda ($\bar{x}_{\text{DB}}, \sigma_{\text{DB}}$) y transforma el vector consulta `q_vec` con esos parámetros congelados antes de consultar `sklearn.neighbors.NearestNeighbors(metric=metric)` (`euclidean`, `cosine` o `manhattan`).
2. **Homología global y distancia de edición:** sobre los $k$ vecinos recuperados calcula `compute_levenshtein_distance` (programación dinámica exacta en $O(nm)$) y `compute_pairwise_identity_pct` mediante `Bio.Align.PairwiseAligner` configurado en modo `"global"` (`match_score=1.0`, `mismatch_score=0.0`, `open_gap_score=-0.5`, `extend_gap_score=-0.2`). *(Nota de implementación: aunque la especificación maestra contempla `MMseqs2` como acelerador externo opcional, la versión actual del módulo ejecuta la homología directamente en Python/Biopython sin requerir el binario `mmseqs`.)*

### 2.4 Topología 2D (`UMAP` congelado), KDE acotado al Convex Hull y Kohonen SOM

Cuando la bóveda supera $1{,}500$ entradas, `_stratified_subsample_vault_df` selecciona un subconjunto estratificado de hasta $1{,}500$ péptidos reservando hasta el $65\%$ para registros con evidencia cuantitativa (`MIC`/`IC50`/`HC50`) o `WetLab` y completando el resto de forma proporcional por `activity_category`.

#### Motor 1: Proyección continua y detección KDE + Convex Hull (`compute_kde_embedding_hotspots`)
1. **Matriz de entrada:** toma los descriptores M1 seleccionados (`DEFAULT_KNN_FEATURES` por defecto); si `use_plm_embeddings=True`, concatena las primeras $n_{\text{PCA}} \le 16$ componentes principales de los embeddings `ESM-2` (320d).
2. **Proyección `DB-fit congelado`:** estandariza con `StandardScaler` ajustado en `db_mat` y proyecta con `umap.UMAP(n_components=2, n_neighbors=min(15, max(4, n//4)), min_dist=0.22)` ajustado solo sobre `db_scaled`, transformando luego `pool_scaled` con `.transform()` (respaldo automático a `t-SNE` en `compute_2d_manifold_projection` o `PCA`).
3. **Frontera AD y densidad kernel:** añade un *jitter* mínimo $\mathcal{N}(0, 10^{-6})$ para evitar degeneración colineal, construye `ConvexHull` y `Delaunay` sobre las coordenadas de la bóveda y evalúa `scipy.stats.gaussian_kde` sobre una grilla de $32 \times 32$ puntos con un margen del $8\%$, normalizando la densidad $\tilde{\rho}_g \in [0, 1]$ dentro del hull.
4. **Potencial ponderado por evidencia y soporte vecinal:** calcula la mediana de distancia $k$-NN en 2D ($\tilde{d}_{k\text{-NN}}$) y define el radio de soporte adaptativo $r_{\text{sup}} = \max(0.25,\; 2.25 \cdot \tilde{d}_{k\text{-NN}})$. Todo nodo de la grilla dentro del hull exige al menos `min_neighbors = 3` registros reales dentro de $r_{\text{sup}}$. El peso de evidencia experimental $E_i \in [-1.0, 1.35]$ de cada vecino (penalizando `Hemolytic/Toxic` o $\text{HC}_{50} < 60\;\mu\text{M}$ y premiando $\text{MIC} \le 8\;\mu\text{M}$, $\text{IC}_{50} \le 15\;\mu\text{M}$ y $\text{HC}_{50} \ge 120\;\mu\text{M}$ según `targeting_mode`) se interpola mediante ponderación inversa a la distancia (IDW, $w_k = (d_k + 10^{-3})^{-1}$):
   $$P_{\text{KDE}}(g) = 0.40\,(1 - \tilde{\rho}_g) + 0.15\,\min\!\left(1,\; \frac{d_{\min}(g)}{\max(0.15,\; 0.55\,\tilde{d}_{k\text{-NN}})}\right) + 0.45\,\text{clip}\!\left(\frac{E_{\text{IDW}}(g) + 0.4}{1.6},\; 0,\; 1\right)$$
   Si $E_{\text{IDW}}(g) \le 0.15$, el potencial se atenúa por $\times 0.35$. Se seleccionan hasta `max_hotspots = 8` bolsillos (`KDE-01`..`KDE-08`) con $P_{\text{KDE}} \ge 0.50$, $\tilde{\rho}_g \le 0.65$, $d_{\min} \ge 0.18\,\tilde{d}_{k\text{-NN}}$, separación mínima $\max(0.20,\; 0.65\,\tilde{d}_{k\text{-NN}})$ y coordenadas M1 interpoladas por IDW dentro del régimen biofísico válido ($2.0 \le Q_{7.4} \le 11.0$, $\mu_H \ge 0.32$).

#### Motor 2: Mapa Autoorganizado de Kohonen (`compute_som_grid_analysis`)
Entrena `MiniSom` sobre la grilla configurable ($5\times 5$, $6\times 6$ por defecto o $7\times 7$) con `sigma=1.2`, `learning_rate=0.45`, inicialización `pca_weights_init` y `num_iterations=350` (respaldo a grilla inversa `PCA` si `minisom` no está instalado). Combina potencial intrínseco del prototipo neuronal ($55\%$) y promedio de evidencia de las celdas vecinas $3 \times 3$ ($45\%$), extrayendo hasta $8$ nodos `HS-ij` con ocupación $\le 1$, vecindario activo, potencial $\ge 0.52$, $3.0 \le Q_{7.4} \le 10.0$ y $\mu_H \ge 0.42$.

### 2.5 Alineamiento Global Múltiple (`BLOSUM62` + `UPGMA` + Gotoh) y conservación

El motor `run_global_msa` ([`src/msa/engine.py`](../src/msa/engine.py)) implementa un algoritmo progresivo global 100% *offline* (y conector opcional al binario local `clustalo` con `--outfmt=fa --force --auto` [15]):

1. **Matriz de distancias y árbol guía `UPGMA`:** calcula las identidades globales por pares usando `PairwiseAligner` con `BLOSUM62` (`open_gap_score=-10.0`, `extend_gap_score=-0.5`), define $d_{ij} = 1 - \text{Id}_{\text{NW}}(i, j)$, agrupa jerárquicamente mediante `scipy.cluster.hierarchy.linkage(method="average")` y aplica `optimal_leaf_ordering` para ordenar las hojas por similitud evolutiva.
2. **Alineamiento perfil-perfil con programación dinámica de Gotoh:** representa cada subperfil como matriz de composición $\mathbf{C} \in \mathbb{R}^{L \times 21}$ (20 aminoácidos + índice de *gap* `GAP_IDX=20`). La puntuación entre la columna $i$ del perfil $A$ y la columna $j$ del perfil $B$ combina la forma bilineal `BLOSUM62` [14] y la penalización por *gaps* internos (`internal_gap_pen = -1.0`):
   $$S_{ij} = \mathbf{a}_i^\top \mathbf{B}_{62} \mathbf{b}_j + \text{pen}_{\text{int}}\!\left(g_{A,i}(1 - g_{B,j}) + (1 - g_{A,i})g_{B,j}\right)$$
   escalando las penalidades afines de apertura (`gap_open = -10.0`) y extensión (`gap_extend = -1.0`) por la fracción de ocupación $(1 - g)$ en las matrices DP de tres estados ($M, I_x, I_y$).
3. **Refinamiento iterativo (*Sum-of-Pairs*):** extrae cada secuencia según el orden del árbol guía y la realinea contra el perfil restante mediante Gotoh, aceptando el cambio si mejora estrictamente el puntaje *Sum-of-Pairs* `BLOSUM62` (`gap_pen = -2.0`).
4. **Conservación y Matriz de Identidad por Pares (`PIM`):**
   - Para cada columna $j$ con fracción de *gaps* $g_j$ y frecuencias no-*gap* $p_{a,j}$:
     $$H_j = -\sum_{a} p_{a,j}\log_2(p_{a,j}), \qquad C_j = (1 - g_j)\cdot\max\!\left(0,\; 1 - \frac{H_j}{\log_2 20}\right)$$
   - Asigna símbolos oficiales Clustal cuando $g_j = 0$: `*` ($100\%$ idéntico), `:` (todos los residuos pertenecen a un mismo grupo de similitud fuerte `CLUSTAL_STRONG_GROUPS`) y `.` (grupo débil `CLUSTAL_WEAK_GROUPS`).
   - La `PIM` calcula $\text{PIM}_{ij} = \frac{100 \cdot \text{matches}_{ij}}{\text{compared}_{ij}}$ excluyendo posiciones con doble *gap* (`-` frente a `-`).

---

## 3. Detalle de las características y funcionalidades

### 3.1 Funcionalidades y parámetros configurables con valores por defecto

| Funcionalidad | Función / Clase | Parámetros principales y valores por defecto |
| :--- | :--- | :--- |
| **Bóveda DuckDB / SQLite** | `PeptideVaultDB` | `db_path=data/peptide_vault.duckdb`, `raw_dir=data/dbs_raw/`, `19` columnas en `DB_DESCRIPTOR_COLUMNS`, `force_recalculate=False`, `enrich_existing=False` |
| **Sincronización API / Local** | `AsyncDatabaseSyncClient.sync_all_blocking` | `max_remote_records=30`, `enable_dbaasp=True`, `enable_apd3=False`, `enable_cancerppd=False`, `enable_dramp=False`, `dbaasp_offset=0`, `fetch_dbaasp_cards=True`, `timeout_sec=6.0` (UI: `12.0`) |
| **Búsqueda $k$-NN + Homología** | `find_nearest_neighbors` | `k=10` (UI `3–25`), `metric="euclidean"` (`euclidean`, `cosine`, `manhattan`), `feature_cols=DEFAULT_KNN_FEATURES` (`8` descriptores) |
| **Proyección 2D y KDE-Hull** | `compute_2d_manifold_projection`, `compute_kde_embedding_hotspots` | `method="umap"` (`("umap", "tsne", "pca")` en proyección 2D; `("umap", "pca")` en KDE-Hull), `max_db_points=1500`, `use_plm_embeddings=False`, `grid_resolution=32`, `min_neighbors=3`, `max_hotspots=8`, `random_state=42` |
| **Kohonen SOM** | `compute_som_grid_analysis` | `grid_size=(6, 6)` (UI `5`, `6`, `7`), `num_iterations=350`, `sigma=1.2`, `learning_rate=0.45`, `max_db_points=1500` |
| **Alineamiento Global MSA** | `run_global_msa` | `backend="progressive_blosum62"` (`progressive_blosum62`, `clustalo_cli`), `order_by_guide_tree=True`, `refine_iterations=1` (límite interactivo UI: `45` secuencias; vecinos $k$-NN por defecto `6`) |

### 3.2 Visualizaciones, esquema cromático RasMol y formatos I/O

1. **Gráfico $k$-NN vs. Homología (`plot_knn_distance_comparison`):** dispersión interactiva de distancia Z-score M1 frente a `%` de identidad global coloreada por categoría de actividad (`Dual AMP+ACP` `#10B981`, `ACP` `#8B5CF6`, `AMP` `#3B82F6`, `Hemolytic/Toxic` `#EF4444`).
2. **Mapas topológicos (`plot_chemical_space_manifold_2d`, `plot_kde_chemical_space_hotspots`, `plot_som_kohonen_map`):** superponen los registros de la bóveda, la envolvente `ConvexHull` (`#38BDF8`), los contornos de densidad o potencial KDE, el pool activo con estrellas sincronizadas para selección en UI y diamantes `KDE-##` o celdas `HS-ij`.
3. **Visor RasMol (`render_rasmol_alignment_html`):** renderiza HTML/CSS *offline* en modo **Completo** (`full`) o **Diferencial** (`diff`, sustituyendo residuos idénticos a la referencia por `·`), aplicando la paleta oficial RasMol (`amino`) [16] (`D/E` `#E60A0A`, `K/R` `#145AFF`, `L/V/I` `#0F820F`, `F/Y` `#3232AA`, `W` `#B45AB4`, `H` `#8282D2`, `S/T` `#FA9600`, `N/Q` `#00DCDC`, `C/M` `#E6E600`, `A` `#C8C8C8`, `G` `#EBEBEB`, `P` `#DC9682`), resaltando D-aa/NNAAs con borde inferior dorado (`#FACC15`) e incluyendo fila de símbolos Clustal (`* : .`), secuencia consenso y barras de conservación Shannon.
4. **Heatmaps MSA y exportaciones:** `plot_msa_identity_matrix` (`PIM` ordenada por el árbol guía UPGMA), `plot_msa_conservation_profile` y botones de descarga directa para `.aln` (formato CLUSTAL W/Omega en bloques de 60 columnas), `.fasta` (Aligned FASTA), `.csv` (matriz `PIM`) y `.html` (visor RasMol autocontenido).
5. **Contratos de integración DBTL:** la importación desde $k$-NN crea un `PeptideRecord` con `generation=0` y `origin_module="Mod3_<source_db>"` enriquecido con M1/M2; la selección de un `UnexploredHotspot` escribe `chosen_hs.target_descriptors` en `st.session_state["infill_target_point"]` y permite saltar directamente al Panel 4 (`ui/pages/p4_mutator.py`).

---

## 4. Fundamentos teóricos y científicos (con soportes)

1. **Estandarización histórica de repositorios AMP/ACP y sensibilidad química:** Los repositorios públicos (`DBAASP v3` [1], `DRAMP 3.0` [2], `APD3` [3] y `CancerPPD` [4]) emplean esquemas heterogéneos para reportar concentraciones ($\mu\text{M}$ frente a $\mu\text{g/mL}$), blancos biológicos y modificaciones sintéticas. Normalizar concentraciones por masa molecular y construir claves primarias compuestas `sequence::modification_signature` evita colisiones entre un péptido nativo y su derivado amidado o diastereomérico, preservando la trazabilidad experimental necesaria para entrenar modelos cuantitativos de hemólisis y selectividad en el Módulo 2.
2. **Desacoplamiento entre similitud fisicoquímica y homología de secuencia:** Péptidos antimicrobianos y anticancerígenos funcionales frecuentemente exhiben baja identidad de secuencia primaria (evolución convergente hacia hélices $\alpha$ catiónicas anfipáticas), por lo que búsquedas basadas solo en alineamiento pierden análogos funcionales, mientras búsquedas basadas solo en descriptores pierden información posicional de motivos conservados. Combinar `StandardScaler` ajustado sin fuga sobre la bóveda + `NearestNeighbors` con alineamiento global exacto Needleman–Wunsch (`Biopython` [5]) y distancia de Levenshtein [6] resuelve ambos ejes simultáneamente.
3. **Topología continua acotada al Dominio de Aplicabilidad:** La proyección no lineal `UMAP` [7] preserva tanto vecindarios locales como estructura global del espacio de descriptores; sin embargo, ajustar un nuevo `UMAP` al añadir candidatos mutantes desplaza todas las coordenadas. Congelar el ajuste sobre la bóveda y usar `.transform()` estabiliza el mapa entre generaciones. Asimismo, acotar la estimación de densidad kernel (`KDE` [8], [9]) al interior del `ConvexHull` de secuencias reales y exigir soporte mínimo de vecinos con evidencia experimental evita proponer regiones matemáticas extrapoladas fuera del dominio físico viable, complementando la discretización neuronal clásica de los mapas autoorganizados de Kohonen [10].
4. **Alineamiento global progresivo con perfiles `BLOSUM62` y código cromático RasMol:** En familias cortas de péptidos anfipáticos ($5\text{–}50$ aa), la matriz de sustitución `BLOSUM62` [11] combinada con agrupamiento jerárquico `UPGMA` [12], programación dinámica perfil-perfil con penalización afín de *gaps* de Gotoh [13] y refinamiento iterativo maximiza la alineación de caras polares y apolares conservadas sin depender de binarios externos (con soporte opcional para `Clustal Omega` [15]). La visualización mediante el esquema `amino` de RasMol [16] y la entropía de Shannon [17] facilita identificar inmediatamente qué posiciones soportan mutagénesis dirigida en el Panel 4 sin comprometer el núcleo farmacofórico.

### Soportes bibliográficos

[1] Pirtskhalava, M. et al. (2021). DBAASP v3: database of antimicrobial/cytotoxic activity and structure of peptides as a resource for development of new therapeutics. *Nucleic Acids Research*, 49(D1), D288–D297.

[2] Shi, G. et al. (2022). DRAMP 3.0: an enhanced comprehensive data repository of antimicrobial peptides. *Nucleic Acids Research*, 50(D1), D488–D496.

[3] Wang, G., Li, X., & Wang, Z. (2016). APD3: the antimicrobial peptide database as a tool for research and education. *Nucleic Acids Research*, 44(D1), D1087–D1093.

[4] Tyagi, A. et al. (2015). CancerPPD: a database of anticancer peptides and proteins. *Nucleic Acids Research*, 43(D1), D837–D843.

[5] Cock, P. J. A. et al. (2009). Biopython: freely available Python tools for computational molecular biology and bioinformatics. *Bioinformatics*, 25(11), 1422–1423. (Implementación de `PairwiseAligner` global Needleman–Wunsch: Needleman, S. B., & Wunsch, C. D., 1970, *J. Mol. Biol.*, 48(3), 443–453).

[6] Levenshtein, V. I. (1966). Binary codes capable of correcting deletions, insertions, and reversals. *Soviet Physics Doklady*, 10(8), 707–710.

[7] McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. *arXiv:1802.03426*.

[8] Silverman, B. W. (1986). *Density Estimation for Statistics and Data Analysis*. Chapman & Hall / CRC.

[9] Virtanen, P. et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python (`scipy.stats.gaussian_kde`, `scipy.spatial.ConvexHull`, `scipy.cluster.hierarchy`). *Nature Methods*, 17, 261–272.

[10] Kohonen, T. (1990). The self-organizing map. *Proceedings of the IEEE*, 78(9), 1464–1480. (Implementado en Python mediante `MiniSom`, Vettigli, G.).

[11] Henikoff, S., & Henikoff, J. G. (1992). Amino acid substitution matrices from protein blocks (`BLOSUM62`). *Proceedings of the National Academy of Sciences (PNAS)*, 89(22), 10915–10919.

[12] Sokal, R. R., & Michener, C. D. (1958). A statistical method for evaluating systematic relationships (`UPGMA`). *University of Kansas Science Bulletin*, 38, 1409–1438.

[13] Gotoh, O. (1982). An improved algorithm for matching biological sequences. *Journal of Molecular Biology*, 162(3), 705–708.

[14] Thompson, J. D., Higgins, D. G., & Gibson, T. J. (1994). CLUSTAL W: improving the sensitivity of progressive multiple sequence alignment through sequence weighting, position-specific gap penalties and weight matrix choice. *Nucleic Acids Research*, 22(22), 4673–4680.

[15] Sievers, F. et al. (2011). Fast, scalable generation of high-quality protein multiple sequence alignments using Clustal Omega. *Molecular Systems Biology*, 7, 539. DOI: `10.1038/msb.2011.75`.

[16] Sayle, R. A., & Milner-White, E. J. (1995). RASMOL: biomolecular graphics for all. *Trends in Biochemical Sciences*, 20(9), 374–376.

[17] Shannon, C. E. (1948). A mathematical theory of communication. *Bell System Technical Journal*, 27(3), 379–423.

## 5. Qué elementos se asumen como verdades

La bóveda analítica, el análisis topológico y el alineamiento global del **Módulo 3** se apoyan en supuestos estructurales y de curado de datos que determinan el alcance válido de sus métricas de novedad, vecindad y conservación.

| Supuesto | Categoría | Impacto si se incumple | Mitigación o señal en el software |
| :--- | :--- | :--- | :--- |
| **Calidad y consistencia de reportes experimentales en fuentes externas** | Datos / Curado | Sesgos de cepa, ensayos heterogéneos (`MIC` vs. `IC50` vs. `HC50`) o unidades mal etiquetadas alteran los pesos de evidencia y las categorías asignadas. | `normalize_activity_category` filtra negaciones (`NON-HEMO`), `_extract_dbaasp_target_activities` usa mediana por tipo de blanco y `_safe_float` convierte $\mu\text{g/mL} \rightarrow \mu\text{M}$ usando `MW`. |
| **Representatividad del subconjunto estratificado ($\le 1{,}500$) para topología** | Escalabilidad | Cuando la bóveda supera $1{,}500$ entradas, el submuestreo para `UMAP`/`KDE`/`SOM` puede omitir regiones marginales sin evidencia cuantitativa. | `_stratified_subsample_vault_df` prioriza el $65\%$ para registros con `MIC`/`IC50`/`HC50` o `WetLab`; la búsqueda `k-NN` opera siempre sobre el $100\%$ de la bóveda y la UI informa el submuestreo. |
| **Estabilidad del espacio `UMAP` congelado frente a nuevas adiciones** | Topología ML | Si la bóveda crece drásticamente con familias químicas nuevas, las coordenadas `UMAP` ajustadas sobre una versión previa pierden fidelidad local. | `topo_cache_key` incluye `vault_version` y `pool_sig`, forzando recalculación automática al sincronizar datos o editar el pool activo. |
| **Restricción de interpolación al interior del `ConvexHull`** | Dominio de Aplicabilidad | Extrapolar coordenadas objetivo fuera de la envolvente convexa produce dianas físicamente irrealizables o sin respaldo experimental. | `compute_kde_embedding_hotspots` descarta puntos fuera de `Delaunay` y exige $\ge \text{min\_neighbors}$ (`3`) vecinos reales dentro del radio de soporte $r_{\text{sup}}$. |
| **Suficiencia de $19$ descriptores M1 en la bóveda para similitud y prototipos** | Biofísica | Modificaciones complejas (`D-aa` / `NNAAs`) en la bóveda conservan firma `entry_key`, pero `compute_entry_m1_descriptors` calcula M1 sobre `clean_seq`. | El visor RasMol preserva `non_natural_positions` con marcaje dorado y la proyección KDE permite activar embeddings `ESM-2` (`use_plm_in_kde`). |
| **Alineabilidad global mediante `BLOSUM62` y ordenación `UPGMA`** | Homología / MSA | Péptidos con longitudes muy dispares o de origen no homólogo pueden generar *gaps* terminales amplios que reducen la identidad media (`PIM`). | El algoritmo usa penalización afín de Gotoh, refinamiento iterativo *Sum-of-Pairs* y ordenamiento óptimo de hojas (`optimal_leaf_ordering`), además de `clustalo` opcional. |

En síntesis, el módulo asume que la bóveda funciona como referencia viva calibrada por evidencia experimental real (`DBAASP`, `WetLab`), mientras que toda diana topológica (`UnexploredHotspot`) debe interpretarse como una interpolación local guiada por vecinos reales y nunca como una extrapolación ilimitada fuera de la frontera `ConvexHull`.

---

## 6. Fronteras de uso

La matriz siguiente especifica las condiciones de operación nominal, las zonas de cautela y los límites estrictos codificados en `src/vault/` y `src/msa/`.

| Escenario o entrada | Estado | Límite técnico real en código | Comportamiento esperado o advertencia |
| :--- | :--- | :--- | :--- |
| **Bóveda sincronizada con $\ge 4$ entradas y secuencias de $5\text{–}100$ aa** | Dentro de frontera | `ingest_raw_records` acepta $5 \le L \le 100$; `compute_kde_embedding_hotspots` exige `len(db_df) >= 4` y `UMAP` requiere `n_db >= 6` (`manifold`) o `>= 8` (`KDE`). | Cálculo completo de $k$-NN sobre el $100\%$ de la bóveda, proyección `UMAP` congelada, malla KDE $32\times 32$ acotada al `ConvexHull` y hasta $8$ `UnexploredHotspot`. |
| **Bóveda de gran tamaño ($> 1{,}500$ registros)** | Uso con cautela | `_stratified_subsample_vault_df` acota `UMAP`/`KDE`/`SOM` a `max_db_points = 1500` para mantener latencia interactiva; `k-NN` sigue usando toda la tabla. | La interfaz muestra aviso informativo indicando que `k-NN` busca sobre el $100\%$ mientras `UMAP`/`KDE`/`SOM` proyectan una muestra estratificada de $1{,}500$ péptidos. |
| **Bóveda pequeña o dispersa en `MiniSom` ($N < 3 \cdot n_x \cdot n_y$)** | Uso con cautela | `sparse_db_warning = len(db_df) < (nx * ny * 3)` en `compute_som_grid_analysis`; en `UMAP` con `n_db < 6` cambia a `t-SNE` o `PCA`. | Las descripciones `HS-ij` añaden la nota `[Nota: DB pequeña — validar contra vecindario]` y la proyección cae ordenadamente a `PCA DB-fit`. |
| **Sin conexión a internet o APIs remotas con *timeout* (`DBAASP`/`DRAMP`)** | Uso con cautela | `AsyncDatabaseSyncClient` aplica `timeout_sec=6.0` (`12.0` en UI, `20.0` en script CLI); si `remote_records` queda vacío activa `FALLBACK_REMOTE_RECORDS` ($6$ registros). | La sincronización nunca colapsa; notifica `Fallback local activado` en `last_sync_report` y preserva intactos los registros `WetLab` y locales previos. |
| **Alineamiento múltiple con $> 45$ secuencias o sin `clustalo` en `PATH`** | Uso con cautela | La UI acota el MSA interactivo a las primeras `45` secuencias (`len(msa_inputs) > 45`); `detect_clustalo_binary()` verifica `PATH` y cae a `_align_progressive_blosum62`. | Se muestra aviso de acotamiento a $45$ secuencias y el motor nativo `BLOSUM62 + UPGMA + Gotoh` opera 100% *offline* sin pérdida de formatos de salida. |
| **Secuencias modificadas con NNAAs o D-aa en el motor MSA** | Uso con cautela | `_clean_canonical_sequence` reemplaza símbolos fuera de los 20 aminoácidos estándar por `'A'` para puntuar `BLOSUM62`, conservando `non_natural_positions` aparte. | El alineamiento global alinea el esqueleto canónico y `render_rasmol_alignment_html` señala cada posición modificada con borde dorado `.mod-aa` y tooltip químico. |
| **Menos de $2$ secuencias en MSA, o archivos con paréntesis/longitud fuera de rango** | Fuera de frontera | `render_m3_global_msa` exige `len(msa_inputs) >= 2`; `_flush_fasta` omite entradas con `(` o `)` y `ingest_raw_records` descarta longitudes $< 5$ o $> 100$ aa. | El MSA muestra advertencia y no se ejecuta; las secuencias inválidas o demasiado cortas/largas se omiten durante la ingesta sin corromper la bóveda. |
| **Falta de dependencias opcionales (`duckdb`, `umap-learn`, `minisom`)** | Uso con cautela | `HAS_DUCKDB=False` usa `SQLite3 (WAL)`; `HAS_UMAP=False` usa `t-SNE`/`PCA`; `HAS_MINISOM=False` construye grilla inversa `PCA`. | Degradación transparente con trazabilidad explícita en `backend_name` y `method_label`; para búsqueda de homología no se requiere `MMseqs2` externo. |

---

## 7. Manual de usuario (lógica de negocio)

### 7.1 Prerrequisitos operativos

1. **Almacén local inicializado:** al abrir el Módulo 3 (`ui/pages/m3_database.py`), `get_cached_vault_db()` garantiza que `data/peptide_vault.duckdb` exista e ingesta automáticamente los archivos presentes en `data/dbs_raw/` si la tabla está vacía.
2. **Pool activo para consulta (opcional para sincronizar, obligatorio para $k$-NN y MSA del pool):** contar con al menos un péptido en `peptide_pool` para ejecutar búsqueda de vecinos cercanos y proyección conjunta frente a la bóveda.

### 7.2 Flujo operativo paso a paso en la interfaz y CLI

1. **Auditar y sincronizar la bóveda (`render_m3_vault_metrics_and_sync`):** revisar los contadores superiores (`Total Bóveda`, `Dual AMP+ACP`, `ACP`, `AMP`, `Hemolytic/Toxic`) y el conteo de evidencia cuantitativa (`MIC`, `IC50`, `HC50`). Seleccionar las fuentes (`DBAASP v3`, `APD3 FASTA`, `DRAMP FASTA`, `CancerPPD 2.0`), ajustar lote (`m3_num_sync_limit`, defecto `30`), desplazamiento (`m3_num_sync_offset`) y filtro de blanco DBAASP (`All`, `Mammalian Cell`, `Cancer`), y pulsar **Sincronizar APIs + data/dbs_raw/**. Para poblar masivamente ($600$ fichas DBAASP + `APD3` + `CancerPPD 2.0` + reentrenar la suite conformal del Módulo 2), ejecutar desde terminal:
   ```bash
   python scripts/update_peptide_vault.py
   ```
2. **Importar archivos locales y explorar la tabla (`render_m3_file_import`, `render_m3_vault_explorer`):** subir archivos `.csv`, `.tsv`, `.fasta`, `.fa` o `.txt` indicando fuente y categoría por defecto para precalcular los 19 descriptores M1 en lote; luego filtrar por categoría y fuente en el explorador tabular.
3. **Rastrear vecinos cercanos e incorporar semillas (`render_m3_knn_search`):** elegir el péptido consulta (`knn_query_id_sel`, sincronizado con `selected_peptide_ids`), fijar $k$ (`3–25`, defecto `10`), métrica (`euclidean`, `cosine`, `manhattan`) y descriptores M1 (`DEFAULT_KNN_FEATURES`). Analizar el gráfico de distancia M1 frente a `%` de identidad global y, si se desea usar un referente natural como nueva semilla, seleccionarlo y pulsar **Añadir Vecino Seleccionado al Peptide Pool**.
4. **Explorar la topología 2D y fijar objetivos `UnexploredHotspot` (`render_m3_topology_and_hotspots`):** seleccionar el motor `KDE + Convex Hull AD` (recomendado, con opción `mod3_use_plm_kde` para incorporar embeddings `ESM-2`) o `Kohonen SOM` (grilla $5\times 5$, $6\times 6$ o $7\times 7$), método de proyección (`umap`, `tsne`, `pca`) y variable de color. En la tabla de hotspots resultante (`KDE-##` o `HS-ij`), seleccionar un bolsillo y pulsar **Fijar Punto Objetivo (X*, Y*) en Sesión** para escribir `infill_target_point`, habilitando el botón directo **Abrir Panel 4 (Motor B)**.
5. **Ejecutar el Alineamiento Global Múltiple y exportar (`render_m3_global_msa`):** elegir las generaciones del pool (`mod3_msa_gens_sel`), decidir si incluir los top vecinos $k$-NN (`mod3_msa_inc_knn`, límite `1–15`, defecto `6`) y referencias adicionales de la bóveda, escoger el motor (`progressive_blosum62` o `clustalo_cli`) y el modo visual RasMol (`full` o `diff`), y pulsar **Ejecutar Alineamiento Global (MSA + RasMol)**. Descargar según necesidad `.aln`, `.fasta`, `.csv` (`PIM`) o `.html`.

### 7.3 Interpretación de indicadores y resolución de problemas frecuentes

| Indicador o síntoma en UI | Significado técnico | Acción recomendada |
| :--- | :--- | :--- |
| **`descriptor_distance` baja pero `sequence_identity_pct` baja** | Convergencia biofísica: el vecino tiene propiedades fisicoquímicas M1 muy cercanas pese a distinta secuencia primaria. | Aprovechar el vecino como referencia funcional de la familia o incluirlo en el MSA para identificar residuos análogos por posición helicoidal. |
| **`UnexploredHotspot` (`KDE-##`) con `ocupación=0` y soporte `AD`** | Zona de baja densidad muestral dentro del `ConvexHull` rodeada por $\ge 3$ vecinos reales con alta evidencia experimental positiva. | Fijar sus coordenadas como `infill_target_point` y optimizar variantes desde la semilla más cercana en el Motor B del Panel 4. |
| **Matriz `PIM` con bloques bien definidos** | Las secuencias están ordenadas por el árbol guía `UPGMA` con `optimal_leaf_ordering`, agrupando subfamilias homólogas. | Usar los bloques para seleccionar representantes diversos o detectar clones casi idénticos antes de síntesis. |
| **Aviso `Fallback local activado` tras sincronizar** | `DBAASP`/`DRAMP` no respondieron dentro del *timeout* o no hubo conexión; se cargaron los $6$ registros de respaldo. | Verificar conectividad o descargar manualmente los `.fasta`/`.csv` en `data/dbs_raw/` y pulsar **Recalcular Descriptores M1 en Lote**. |
| **Botón `Abrir Panel 4 (Motor B)` no visible** | Todavía no se ha guardado ningún diccionario objetivo en `st.session_state["infill_target_point"]`. | Seleccionar un `KDE-##` o `HS-ij` en el selector de hotspots y pulsar **Fijar Punto Objetivo (X*, Y*) en Sesión**. |

---

## 8. Interrelación con los demás módulos

El Módulo 3 articula la memoria experimental de **CAD-Peptides** (`PeptideVaultDB`) con la exploración geométrica del espacio químico y el análisis evolutivo comparativo entre generaciones.

| Dirección | Módulo enlazado | Contrato / artefacto exacto | Propósito en el ciclo DBTL |
| :--- | :--- | :--- | :--- |
| **Upstream** | [Panel 0 — Ingesta y Química](00_panel0_ingesta_quimica.md) | `parse_modified_sequence_string` y `PeptideRecord` | Traduce anotaciones `Ac-`, `-NH2`, `[dK]` y NNAAs al generar `entry_key` en la bóveda o al convertir un hit $k$-NN en semilla de `Gen_0`. |
| **Upstream** | [Módulo 1 — Descriptores y Desarrollabilidad](01_modulo1_descriptores_desarrollabilidad.md) | `compute_descriptors`, `compute_helical_vector`, `enrich_peptide_record` y `PLOTTABLE_DESCRIPTOR_LABELS` | Precalcula las 19 columnas M1 de `DatabasePeptideEntry` y enriquece cualquier vecino importado al `peptide_pool`. |
| **Bidireccional** | [Módulo 2 — Predicción Funcional Calibrada](02_modulo2_prediccion_funcional_plm_conformal.md) | `PeptideVaultDB.load_dataframe()`, `PLMEmbeddingEngine`, `FilterConfig.targeting_mode` | *Downstream hacia M2:* provee el corpus de entrenamiento y calibración conformal. *Upstream desde M2:* aporta `targeting_mode` y `passes_exclusion_filters` para colorear el pool y ponderar evidencia KDE/SOM. |
| **Downstream** | [Panel 4 — Mutagénesis y Vanguard MOEA](04_panel4_mutagenesis_vanguard_moea.md) | `set_infill_target_point(chosen_hs.target_descriptors)` (`infill_target_point`, `infill_target_version`), `find_nearest_neighbors` | Transfiere coordenadas M1 de `UnexploredHotspot` como diana $(X^*, Y^*)$ al **Motor B** y aporta distancia al vecino más cercano en el **Motor A** (`intention_engine`). |
| **Bidireccional** | [Panel 5 — Validación 3D y Active Learning](05_panel5_validacion_3d_active_learning.md) | `ingest_wetlab_results_to_vault`, `PeptideVaultDB.upsert_entries`, `vault_df`, `_safe_float` | Consolida ensayos *wet-lab* (`MIC`, `IC50`, `HC50`, `CC50`) como registros protegidos `WetLab` en la bóveda y alimenta `suggest_bayesian_descriptor_targets` (`Optuna`). |
| **Bidireccional** | [Panel 6 — Autopilot DBTL y Calibración](06_panel6_autopilot_dbtl_calibracion.md) | `PeptideVaultDB`, `find_nearest_neighbors`, `FamilyCalibrator` | Permite a las campañas autónomas contextualizar la semilla en su vecindario conocido y ajustar residuales familiares sobre registros experimentales de la bóveda. |
| **Transversal** | [Infraestructura, Sesiones, Reportes y UI](07_infraestructura_sesiones_reportes_storage.md) | `AppSessionState` (`vault_db`, `vault_version`, `mod3_topology_cache`, `mod3_last_knn_hits`, `mod3_msa_result`, `infill_target_point`), `invalidate_derived_caches` | Gestiona migraciones DuckDB (`schema_version`), invalida cachés topológicos ante mutaciones del pool e incluye tablas $k$-NN y alineamientos RasMol HTML/ALN en el paquete `.ZIP` del reporte global. |

**Efecto en cascada ante cambios de parámetros:** incrementar `vault_version` tras sincronizar nuevas entradas o ingestar ensayos *wet-lab* invalida automáticamente la caché `load_vault_df_cached` y obliga a recalcular el ajuste `UMAP`/`KDE`/`SOM` y la búsqueda $k$-NN; adicionalmente, sugiere reentrenar `ConformalPLMPredictorSuite` en el **Módulo 2** para incorporar los nuevos registros experimentales. Del mismo modo, cualquier mutación o depuración del `peptide_pool` invoca `invalidate_derived_caches()`, limpiando `mod3_topology_cache`, `mod3_last_knn_hits` y `mod3_msa_result` para evitar que se muestren vecinos o alineamientos desfasados respecto a las generaciones activas.

---
[← Anterior: Módulo 2](02_modulo2_prediccion_funcional_plm_conformal.md) | [Índice de Referencia](README.md) | [Siguiente: Panel 4 →](04_panel4_mutagenesis_vanguard_moea.md)
