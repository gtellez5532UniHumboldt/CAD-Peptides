# Informe de Referencia Técnica — Infraestructura Transversal, Sesiones, Reportes y Almacenamiento

La capa de infraestructura transversal de **CAD-Peptides** desacopla completamente la lógica científica (`src/`) de la interfaz multipágina (`app.py`, `ui/`), garantizando contratos de datos tipados, trazabilidad genealógica completa del ciclo **DBTL** y reproducibilidad bit a bit entre sesiones de usuario. Sus componentes resuelven cinco problemas críticos: (1) la estandarización de objetos de dominio y excepciones entre los siete paneles, (2) la evolución controlada y segura de esquemas analíticos en `DuckDB`/`SQLite3`, (3) la verificación criptográfica SHA-256 de artefactos en disco y el reemplazo progresivo de `pickle` por JSON verificado, (4) la persistencia atómica y compacta de proyectos en Windows (`v2.0`) con bifurcación de *pools*, y (5) la generación de paquetes ejecutivos reproducibles (`PDF`, `ZIP`, gráficos `PNG` a `240 DPI` y copias interactivas `HTML` 100% *offline*).

| Campo | Detalle |
| :--- | :--- |
| **Módulos / archivos fuente** | [`src/models.py`](../src/models.py), [`src/exceptions.py`](../src/exceptions.py), [`src/constants.py`](../src/constants.py), [`src/storage/migrations.py`](../src/storage/migrations.py), [`src/storage/artifacts.py`](../src/storage/artifacts.py), [`src/session_manager.py`](../src/session_manager.py), [`src/reporting/bundle_builder.py`](../src/reporting/bundle_builder.py), [`src/reporting/charts_png.py`](../src/reporting/charts_png.py), [`src/reporting/html_builder.py`](../src/reporting/html_builder.py), [`src/reporting/pdf_builder.py`](../src/reporting/pdf_builder.py), [`src/report_exporter.py`](../src/report_exporter.py) |
| **Interfaz UI / CLI** | [`app.py`](../app.py), [`ui/session_schema.py`](../ui/session_schema.py), [`ui/state.py`](../ui/state.py), [`ui/sidebar.py`](../ui/sidebar.py), [`ui/sidebar_export.py`](../ui/sidebar_export.py), [`ui/components.py`](../ui/components.py), [`ui/pages/`](../ui/pages/) $\to$ [`ui/sections/`](../ui/sections/) |
| **Entradas principales** | Estado de sesión `AppSessionState` (`peptide_pool`, `filter_config`, `active_generations`, `selected_peptide_ids`, cachés analíticos), almacenes `DuckDB`/`SQLite3` (`peptide_vault.duckdb`, `wetlab_assays.duckdb`, caché ESM-2) y modelos serializados en disco |
| **Salidas principales** | Sesiones JSON `v2.0` en `data/sessions/*.json`, manifiestos `<artefacto>.sha256.json`, tablas migradas con historial `schema_version`, informe ejecutivo `informe_global_<proyecto>.pdf` y paquete comprimido `paquete_global_<proyecto>.zip` con sitio HTML *offline* |
| **Dependencias opcionales y fallback** | `duckdb` (fallback transparente a `sqlite3` en modo WAL), `reportlab` (habilita exportación PDF; si falta, se advierte en UI sin colapsar la sesión), `plotly` (provee `plotly.min.js` local para HTML *offline*), `matplotlib` (`Agg` a 240 DPI) y `py3Dmol` (opcional en HTML de Panel 5) |

---

## 1. Definiciones básicas

### Glosario técnico

| Término | Definición operativa en la arquitectura |
| :--- | :--- |
| **Contrato de dominio (`PeptideRecord`)** | Estructura `dataclass` maestra que transporta identidad, linaje (`id`, `parent_id`, `generation`, `origin_module`), bloqueos manuales y subreportes químicos, fisicoquímicos, helicoidales, funcionales y de desarrollabilidad. |
| **Jerarquía de excepciones de dominio** | Taxonomía tipada heredada de `PepDesignError` (`SequenceValidationError`, `PredictorUnavailableError`, `ArtifactIntegrityError`, `SchemaMigrationError`) que permite degradación elegante y manejo explícito de fallos de integridad o esquema. |
| **Migración declarativa (`Migration`)** | Unidad inmutable `(version, name, apply)` ejecutada idempotentemente en orden ascendente y auditada en la tabla `schema_version` de cada base `DuckDB`/`SQLite3`. |
| **Manifiesto SHA-256 (`.sha256.json`)** | Archivo compañero que registra el algoritmo/versión de esquema, tipo de artefacto, tamaño en bytes y digest hexadecimal SHA-256 validado en tiempo constante (`hmac.compare_digest`) antes de cualquier carga. |
| **Política *zero-pickle*** | Directriz de seguridad y portabilidad que prohíbe `pickle`/`joblib` en artefactos nuevos (`FamilyCalibrator` en JSON puro `v1`, sesiones en JSON `v2.0`) y exige verificación SHA-256 obligatoria antes de deserializar modelos `joblib` heredados o ML (`ConformalPLMPredictorSuite`). |
| **Sesión compacta v2.0 y escritura atómica** | Formato JSON que omite arreglos derivables (`helical.wheel_points`) reduciendo el tamaño en disco $\sim 60\%$, escrito primero en un archivo temporal `.tmp` con PID y promovido mediante `os.replace` para evitar archivos corruptos ante interrupciones. |
| **Contexto tipado de página (`ActivePageContext`)** | Vista estructurada sobre `st.session_state` (`AppSessionState`) entregada a cada página multipágina de `Streamlit`, evitando accesos dispersos por cadenas literales. |
| **Mutación diferida de *widgets*** | Patrón que registra cambios pendientes en banderas (`_pending_*`) y los aplica en `apply_pending_widget_updates()` antes de instanciar cualquier componente en el siguiente ciclo de ejecución de `Streamlit`. |

### Entidades de datos clave y contratos

- **`src/constants.py`**: Define la tupla ordenada `STANDARD_AAS` con los 20 aminoácidos canónicos, el conjunto inmutable `CLEAN_AA_SET` (`frozenset[str]`) y el mapeo posicional `AA_TO_IDX` (`0..19`) compartido por todos los módulos de secuencia y matrices.
- **`src/exceptions.py`**: Define `PepDesignError(Exception)` y cuatro subclases especializadas:
  - `SequenceValidationError(PepDesignError, ValueError)`: errores sintácticos o químicos en secuencias y monómeros.
  - `PredictorUnavailableError(PepDesignError, RuntimeError)`: ausencia o indisponibilidad de predictores ML/CLI.
  - `ArtifactIntegrityError(PepDesignError, ValueError)`: corrupción, discrepancia SHA-256, ruta fuera de raíz permitida o tipo inválido de artefacto.
  - `SchemaMigrationError(PepDesignError, RuntimeError)`: identificadores SQL inseguros o fallo durante migraciones de esquema.
- **`src/models.py`**:
  - **`PeptideRecord`**: Agrega `id`, `name`, `raw_sequence`, `canonical_sequence`, `parent_id`, `generation`, `origin_module`, `locked_positions` (1-based, vacío por defecto), `notes` y cinco subestructuras: `ChemicalModInfo`, `PhysicochemicalDescriptors`, `HelicalVectorResult` (con `ResidueWheelPoint`), `FunctionalPrediction` y `DevelopabilityReport`. Expone `to_flat_dict()` (proyección tabular para `Pandas`/`Plotly`) y `to_dict()` (diccionario anidado vía `asdict`).
  - **`FilterConfig`**: Reglas de exclusión del Módulo 2 con valores por defecto `min_acp_score=2.5`, `min_amp_prob=0.75`, `max_tox_hemo_sum=0.7`, `min_hc50_um=120.0`, `targeting_mode="MIXED_DUAL"` y `exclude_out_of_domain=True`.
  - Entidades auxiliares entre módulos: `TruncationCandidate`, `DatabasePeptideEntry`, `NeighborHit`, `UnexploredHotspot` y `MutantCandidate`.
- **`ui/session_schema.py`**: Define `AppSessionState` (envoltorio tipado sobre `MutableMapping[str, Any]` compatible con `st.session_state` y diccionarios en pruebas unitarias), `ActivePageContext`, `STATE_DEFAULT_FACTORIES`, `DYNAMIC_WIDGET_PREFIXES` y `DYNAMIC_WIDGET_EXACT_KEYS`.

---

## 2. Detalle metodológico

### Arquitectura transversal de datos, almacenamiento, UI y exportación

```mermaid
flowchart LR
    APP["app.py (st.navigation multipagina)"] --> STATE["ui/state.py + AppSessionState"]
    APP --> SB["ui/sidebar.py + ui/sidebar_export.py"]
    STATE --> CTX["ActivePageContext hacia ui/pages -> ui/sections"]
    CTX --> CORE["Modulos src/ (contratos PeptideRecord y FilterConfig)"]
    CORE --> ERR["src/exceptions.py + src/constants.py"]
    SB --> SES["src/session_manager.py (JSON v2.0 + os.replace)"]
    SB --> REP["src/reporting/bundle_builder.py"]
    REP --> PNG["charts_png.py (Matplotlib 240 DPI)"]
    REP --> PDF["pdf_builder.py (ReportLab A4 Landscape)"]
    REP --> HTML["html_builder.py (6 paginas + plotly.min.js offline)"]
    CORE --> MIG["src/storage/migrations.py (schema_version)"]
    MIG --> DUCK["Almacenes DuckDB / SQLite3 WAL"]
    CORE --> ART["src/storage/artifacts.py (SHA-256 + Path Containment)"]
```

### Subsistema 1: Migraciones versionadas DuckDB / SQLite3 (`src/storage/migrations.py`)

Todos los almacenes analíticos locales comparten un motor declarativo de migraciones que previene derivas de esquema e inyección de identificadores SQL:

1. **Validación estricta de identificadores (`validate_sql_identifier`)**: Verifica cada nombre de tabla y columna contra la expresión regular `^[A-Za-z_][A-Za-z0-9_]*$` y contra una lista blanca explícita (`allowed_tables`). Cualquier incumplimiento lanza `SchemaMigrationError`.
2. **Construcción segura de cláusulas `IN` (`build_in_placeholders`)**: Valida `count >= 1` y genera únicamente marcadores posicionales parametrizados `?, ?, ...`.
3. **Adición idempotente de columnas (`safe_add_columns`)**: Valida tabla, columna y tipo SQL contra `DEFAULT_ALLOWED_SQL_TYPES` (`TEXT`, `INTEGER`, `DOUBLE`, `REAL`, `BOOLEAN`). En `DuckDB` ejecuta `ALTER TABLE ... ADD COLUMN IF NOT EXISTS ...`; en `SQLite3` inspecciona `PRAGMA table_info(...)` y convierte `DOUBLE` a `REAL` automáticamente.
4. **Registro transaccional (`apply_migrations`)**: Garantiza la tabla `schema_version(version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)`, ordena las migraciones pendientes por `version` ascendente, aplica cada función `mig.apply(conn, is_duckdb)` e inserta la marca temporal UTC en formato ISO-8601.

Los tres almacenes que utilizan este motor son:
- **Bóveda de referencia (`src/vault/store_duckdb.py`, `PeptideVaultDB`)**: `data/peptide_vault.duckdb` (o `.sqlite` en modo WAL con `busy_timeout=5000` ms). Ejecuta `_VAULT_MIGRATIONS` (v1: creación de `reference_peptides` e índices `idx_ref_pep_cat` / `idx_ref_pep_src`; v2: compatibilidad `entry_key` y `modification_signature` en SQLite) e incluye migración automática de bases SQLite heredadas con extensión `.duckdb` hacia respaldo `.legacy_sqlite.bak`.
- **Bitácora *wet-lab* (`src/al/wetlab_log.py`, `WetLabAssayLog`)**: `data/wetlab_assays.duckdb`, con `_WETLAB_MIGRATIONS` (v1: tabla `wetlab_assays`; v2: columnas de censura `value_operator`, `is_censored`, multi-blanco `assay_type`, `target_name`, `measured_value_um`, `reported_cc50_healthy_um` y trazabilidad de campaña `campaign_id`, `round_num`, `seed_id`).
- **Caché PLM (`src/embeddings_plm.py`, `EmbeddingDiskCache`)**: ejecuta `_PLM_CACHE_MIGRATIONS` (v1: tablas `esm2_embeddings` y `esm2_zero_shot` indexadas por `(sequence, model_id)`).

### Subsistema 2: Integridad criptográfica de artefactos (`src/storage/artifacts.py`)

El módulo implementa verificación de integridad y contención de rutas previa a cualquier deserialización:

- **Cálculo y registro SHA-256**: `compute_file_sha256` lee el archivo en bloques de $65{,}536\ \text{bytes}$ ($64\ \text{KiB}$). `write_artifact_manifest` genera un manifiesto compañero `<archivo>.sha256.json` (`ARTIFACT_MANIFEST_SCHEMA_VERSION = 1`) con `schema_version`, `artifact_type`, `filename`, `sha256`, `size_bytes`, `created_at_utc` y `metadata`.
- **Verificación en tiempo constante (`verify_artifact_manifest`)**: Comprueba existencia del artefacto y validez sintáctica del manifiesto, valida `artifact_type == expected_type` y compara hashes mediante `hmac.compare_digest` para evitar ataques de temporización, lanzando `ArtifactIntegrityError` ante discrepancias o ausencia del manifiesto cuando `require_manifest=True`.
- **Contención de rutas (`validate_path_within_root`)**: Resuelve simbólicamente `target_path` y `allowed_root` y exige `resolved_target.is_relative_to(resolved_root)`, bloqueando *path traversal*.
- **Política *zero-pickle* y encapsulación controlada de `joblib`**: Los calibradores familiares (`FamilyCalibrator`) y las sesiones (`session_manager.py`) persisten exclusivamente en JSON puro. Para los clasificadores/regresores heredados o de `ConformalPLMPredictorSuite`, `save_verified_joblib` y `load_verified_joblib` exigen verificación previa del manifiesto SHA-256 y comprobación de clase esperada (`isinstance(obj, expected_cls)`).

### Subsistema 3: Persistencia de sesiones v2.0 y bifurcación de pools (`src/session_manager.py`)

El gestor de sesiones implementa un esquema compacto v2.0 compatible retroactivamente con v1.0:

1. **Compactación y reconstrucción determinista**: `_compact_record_dict` vacía `helical.wheel_points` al serializar, reduciendo aproximadamente $60\%$ el peso del JSON. Al cargar (`deserialize_session_state` $\to$ `_reconstruct_peptide_record`), si `wheel_points` está vacío y existe `canonical_sequence`, recalcula el vector helicoidal y las coordenadas de rueda con `compute_helical_vector`; de igual forma, si falta `developability`, la regenera con `compute_developability`.
2. **Escritura atómica en Windows (`save_session_to_file`)**: Normaliza el nombre mediante `_sanitize_session_name` (`[^a-zA-Z0-9_\-\.]+` $\to$ `_`), serializa JSON compacto (`separators=(",", ":")`), escribe en `.<safe_name>.<pid>.tmp` y ejecuta `os.replace(tmp_path, out_path)` con limpieza garantizada en bloque `finally`.
3. **Manipulación y bifurcación de *pools***: `delete_peptides_from_pool` elimina registros por ID devolviendo la lista filtrada y el conteo removido; `fork_pool_from_selection` realiza una copia profunda (`copy.deepcopy`) de las secuencias seleccionadas y permite reiniciar `generation = 0` y `parent_id = None` cuando `reset_to_gen0=True` para iniciar una nueva rama de optimización limpia.

### Subsistema 4: Exportador científico reproducible (`src/reporting/`)

`build_global_report_bundle` (`src/reporting/bundle_builder.py`) compila de forma sincronizada cuatro formatos complementarios a partir de un conjunto de registros, configuraciones y cachés de sesión:

1. **Renderizado rasterizado (`charts_png.py`)**: Configura el backend no interactivo `matplotlib.use("Agg")` y exporta figuras PNG a `240 DPI` sobre fondo blanco (`bbox_inches="tight"`): espacio químico 2D (`render_chemical_space_png`), cuadrantes de viabilidad (`render_viability_quadrants_png`), cuadrícula de hasta $2 \times 2$ ruedas helicoidales (`render_helical_wheels_grid_png`), mapa topológico 2D con frontera Convex Hull (`render_topology_2d_png`) y proyecciones 3D $\text{C}\alpha$ + vector `3D-HM` (`render_structure_3d_png`).
2. **Informe ejecutivo PDF (`pdf_builder.py`)**: Compila un documento **A4 horizontal (*Landscape*)** mediante `ReportLab` (`SimpleDocTemplate`, márgenes $1.3\ \text{cm}$, pie de página con proyecto, fecha UTC y paginación) estructurado en hasta 7 secciones: portada/resumen de criterios M2, tabla de descriptores M1 + secuencias (hasta 30 en cuerpo), tabla funcional y conformal M2, gráficas 2D, ruedas helicoidales, topología M3 + vecinos $k$-NN (hasta 15), validación 3D Top-K y sección de Active Learning + resumen *wet-lab*.
3. **Sitio web HTML 100% *offline* (`html_builder.py`)**: Genera 6 páginas navegables (`index.html`, `modulo_1_descriptores.html`, `modulo_2_funcional.html`, `modulo_3_topologia_knn.html`, `panel_4_mutadores.html`, `panel_5_3d_active_learning.html`) junto con la copia local embebida `paneles_html/plotly.min.js` extraída de `plotly.offline.get_plotlyjs()`. Todas las tablas se escapan contra HTML (`escape=True` / `html.escape`) y los gráficos Plotly operan sin conexión a internet (únicamente el visor opcional `py3Dmol` en Panel 5 requiere red para `3Dmol-min.js`, manteniendo el visor 3D de Plotly adjunto 100% *offline*).
4. **Paquete comprimido ZIP (`bundle_builder.py`)**: Empaqueta en memoria con compresión `ZIP_DEFLATED` el PDF raíz, `paneles_html/`, `tablas/` (CSV divididos para M1, M2, tabla maestra, $k$-NN, 3D, Active Learning y *wet-lab*), `graficos_png/`, `graficos_interactivos_html/`, `modelos_3d_pdb/` (archivos `.pdb` + `resumen_3d.json`), `alineamiento_msa/` (`.aln`, `.fasta`, matriz PIM CSV y `visor_rasmol_offline.html`), `sesion_reproducible.json` y `manifest_reporte.json`.

### Subsistema 5: UI multipágina tipada y gestión reactiva de estado (`app.py`, `ui/`)

- **Enrutamiento perezoso**: `app.py` configura la página en modo `"wide"`, inyecta CSS global (`inject_global_css`), inicializa `AppSessionState`, aplica actualizaciones diferidas (`apply_pending_widget_updates`), renderiza la barra lateral y la cabecera de campaña, y navega entre 8 páginas (`st.Page`) mediante `st.navigation(pages, position="top")`.
- **Cachés de recursos y datos (`ui/state.py`)**: Mantiene `@st.cache_resource` para diccionarios de monómeros, `PeptideVaultDB`, `PLMEmbeddingEngine` (`ESM-2`) y `LocalESMFoldEngine`; y `@st.cache_data(ttl=120)` para `load_vault_df_cached(vault_version)` invalidable al incrementar `vault_version`.
- **Integridad de widgets y sincronización**:
  - `update_selected_peptide_ids` centraliza la selección entre tablas `Plotly`/DataFrames sin provocar reruns redundantes.
  - `invalidate_derived_caches` purga resultados derivados (`mod3_*`, `p4_*`, `p5_al_*`, `prepared_*`) ante cualquier mutación del `peptide_pool`, preservando selectivamente reportes 3D vigentes (`keep_3d_ids`).
  - `apply_pending_widget_updates` y `purge_dynamic_widget_keys` evitan `StreamlitWidgetAlreadyInstantiatedError` y fugas de estado entre proyectos cargados o bifurcados.
  - `capture_undo_snapshot` / `restore_undo_snapshot` y `@st.dialog` (`render_destructive_action_dialog`) protegen acciones irreversibles (`delete_selected`, `restore_controls`, `clear_pool`, `prune_non_viable`) con deshacer inmediato de un paso.

---

## 3. Detalle de las características y funcionalidades

### Tabla de funcionalidades transversales

| Subsistema | Funciones / Clases principales | Garantía técnica |
| :--- | :--- | :--- |
| **Esquemas y contratos** | `PeptideRecord`, `FilterConfig`, `ChemicalModInfo`, `PhysicochemicalDescriptors`, `HelicalVectorResult`, `FunctionalPrediction`, `DevelopabilityReport` | Transferencia tipada pura entre `src/` y `ui/` sin dependencia de Streamlit dentro de `src/`. |
| **Excepciones y constantes** | `PepDesignError` (4 subclases), `STANDARD_AAS`, `CLEAN_AA_SET`, `AA_TO_IDX` | Manejo uniforme de fallos de secuencia, integridad, esquema SQL y predictores opcionales. |
| **Migraciones DB** | `Migration`, `apply_migrations`, `safe_add_columns`, `validate_sql_identifier`, `build_in_placeholders` | Evolución idempotente auditada en `schema_version` y protección contra inyección SQL en DDL dinámico. |
| **Integridad de artefactos** | `write_artifact_manifest`, `verify_artifact_manifest`, `compute_file_sha256`, `validate_path_within_root`, `save_verified_joblib`, `load_verified_joblib` | Verificación SHA-256 en tiempo constante, contención de rutas y erradicación de `pickle` en formatos nuevos. |
| **Sesiones v2.0** | `serialize_session_state`, `deserialize_session_state`, `save_session_to_file`, `load_session_from_file`, `fork_pool_from_selection`, `delete_peptides_from_pool` | Escritura atómica `.tmp` + `os.replace`, compactación $\sim 60\%$, retrocompatibilidad v1.0 y bifurcación de pools. |
| **Reportes globales** | `build_global_report_bundle`, `build_global_pdf_report`, `build_offline_panel_html_pages`, `charts_png` | Exportación simultánea PDF A4 horizontal + ZIP reproducible + HTML interactivo 100% *offline* (`plotly.min.js`). |
| **Gestión de estado UI** | `AppSessionState`, `ActivePageContext`, `reset_session_for_new_project`, `apply_pending_widget_updates`, `render_destructive_action_dialog` | Sincronización atómica de selección, invalidación en cascada de cachés, diálogo modal y respaldo *Undo*. |

### Parámetros configurables y valores por defecto

| Parámetro / Constante | Ubicación | Valor por defecto | Descripción |
| :--- | :--- | :--- | :--- |
| `FilterConfig.min_acp_score` | `src/models.py` | `2.5` | Umbral mínimo de puntaje anticancerígeno (escala $0\text{–}3$). |
| `FilterConfig.min_amp_prob` | `src/models.py` | `0.75` | Probabilidad consenso antimicrobiana mínima ($0\text{–}1$). |
| `FilterConfig.max_tox_hemo_sum` | `src/models.py` | `0.7` | Cota máxima de suma toxicidad + hemólisis ($0\text{–}2$). |
| `FilterConfig.min_hc50_um` | `src/models.py` | `120.0` | Concentración hemolítica $\text{HC}_{50}$ mínima ($\mu\text{M}$). |
| `FilterConfig.targeting_mode` | `src/models.py` | `"MIXED_DUAL"` | Modo global por defecto en UI (`"MIXED_DUAL"`, `"AMP_FOCUSED"`, `"ACP_FOCUSED"`). |
| `FilterConfig.exclude_out_of_domain` | `src/models.py` | `True` | Excluye candidatos marcados `Out-of-Domain` en filtros M2. |
| `SESSION_SCHEMA_VERSION` | `src/session_manager.py` | `"2.0"` | Versión de esquema JSON en `data/sessions/`. |
| `ARTIFACT_MANIFEST_SCHEMA_VERSION` | `src/storage/artifacts.py` | `1` | Versión de esquema para manifiestos `.sha256.json`. |
| `DEFAULT_ALLOWED_SQL_TYPES` | `src/storage/migrations.py` | `("TEXT", "INTEGER", "DOUBLE", "REAL", "BOOLEAN")` | Tipos permitidos en `safe_add_columns`. |
| Resolución PNG (`_fig_to_png_bytes`) | `src/reporting/charts_png.py` | `dpi = 240` | Resolución de figuras rasterizadas para PDF y ZIP. |
| Caché DataFrame bóveda (`ttl`) | `ui/state.py` | `120` s | Tiempo de vida de `load_vault_df_cached(vault_version)`. |

### Páginas de interfaz multipágina y secciones acopladas

El punto de entrada [`app.py`](../app.py) registra exactamente 8 páginas mediante `st.Page`:
1. `ui/pages/p0_ingest.py` (`Panel 0: Ingesta`, `default=True`) $\to$ `ui/sections/p0_sections.py`.
2. `ui/pages/m1_descriptors.py` (`Módulo 1: Descriptores`) $\to$ `ui/sections/m1_sections.py`.
3. `ui/pages/m2_functional.py` (`Módulo 2: Predicción`) $\to$ `ui/sections/m2_controls.py`, `ui/sections/m2_charts.py`.
4. `ui/pages/m3_database.py` (`Módulo 3: Bases y Topología`) $\to$ `ui/sections/m3_*.py`.
5. `ui/pages/p4_mutator.py` (`Panel 4: Mutador`) $\to$ `ui/sections/p4_*.py`.
6. `ui/pages/p5_validation.py` (`Panel 5: 3D y Wet-Lab`) $\to$ `ui/sections/p5_*.py`.
7. `ui/pages/p6_autopilot.py` (`Autopilot DBTL`) $\to$ `ui/sections/p6_autopilot_run.py`, `ui/sections/p6_autopilot_calibration.py`.
8. `ui/pages/manual.py` (`Manual`).

Adicionalmente, `ui/sidebar.py` y `ui/sidebar_export.py` proveen transversalmente el selector de `targeting_mode`, filtros por generación `Gen_#`, resaltado sincronizado de secuencias, renombrado con validación de unicidad, descarga CSV del pool visible, generación del paquete global PDF+ZIP (alcances `filtered`, `selected` o `all`), guardado/carga JSON de sesiones, liberación de VRAM de `ESM-2 650M` (`unload_mtl_model`) y autoverificación en vivo de los controles de referencia C0–C4.

---

## 4. Fundamentos teóricos y científicos (con soportes)

La infraestructura de **CAD-Peptides** implementa principios de ingeniería de software científico orientada a la reproducibilidad computacional y la trazabilidad experimental:

1. **Desacoplamiento hexagonal y trazabilidad genealógica DBTL**: Separar las entidades `dataclass` (`src/models.py`) y los algoritmos bioinformáticos (`src/`) de la capa de presentación (`ui/`) permite ejecutar flujos equivalentes tanto en sesiones interactivas como en procesos *headless* (`scripts/run_campaign.py`) o pruebas automatizadas (`pytest`), preservando la cadena completa de derivación `(id, parent_id, generation, origin_module)` y la reproducibilidad de los descriptores biofísicos y químicos [1, 2, 3].
2. **Integridad criptográfica y eliminación de deserialización insegura**: La deserialización arbitraria mediante `pickle` en Python constituye un vector conocido de ejecución de código arbitrario ante artefactos manipulados [4]. CAD-Peptides adopta JSON estructurado con reconstrucción determinista en memoria tanto para sesiones de trabajo (`v2.0`) como para calibradores por familia (`FamilyCalibrator`), restringiendo `joblib` únicamente a modelos ML complejos precedidos por verificación criptográfica SHA-256 [5] en tiempo constante y validación de tipo en memoria.
3. **Almacenamiento analítico columnar y migraciones seguras**: El uso de `DuckDB` [6] (con respaldo transparente en `SQLite3` modo *Write-Ahead Logging*) acelera consultas analíticas por lotes sobre miles de péptidos y embeddings `ESM-2` [7], mientras el versionado explícito `schema_version` y las listas blancas de identificadores SQL garantizan compatibilidad evolutiva sin corrupción de bases locales preexistentes.
4. **Comunicación científica multimodal reproducible**: El empaquetado conjunto de tablas normalizadas (`CSV`), figuras vectoriales/rasterizadas de alta densidad (`240 DPI`), estructuras atómicas (`.pdb`), informes ejecutivos (`PDF`) y portales interactivos autocontenidos (`HTML` + `plotly.min.js`) asegura que los resultados de diseño puedan auditarse, archivarse y compartirse de manera autónoma sin depender de conectividad externa ni de la ejecución activa del servidor [8, 9].

### Soportes bibliográficos

[1] Téllez Ramirez, G. A. (2026). *CAD-Peptides: Characterize, Analyze, Design & Predict Amphipathic Alpha-Helical Antimicrobial and Anticancer Peptides* (v1.0.0). Corporación Universitaria Empresarial Alexander Von Humboldt. Licencia Apache-2.0.

[2] Cock, P. J. A. et al. (2009). Biopython: freely available Python tools for computational molecular biology and bioinformatics. *Bioinformatics*, 25(11), 1422–1423.

[3] Landrum, G. et al. *RDKit: Open-source cheminformatics*. https://www.rdkit.org

[4] Python Software Foundation. *pickle — Python object serialization (Security Warning on untrusted data)*. Python Standard Library Documentation.

[5] National Institute of Standards and Technology (NIST) (2015). *Secure Hash Standard (SHS)*, FIPS PUB 180-4.

[6] Raasveldt, M., & Mühleisen, H. (2019). DuckDB: an Embeddable Analytical Database. *Proceedings of the 2019 International Conference on Management of Data (SIGMOD '19)*, 1981–1984.

[7] Lin, Z. et al. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science*, 379(6637), 1123–1130. DOI: `10.1126/science.ade2574`.

[8] Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. *Computing in Science & Engineering*, 9(3), 90–95.

[9] Sandve, G. K. et al. (2013). Ten Simple Rules for Reproducible Computational Research. *PLOS Computational Biology*, 9(10), e1003285.

---

## 5. Qué elementos se asumen como verdades

La capa transversal de dominio, almacenamiento, sesiones y exportación asume un conjunto de condiciones de operación sobre el entorno local y el flujo de datos:

| Supuesto | Categoría | Impacto si se incumple | Mitigación o señal en el software |
| :--- | :--- | :--- | :--- |
| **Estación de trabajo local monousuario y sistema de archivos confiable** | Entorno operativo | La ejecución simultánea de múltiples instancias de escritura sobre `DuckDB` o `data/sessions/` puede generar contención de bloqueos o carreras entre procesos. | `save_session_to_file` usa archivos temporales únicos por PID (`.<name>.<pid>.tmp`) con `os.replace`, y el fallback `SQLite3` activa `PRAGMA journal_mode=WAL` y `busy_timeout=5000`. |
| **Integridad local mediante pares `(artefacto, manifiesto .sha256.json)` sin PKI externa** | Seguridad / Integridad | Si un atacante con acceso de escritura local sustituye tanto el archivo binario como su `.sha256.json`, el hash coincidirá. | `src/storage/artifacts.py` protege frente a corrupción silenciosa, reemplazo accidental de archivos y *path traversal* (`validate_path_within_root`), y prioriza formatos JSON libres de `pickle` (`FamilyCalibrator`, sesiones `v2.0`). |
| **Reconstructibilidad determinista de campos omitidos en sesiones `v2.0`** | Persistencia | Si cambia la versión del diccionario de monómeros (`data/monomers/`) o los parámetros de `compute_helical_vector`, las coordenadas `wheel_points` reconstruidas pueden diferir ligeramente de la sesión original. | `_reconstruct_peptide_record` conserva los escalares principales (`mu_h`, `mu_x`, `mu_y`, `descriptors`, `functional`) y regenera únicamente listas derivables (`wheel_points` y `developability` si está ausente). |
| **Acceso exclusivo al estado mediante `AppSessionState` y `ui/state.py`** | Arquitectura UI | Escribir directamente en claves internas (`_pending_*`, `_prev_tbl_*`, `peptide_pool`) fuera de los ayudantes centralizados provoca `StreamlitWidgetAlreadyInstantiatedError` o cachés obsoletos. | `apply_pending_widget_updates()` procesa mutaciones diferidas al inicio de `app.py` antes de instanciar widgets, e `invalidate_derived_caches()` sincroniza dependencias derivadas. |
| **Disponibilidad de bibliotecas opcionales acorde al perfil de exportación** | Dependencias | Sin `reportlab` no puede compilarse el PDF ejecutivo; sin `duckdb` las consultas analíticas operan sobre SQLite3. | `HAS_REPORTLAB` y `HAS_DUCKDB` habilitan degradación elegante informando en UI/logs sin interrumpir el resto del pipeline. |

---

## 6. Fronteras de uso

| Escenario o entrada | Estado | Límite técnico real en código | Comportamiento esperado o advertencia |
| :--- | :--- | :--- | :--- |
| **Sesión interactiva monousuario en Windows 10/11 o Linux con `DuckDB` y `ReportLab`** | Dentro de frontera | Flujo nominal probado sobre `data/peptide_vault.duckdb`, `data/sessions/` y `build_global_report_bundle`. | Persistencia atómica JSON `v2.0`, migraciones automáticas `schema_version` y exportación completa PDF + ZIP + HTML *offline*. |
| **Sesión JSON heredada de esquema `v1.0`** | Uso con cautela | `_reconstruct_peptide_record` lee `wheel_points` si existen o los recalcula si faltan; `FilterConfig` aplica valores por defecto para campos nuevos (`exclude_out_of_domain=True`). | Carga retrocompatible transparente; al volver a guardar se promueve automáticamente a `schema_version = "2.0"`. |
| **Carga de modelos `.joblib` sin `.sha256.json` (`require_manifest=False`)** | Uso con cautela | `verify_artifact_manifest` retorna `False` si falta el manifiesto cuando `require_manifest=False`. | Permite compatibilidad con artefactos legados emitiendo advertencia explícita en logs (`modo legado`); con `require_manifest=True` lanza `ArtifactIntegrityError`. |
| **Entorno sin `duckdb` o sin `reportlab`** | Uso con cautela | `HAS_DUCKDB = False` en `store_duckdb.py` / `wetlab_log.py`; `HAS_REPORTLAB = False` en `pdf_builder.py`. | Almacenes conmutan a `SQLite3 (WAL)`; `ui/sidebar_export.py` muestra `st.error` y `build_global_pdf_report` lanza `RuntimeError`, manteniendo operativa la sesión y el JSON. |
| **Exportación HTML de Panel 5 sin conexión a internet con `py3Dmol` activo** | Uso con cautela | `html_builder.py` embebe `plotly.min.js` local, pero `build_3dmol_viewer_html` referencia `3Dmol-min.js` externo. | El sitio de 6 páginas y todos los gráficos `Plotly` (incluido el visor 3D de Plotly) operan 100% *offline*; el visor auxiliar `py3Dmol` muestra aviso de dependencia CDN. |
| **Escritura concurrente multi-proceso sobre `.duckdb`** | Fuera de frontera | `DuckDB` impone bloqueo de un solo escritor simultáneo a nivel de archivo de base de datos. | Abrir dos procesos escribiendo concurrentemente en `peptide_vault.duckdb` o `wetlab_assays.duckdb` puede fallar por conflicto de bloqueo; debe serializarse la escritura o usar una única instancia activa. |
| **JSON de sesión corrupto, malformado o sin lista `peptide_pool`** | Fuera de frontera | `deserialize_session_state` y `load_session_from_file` validan tipo `dict` y lista `peptide_pool`. | Lanza `ValueError` capturado en `ui/sidebar_export.py` con mensaje descriptivo sin alterar la sesión en memoria. |
| **Artefacto manipulado, tipo incompatible o ruta fuera de `allowed_root`** | Fuera de frontera | `verify_artifact_manifest` (`hmac.compare_digest`), `load_verified_joblib` (`isinstance`), `validate_path_within_root` (`is_relative_to`). | Lanza `ArtifactIntegrityError` inmediatamente antes de ejecutar `joblib.load` o leer rutas externas al directorio autorizado. |
| **Identificador SQL, tabla o tipo fuera de lista blanca en migraciones** | Fuera de frontera | `_SAFE_IDENT_RE` (`^[A-Za-z_][A-Za-z0-9_]*$`), `allowed_tables`, `DEFAULT_ALLOWED_SQL_TYPES` y `count >= 1` en `build_in_placeholders`. | Lanza `SchemaMigrationError` bloqueando cualquier sentencia DDL/SQL malformada o potencialmente insegura. |
| **Generación de reporte global con alcance vacío (`0` péptidos)** | Fuera de frontera | Validación `if not records: raise ValueError(...)` en `build_global_report_bundle`. | Bloqueado en `ui/sidebar_export.py` mediante `st.warning` antes de invocar al constructor PDF/ZIP. |

---

## 7. Manual de usuario (lógica de negocio)

### Prerrequisitos y arranque

1. Activar el entorno Python/Conda del proyecto con las dependencias base (`streamlit`, `plotly`, `pandas`, `matplotlib`, `duckdb`, `reportlab`).
2. Ejecutar desde la raíz del repositorio:
   ```powershell
   streamlit run app.py
   ```
3. Al arrancar, `init_session_state()` carga el diccionario de monómeros, inicializa `FilterConfig` con los umbrales por defecto, puebla el `peptide_pool` inicial con los controles de referencia C0–C4 y conecta `PeptideVaultDB`.

### Operación transversal desde la barra lateral (`ui/sidebar.py` y `ui/sidebar_export.py`)

1. **Seleccionar el plan de direccionamiento**: En `Plan de Direccionamiento`, elegir el `Objetivo terapéutico activo` (`MIXED_DUAL`, `AMP_FOCUSED` o `ACP_FOCUSED`). El cambio actualiza inmediatamente los filtros del Módulo 2, la deseabilidad y los objetivos de optimización del Panel 4.
2. **Filtrar generaciones y resaltar secuencias**:
   - Activar o desactivar los *toggles* por generación (`Gen_0`, `Gen_1`, ...) para controlar qué registros conforman `filtered_pool` en toda la plataforma.
   - Desplegar `Resaltar de Gen_#` para marcar secuencias de interés (`selected_peptide_ids`), las cuales se sincronizan bidireccionalmente con selecciones en tablas y gráficos `Plotly`.
3. **Gestionar el pool y bifurcar proyectos**:
   - Con secuencias seleccionadas, es posible limpiar la selección, eliminar únicamente las seleccionadas (`delete_selected`), renombrar un péptido verificando unicidad en el pool, o desplegar **Crear Nuevo Pool desde Selección** (`fork_pool_from_selection`), eligiendo si se reinician las generaciones a `Gen_0` para iniciar una nueva línea de trabajo aislada.
   - Para reiniciar o depurar, usar **Empezar de 0 / Nueva Sesión** (pool vacío o con controles C0–C4), **Restaurar Controles** o **Vaciar Pool**. Todas las acciones destructivas exigen confirmación en un diálogo modal (`render_destructive_action_dialog`) y guardan un respaldo inmediato para el botón **Deshacer** (`restore_undo_snapshot`).
   - Pulsar **Exportar Pool Visible (CSV)** para descargar la tabla plana completa de `filtered_pool`.
4. **Generar Reporte Global (PDF + ZIP)**:
   - Seleccionar el alcance (`Pool activo visible`, `Solo seleccionadas` o `Pool completo`).
   - Mantener marcada la casilla `Incluir copias HTML interactivas por panel` para empaquetar los 6 paneles HTML *offline* junto con `plotly.min.js`.
   - Pulsar **Generar Reporte PDF y Paquete .ZIP** y descargar `informe_global_<proyecto>.pdf` y `paquete_global_<proyecto>.zip`.
5. **Guardar, preparar y restaurar sesiones**:
   - En **Guardar / Cargar Sesión**, editar el nombre de proyecto (`session_name_input`) y pulsar **Guardar en Disco** (escribe atómicamente en `data/sessions/<nombre>.json`) o **Preparar .JSON** para descargar una copia portátil.
   - Para retomar trabajo previo, elegir un archivo en `Sesiones guardadas en data/sessions/` o subir un `.json` externo y pulsar **Cargar / Restaurar**.
6. **Diagnóstico técnico y gestión de memoria**:
   - Si el modelo `MTL-ESM2` está cargado en GPU, aparece **Liberar VRAM ESM-2 650M** (`unload_mtl_model()`).
   - Pulsar el botón **Controles del Sistema** para desplegar la auditoría en vivo sobre C0–C4 y consultar en el pie lateral el estado de `RDKit` y el motor activo de bóveda (`DuckDB` o `SQLite3 (WAL)`).

### Errores frecuentes y acciones correctivas

| Mensaje o síntoma en UI | Causa técnica | Acción correctiva |
| :--- | :--- | :--- |
| `"Ya existe otro péptido llamado '...'. Elige un nombre único."` | La función de renombrado impide colisiones de nombres visibles dentro de `peptide_pool`. | Asignar un identificador distinto o sufijo de versión antes de guardar. |
| `"Archivo de sesión inválido o corrupto"` o falta `peptide_pool` | El JSON subido está truncado, mal codificado (no UTF-8) o no corresponde al esquema de sesión de CAD-Peptides. | Verificar la integridad del archivo o cargar un respaldo desde `data/sessions/` o `sesion_reproducible.json` incluido dentro de un paquete ZIP exportado. |
| `"reportlab no está instalado en este entorno Python."` | Falta el paquete opcional `reportlab` en el entorno activo. | Instalar `reportlab` en el entorno (`pip install reportlab`) y reiniciar Streamlit; el resto de funciones y sesiones JSON permanecen operativas. |
| `"No hay péptidos en el alcance seleccionado para generar el reporte."` | El filtro de generaciones visibles o `selected_peptide_ids` está vacío para el alcance elegido. | Activar al menos una generación `Gen_#`, seleccionar secuencias o cambiar el alcance a `Pool completo`. |
| `ArtifactIntegrityError` al cargar un calibrador o suite PLM | Discrepancia SHA-256 respecto a `.sha256.json` o manifiesto ausente en modo estricto. | Reentrenar o regenerar el artefacto desde el panel correspondiente o CLI para emitir un manifiesto válido. |

---

## 8. Interrelación con los demás módulos

| Dirección | Módulo enlazado | Contrato / artefacto exacto | Propósito en el ciclo DBTL |
| :--- | :--- | :--- | :--- |
| Bidireccional | [Panel 0: Ingesta y Química](00_panel0_ingesta_quimica.md) | `PeptideRecord`, `ChemicalModInfo`, `TruncationCandidate`, `SequenceValidationError`, `load_monomer_dictionary`, `AppSessionState` | Recibe registros generados desde FASTA/BILN/HELM/SMILES, comparte el catálogo de monómeros en `@st.cache_resource` y activa generaciones nuevas en `ui/state.py`. |
| Bidireccional | [Módulo 1: Descriptores y Desarrollabilidad](01_modulo1_descriptores_desarrollabilidad.md) | `PhysicochemicalDescriptors`, `HelicalVectorResult`, `ResidueWheelPoint`, `DevelopabilityReport`, `STANDARD_AAS`, `to_flat_dict()` | Provee las estructuras de datos almacenadas en `PeptideRecord`, los descriptores reconstruidos al cargar sesiones `v2.0` y las gráficas M1 consumidas por `src/reporting/`. |
| Bidireccional | [Módulo 2: Predicción Funcional Calibrada](02_modulo2_prediccion_funcional_plm_conformal.md) | `FunctionalPrediction`, `FilterConfig`, `EmbeddingDiskCache`, `save_verified_joblib`, `load_verified_joblib`, `apply_migrations` | Aplica `FilterConfig` desde la barra lateral, persiste embeddings `ESM-2` con migraciones en `DuckDB`, protege `ConformalPLMPredictorSuite` con SHA-256 y exporta predicciones conformales a PDF/CSV/HTML. |
| Bidireccional | [Módulo 3: Bóveda, Topología y MSA](03_modulo3_boveda_topologia_msa.md) | `PeptideVaultDB` (`data/peptide_vault.duckdb`), `DatabasePeptideEntry`, `NeighborHit`, `UnexploredHotspot`, `apply_migrations`, `safe_add_columns` | Administra la evolución de esquema de `reference_peptides`, cachea el DataFrame con `load_vault_df_cached(vault_version)` y empaqueta mapas KDE/UMAP, $k$-NN y alineamientos MSA en el reporte ZIP. |
| Bidireccional | [Panel 4: Mutagénesis y Vanguard MOEA](04_panel4_mutagenesis_vanguard_moea.md) | `MutantCandidate`, `infill_target_point`, `infill_target_version`, `p4_motor_a_results`, `p4_motor_b_results`, `ensure_generation_active` | Almacena la diana `(X*, Y*)` seleccionada desde gráficos M1/M3, reinyecta variantes `Gen_N+1` en `peptide_pool` e incluye las tablas/Pareto en el portal HTML *offline*. |
| Bidireccional | [Panel 5: Validación 3D y Active Learning](05_panel5_validacion_3d_active_learning.md) | `WetLabAssayLog` (`data/wetlab_assays.duckdb`), `p5_structure_3d_reports`, `p5_al_candidates`, `apply_migrations`, `bundle_builder.py` | Versiona la tabla `wetlab_assays` con soporte de censura, mantiene en caché los modelos `.pdb` de Streamlit y los exporta en `modelos_3d_pdb/`, PNG a `240 DPI`, PDF y HTML. |
| Bidireccional | [Panel 6: Autopilot DBTL y Calibración](06_panel6_autopilot_dbtl_calibracion.md) | `FamilyCalibrator`, `verify_artifact_manifest`, `write_artifact_manifest`, `ArtifactIntegrityError`, `p6_last_autopilot_result` | Valida criptográficamente el artefacto JSON sin `pickle` (`family_calibrator.json`), comparte `FilterConfig` y `vault_db`, y permite inyectar el lote DBTL en `peptide_pool`. |

**Efectos en cascada ante cambios de estado o configuración:**
- Cambiar `targeting_mode` en `ui/sidebar.py` actualiza `FilterConfig`, reevalúa `apply_viability_filters_to_pool` sobre todo el `peptide_pool` y ejecuta `invalidate_derived_caches(keep_3d_ids=...)`, forzando la regeneración limpia de topología M3, resultados de Panel 4, Active Learning y reportes preparados.
- Mutar el `peptide_pool` (por ingesta, eliminación, depuración, bifurcación o reinicio en `reset_session_for_new_project`) dispara `invalidate_derived_caches()`, limpia rastreadores de selección (`clear_selection_trackers()`), marca `_pending_purge_widgets = True` para limpiar claves dinámicas en el siguiente ciclo y sincroniza `selected_peptide_ids` para evitar referencias huérfanas.
- Incrementar `vault_version` tras una sincronización o ingesta *wet-lab* invalida automáticamente el caché `@st.cache_data(ttl=120)` de `load_vault_df_cached`, propagando las nuevas entradas de `PeptideVaultDB` hacia M3, Panel 5 y Panel 6 sin reiniciar la aplicación.

---
[← Anterior: Panel 6](06_panel6_autopilot_dbtl_calibracion.md) | [Índice de Referencia](README.md)
