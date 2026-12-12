# Informe de Referencia Técnica — Panel 0: Ingesta Multimodal, Química de Modificaciones y Truncamiento

El **Panel 0** resuelve la entrada estandarizada, validación química y preparación estructural de secuencias peptídicas naturales y modificadas al inicio del ciclo **Design–Build–Test–Learn (DBTL)** de **CAD-Peptides**. Transforma entradas heterogéneas (`FASTA`, sintaxis abreviada `MOD_INLINE`, `BILN`, `HELM` y `SMILES`) en objetos `PeptideRecord` enriquecidos con descriptores atómicos reales (`RDKit`), mapeo al esqueleto $\alpha$-aminoacídico para análisis helicoidal, deduplicación independiente de la notación, truncamiento racional por ventana deslizante acoplado al espesor de membrana y generación controlada de bibliotecas semilla ($\le 5$ mutaciones), alimentando `Gen_0` y `Gen_N+1` en el conjunto activo `st.session_state["peptide_pool"]`.

| Campo | Detalle |
| :--- | :--- |
| **Módulos / archivos fuente** | [`src/ingest_panel0.py`](../src/ingest_panel0.py), [`data/monomers/custom_monomers.json`](../data/monomers/custom_monomers.json), [`src/models.py`](../src/models.py), [`src/descriptors_mod1.py`](../src/descriptors_mod1.py), [`ui/sections/p0_sections.py`](../ui/sections/p0_sections.py), [`ui/pages/p0_ingest.py`](../ui/pages/p0_ingest.py) |
| **Interfaz UI / CLI** | Página Streamlit `Panel 0: Ingesta` (`url_path="panel0"`, vista predeterminada en [`app.py`](../app.py)); API Python importable desde `src.ingest_panel0` (sin punto de entrada CLI independiente). |
| **Entradas principales** | Texto pegado o archivos (`.fasta`, `.fa`, `.txt`, `.csv`) en formatos `AUTO`, `FASTA`, `MOD_INLINE`, `BILN`, `HELM` o `SMILES`; catálogo JSON de monómeros; parámetros de truncamiento (`mechanism_mode`, rango personalizado, `anchor_motifs`) y diversificación (`max_mutations`, `n_variants`, `locked_positions`). |
| **Salidas principales** | Objetos `PeptideRecord` deduplicados en `st.session_state["peptide_pool"]` (`ChemicalModInfo`, descriptores M1/M2/desarrollabilidad adjuntos); lista ordenada de `TruncationCandidate`; biblioteca semilla (`Gen_N+1`); reporte de auditoría `verify_system_controls()`. |
| **Dependencias opcionales y fallback** | **`RDKit`** (`Chem`, `Descriptors.ExactMolWt`, `rdMolDescriptors`): si falta o falla el grafo, activa el estimador analítico aditivo por monómero (`_EMPIRICAL_CRIPPEN_TPSA` + `AA_RESIDUE_MASS` + `custom_monomers.json`). **`pyPept`**: importado de forma segura (`HAS_PYPEPT`), con construcción SMILES lineal nativa en `build_peptide_smiles`. **`pyagadir`** (`HAS_PYAGADIR`): cálculo de helicidad en truncamiento con respaldo automático a heurística Chou–Fasman + correcciones para NNAAs/D-aminoácidos. |

---

## 1. Definiciones básicas

### Glosario técnico

| Término | Definición operativa en el Panel 0 | Unidad / Dominio |
| :--- | :--- | :--- |
| **`FASTA`** | Formato estándar de secuencias basado en los 20 aminoácidos canónicos (`STANDARD_AAS`) precedidos opcionalmente por líneas de encabezado `>Nombre`. | Texto plano |
| **`MOD_INLINE`** | Sintaxis abreviada en línea que combina residuos canónicos con extremos modificados (`Ac-`, `For-`, `Myr-`, `-NH2`, `-OMe`) y monómeros entre corchetes (`[Orn]`, `[dK]`, etc.). | Cadena anotada |
| **`BILN`** | *Boehringer Ingelheim Line Notation*: notación lineal de monómeros separados por guiones (por ejemplo, `ac-G-I-G-K-Orn-F-L-nh2`). | Cadena delimitada por `-` |
| **`HELM`** | *Hierarchical Editing Language for Macromolecules*: notación jerárquica de biopolímeros con bloque polimérico `PEPTIDE1{...}` separado por puntos `.` o guiones. | Cadena jerárquica |
| **`SMILES`** | *Simplified Molecular-Input Line-Entry System*: representación en grafo molecular atómico; si se ingresa directamente sin esqueleto peptídico mapeable, se marca `is_smiles_only = True`. | Grafo molecular |
| **NNAA** | Aminoácido no natural o no canónico (por ejemplo, `Orn`, `Dab`, `Dap`, `Aib`, `Nle`, `Nva`, `Cha`, `Cit`, `Hyp`) con propiedades fisicoquímicas y `SMILES` configurables. | Monómero sintético |
| **Enantiómero D (`dX`)** | Isómero óptico D de un aminoácido canónico (`[dK]`, `[dR]`, `[dL]`, `[dF]`, `[dA]`, `[dW]`, o cualquier `d<AA>`), modelado con inversión quiral en el carbono $\alpha$. | Estereoquímica D |
| **`modification_signature`** | Firma canónica determinista (`N:<mod>|pos:<mod>|C:<mod>`, `"CANONICAL"`, o `"SMILES:<sha256_12>"`) usada para deduplicación química independiente de la notación. | Identificador canónico |
| **Acoplamiento hidrofóbico** | Principio biofísico (*hydrophobic matching*) según el cual la longitud del péptido debe corresponder al espesor hidrofóbico de la bicapa lipídica (`20–23 aa` en poro transmembrana) o actuar paralelamente en superficie (`12–18 aa`). | $\text{aa}$ / $\text{\AA}$ |
| **Controles internos (`C0–C4`)** | Conjunto de 5 secuencias de calibración del sistema (`C0` negativo de 27 aa y `C1–C4` positivos de 22–23 aa) ejecutadas por `verify_system_controls()` para auditar exactitud numérica y filtrado. | Calibración |

### Entidades de datos y contratos (`src/models.py`)

El Panel 0 construye y popula tres estructuras principales definidas como `@dataclass` en [`src/models.py`](../src/models.py):

1. **`ChemicalModInfo`**: encapsula `raw_input`, `input_format` (`FASTA`, `MOD_INLINE`, `BILN`, `HELM`, `SMILES`), modificaciones terminales (`n_term_mod`, `c_term_mod`), representación tokenizada (`residue_tokens`), mapa 1-basado de modificaciones (`non_natural_positions: Dict[int, str]`), cadenas derivadas (`smiles`, `biln`), bandera `is_smiles_only`, clave `modification_signature`, disponibilidad de RDKit (`rdkit_available`) y cinco descriptores atómicos (`exact_mw_atomic`, `crippen_logp`, `crippen_mr`, `tpsa`, `fraction_csp3`).
2. **`TruncationCandidate`**: representa cada ventana evaluada por `sliding_window_truncation()` con `subsequence`, `raw_subsequence`, límites 1-basados inclusivos (`start_pos`, `end_pos`), `length`, `mechanism_mode`, descriptores clave (`mu_h`, `net_charge_ph7_4`, `hydrophobic_ratio`, `aliphatic_index`, `boman_index`, `helix_propensity_pct`), `flanking_anchor_score`, `membrane_matching_score` y texto explicativo `rationale`.
3. **`PeptideRecord`**: registro maestro en `st.session_state["peptide_pool"]` con trazabilidad de linaje (`id`, `name`, `raw_sequence`, `canonical_sequence`, `parent_id`, `generation`, `origin_module`, `locked_positions: List[int]`) que integra `chem_info`, `descriptors`, `helical`, `functional` y `developability`.

---

## 2. Detalle metodológico

### Flujo operativo de ingesta, traducción y preparación de candidatos

```mermaid
flowchart TD
    A["Entrada bruta: texto o archivo"] --> B["Extraccion por lotes (_extract_batch_entries)"]
    B --> C["Deteccion de formato (_detect_sequence_format)"]
    C -->|"SMILES directo"| D["Grafo RDKit directo (_parse_direct_smiles)"]
    C -->|"FASTA / MOD_INLINE / BILN / HELM"| E["Extraccion de extremos N/C (_extract_terminal_mods)"]
    E --> F["Tokenizacion y mapeo a esqueleto alfa (_tokenize_and_map_residues)"]
    F --> G["Ensamblaje SMILES lineal (build_peptide_smiles)"]
    G --> H{"RDKit disponible y mol valido?"}
    H -->|"Si"| I["Descriptores atomicos reales: ExactMolWt, Crippen, TPSA, Fsp3"]
    H -->|"No"| J["Respaldo analitico aditivo por monomero"]
    D --> K["Creacion de PeptideRecord"]
    I --> L["Enriquecimiento M1, Desarrollabilidad y M2 (enrich_peptide_record)"]
    J --> L
    L --> K
    K --> M["Deduplicacion quimica (deduplicate_records_by_chemistry)"]
    M --> N["Pool activo: st.session_state peptide_pool"]
    N --> O["Opcional: Truncamiento por ventana deslizante (20-23 aa / 12-18 aa)"]
    N --> P["Opcional: Biblioteca semilla (1 a 5 mutaciones)"]
    O -->|"Gen_N+1"| M
    P -->|"Gen_N+1"| M
```

### 2.1 Detección de formato y análisis sintáctico

La función `parse_batch_input()` descarta líneas vacías o comentadas con `#` y delega la segmentación a `_extract_batch_entries()`, que reconoce cuatro convenciones: (i) bloques `FASTA` con encabezados `>`, (ii) pares `Nombre: secuencia` (excluyendo cadenas `PEPTIDE...` de `HELM`), (iii) columnas separadas por tabulador `\t` o coma `,`, y (iv) listas simples autoetiquetadas como `Pep_i`.

Cuando `input_format="AUTO"`, `_detect_sequence_format()` evalúa reglas jerárquicas:
1. Si comienza con `PEPTIDE` y contiene `{`, clasifica como **`HELM`** (extrae el contenido entre `{...}` y reemplaza `.` por `-`).
2. Si contiene símbolos químicos (`=`, `(`, `)`, `#`, `@`) sin tapas terminales ni patrón `[...] - ...`, clasifica como **`SMILES`**.
3. Si posee al menos 3 guiones (`-`) sin corchetes, clasifica como **`BILN`**.
4. Si contiene `[` o `-`, clasifica como **`MOD_INLINE`**; en caso contrario, **`FASTA`**.

Posteriormente, `_extract_terminal_mods()` identifica tapas N-terminales (`Ac`, `For`, `Myr`, con o sin corchetes) y C-terminales (`NH2`/`am`/`amide` normalizado a `NH2`, y `OMe`), y `_tokenize_and_map_residues()` mapea cada token al alfabeto canónico de 1 letra (`canonical_sequence`) mientras preserva las modificaciones en `non_natural_positions` (posiciones 1-basadas). Los códigos entre corchetes se resuelven de forma insensible a mayúsculas/minúsculas frente a `custom_monomers.json`, y cualquier token `dX` de 2 caracteres cuyo segundo carácter pertenezca a `STANDARD_AAS` se registra como enantiómero D (`dK`, `dR`, `dL`, `dF`, etc.).

### 2.2 Catálogo de modificaciones y construcción SMILES atómica

El archivo [`data/monomers/custom_monomers.json`](../data/monomers/custom_monomers.json) define las modificaciones terminales y los 15 monómeros no naturales preconfigurados:

| Tipo | Símbolo / Token | Nombre químico | Eq. Canónico | $\Delta\text{MW}$ (Da) | Carga (pH 7.4) / $\text{p}K_a$ lateral | $H$ (Eisenberg) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| N-term | `Ac-` | *Acetyl* ($\text{C}_2\text{H}_2\text{O}$) | — | $+42.0367$ | $\Delta Z = -1.0$ | — |
| N-term | `For-` | *Formyl* ($\text{CHO}$) | — | $+28.0101$ | $\Delta Z = -1.0$ | — |
| N-term | `Myr-` | *Myristoyl* ($\text{C}_{14}\text{H}_{26}\text{O}$) | — | $+210.3558$ | $\Delta Z = -1.0$ | — |
| C-term | `-NH2` | *Amidation* ($\text{NH}_2\text{ vs. }-\text{OH}$) | — | $-0.9848$ | $\Delta Z = +1.0$ | — |
| C-term | `-OMe` | *Methyl Ester* ($\text{OCH}_3\text{ vs. }-\text{OH}$) | — | $+14.0266$ | $\Delta Z = +1.0$ | — |
| NNAA | `[Orn]` | L-Ornitina | `K` | $-14.0266$ | $+1.0$ / $10.76$ | $-1.40$ |
| NNAA | `[Dab]` | Ácido L-2,4-diaminobutírico | `K` | $-28.0532$ | $+1.0$ / $10.40$ | $-1.35$ |
| NNAA | `[Dap]` | Ácido L-2,3-diaminopropiónico | `K` | $-42.0798$ | $+1.0$ / $9.60$ | $-1.30$ |
| NNAA | `[Aib]` | Ácido 2-aminoisobutírico ($\alpha$-metilalanina) | `A` | $+14.0266$ | $0.0$ / — | $+0.72$ |
| NNAA | `[Nle]` | L-Norleucina | `L` | $0.0000$ | $0.0$ / — | $+1.08$ |
| NNAA | `[Nva]` | L-Norvalina | `V` | $0.0000$ | $0.0$ / — | $+0.95$ |
| NNAA | `[Cha]` | L-Ciclohexilalanina | `F` | $+6.0476$ | $0.0$ / — | $+1.35$ |
| NNAA | `[Cit]` | L-Citrulina | `Q` | $+29.0410$ | $0.0$ / — | $-0.85$ |
| NNAA | `[Hyp]` | 4-Hidroxi-L-prolina | `P` | $+15.9990$ | $0.0$ / — | $-0.35$ |
| D-aa | `[dK]` | D-Lisina | `K` | $0.0000$ | $+1.0$ / $10.53$ | $-1.50$ |
| D-aa | `[dR]` | D-Arginina | `R` | $0.0000$ | $+1.0$ / $12.48$ | $-2.53$ |
| D-aa | `[dL]` | D-Leucina | `L` | $0.0000$ | $0.0$ / — | $+1.06$ |
| D-aa | `[dF]` | D-Fenilalanina | `F` | $0.0000$ | $0.0$ / — | $+1.19$ |
| D-aa | `[dA]` | D-Alanina | `A` | $0.0000$ | $0.0$ / — | $+0.62$ |
| D-aa | `[dW]` | D-Triptófano | `W` | $0.0000$ | $0.0$ / — | $+0.81$ |

La función `build_peptide_smiles()` ensambla en dirección $N \rightarrow C$ el prefijo terminal (`smiles_prefix`, o `""` si el N-terminal es libre), los bloques peptídicos de cada residuo (`CANONICAL_AA_RESIDUE_SMILES` o `NON_NATURAL_RESIDUE_SMILES`) y el sufijo C-terminal (`smiles_suffix`, o `"O"` para ácido carboxílico libre). Para cualquier D-aminoácido (`d<AA>`), `_invert_d_enantiomer_smiles()` invierte exclusivamente la primera etiqueta quiral del carbono $\alpha$ (`[C@@H]` $\leftrightarrow$ `[C@H]`), preservando la estereoquímica de cadenas laterales con segundo centro quiral (`I`, `T`).

### 2.3 Descriptores atómicos (`RDKit`) y respaldo analítico

En `compute_atomic_descriptors()`, si `RDKit` está disponible (`HAS_RDKIT=True`) y `Chem.MolFromSmiles(smiles)` construye un grafo válido, se calculan directamente sobre el grafo atómico completo:
- `exact_mw_atomic`: `Descriptors.ExactMolWt(mol)` (masa monoisotópica exacta, Da).
- `crippen_logp` y `crippen_mr`: tupla $(\log P_{\text{Crippen}}, \text{MR}_{\text{Crippen}})$ mediante `rdMolDescriptors.CalcCrippenDescriptors(mol)`.
- `tpsa`: área superficial polar topológica mediante `rdMolDescriptors.CalcTPSA(mol)` ($\text{\AA}^2$).
- `fraction_csp3`: fracción de carbonos con hibridación $sp^3$ mediante `rdMolDescriptors.CalcFractionCSP3(mol)`.

Si `RDKit` no está instalado o falla el análisis del grafo (degradación elegante), se activa el estimador aditivo por monómero basado en `_EMPIRICAL_CRIPPEN_TPSA` y `AA_RESIDUE_MASS`:

$$\text{MW}_{\text{respaldo}} = \sum_{i=1}^{L} \text{MW}(aa_i) + 18.01528 + \Delta\text{MW}_{N} + \Delta\text{MW}_{C} + \sum_{k \in \text{NNAA}} \Delta\text{MW}_k$$

$$\log P_{\text{respaldo}} = \sum_{i=1}^{L} \log P_i + \Delta\log P_{N} + \Delta\log P_{C} + \sum_{k \in \text{NNAA}} \Delta\log P_k, \qquad \text{TPSA}_{\text{respaldo}} = 26.0 + \sum_{i=1}^{L} \text{TPSA}_i + \Delta\text{TPSA}_{C,\text{NNAA}}$$

donde la fracción $sp^3$ de respaldo se promedia por residuo ($\frac{1}{L}\sum_{i=1}^L f_{sp^3,i}$). Para entradas `SMILES` directas sin esqueleto aminoacídico (`_parse_direct_smiles`), se calcula `exact_mw_atomic` en `RDKit` y `descriptors.mw` adopta ese valor, dejando advertencia explícita de que la geometría helicoidal 1D/2D no es aplicable.

### 2.4 Deduplicación química independiente de la notación

`record_chemical_key()` normaliza cada `PeptideRecord` al par `(canonical_sequence.upper(), modification_signature)` (o `("SMILES", modification_signature)` en entradas solo-SMILES). De este modo, una misma entidad química ingresada como `FASTA`, `MOD_INLINE` o `BILN` genera la misma clave canónica y `deduplicate_records_by_chemistry()` evita duplicados en `peptide_pool`.

### 2.5 Escáner de truncamiento por acoplamiento hidrofóbico de membrana

`sliding_window_truncation()` evalúa todas las subsecuencias contiguas de longitud $L \in [L_{\min}, L_{\max}]$ dentro de la secuencia precursora:
- **Modo `transmembrane_pore` (poro transmembrana / barril-duela / toroidal):** $L \in [20, 23]\;\text{aa}$, con longitud ideal $L_{\text{ideal}} = 22.5\;\text{aa}$.
- **Modo `carpet_surface` (modelo de alfombra / superficie):** $L \in [12, 18]\;\text{aa}$, con longitud ideal $L_{\text{ideal}} = 15.0\;\text{aa}$.

Para cada ventana $[s_0, e_0)$ se remapean las modificaciones internas a coordenadas locales ($p_{\text{local}} = p - s_0$) y se conservan los extremos químicos solo si la ventana coincide con el N-terminal ($s_0 = 0$) o C-terminal ($e_0 = L_{\text{total}}$) originales. Se calculan los descriptores (`compute_descriptors`) y el vector helicoidal (`compute_helical_vector`, incluyendo propensión helicoidal vía `pyagadir` o heurística Chou–Fasman). La puntuación de acoplamiento de membrana (`membrane_matching_score`) combina cinco términos:

$$S_{\text{match}} = 0.35\,\min\!\left(\frac{\mu_H}{0.80},\, 1.2\right) + 0.25\,\frac{H_{\%\text{hélice}}}{100} + 0.20\,\min\!\left(\frac{\max(Z_{7.4}, 0)}{7.5},\, 1.2\right) + 0.10\,S_{\text{len}} + 0.10\,S_{\text{anclaje}}$$

donde el ajuste de longitud y el puntaje de anclaje flanqueante son:

$$S_{\text{len}} = \max\!\left(0,\, 1 - \frac{|L - L_{\text{ideal}}|}{6.0}\right)$$

$$S_{\text{anclaje}} = \min\!\Big(1.0,\; 0.30\,\mathbb{I}_{\text{motivos\_usuario}} + 0.30\,\mathbb{I}_{\exists\,\{F,W,Y\} \in S_{1:4}} + 0.40\,\mathbb{I}_{|\{K,R\} \in S_{-4:}| \ge 2}\Big)$$

### 2.6 Diversificación inicial de biblioteca semilla ($\le 5$ mutaciones)

`generate_seed_library()` construye variantes exploratorias alrededor de una secuencia base mediante un generador pseudoaleatorio determinista (`random.Random(random_seed)`). El número máximo de mutaciones simultáneas se acota de forma estricta con `max_mut_clamped = max(1, min(int(max_mutations), 5))`. En cada intento válido, selecciona entre $1$ y $\min(k_{\max}, |\mathcal{M}_{\text{libres}}|)$ posiciones no incluidas en `locked_positions`, sustituye hacia `allowed_aas` excluyendo el residuo original, conserva las modificaciones terminales y los NNAAs en posiciones no mutadas (eliminando el NNAA si esa posición muta a un residuo canónico) y enriquece cada variante como `Gen_{parent.generation + 1}`.

---

## 3. Detalle de las características y funcionalidades

### Tabla de funcionalidades y parámetros configurables

| Funcionalidad | Función / Sección UI | Parámetros configurables y valores por defecto | Comportamiento y restricciones |
| :--- | :--- | :--- | :--- |
| **Ingesta multimodal por lotes** | `parse_batch_input()` / `render_p0_sequence_ingest()` | `input_format="AUTO"` (`AUTO`, `FASTA`, `MOD_INLINE`, `BILN`, `HELM`, `SMILES`); `generation=0`; `origin_module="Panel0_Ingest"` | Soporta pegado de texto o carga `.fasta`, `.fa`, `.txt`, `.csv`; reporta errores de sintaxis hasta 5 advertencias por lote sin colapsar la UI. |
| **Catálogo interactivo de monómeros** | `load_monomer_dictionary()` / `render_p0_monomer_catalog()` | `custom_path=DEFAULT_MONOMER_PATH` (`data/monomers/custom_monomers.json`) | Expone tabla con token, nombre, equivalente canónico, $\Delta\text{MW}$, carga a pH 7.4 e hidrofobicidad de Eisenberg, más tabla desplegable de tapas N/C. |
| **Truncamiento por ventana deslizante** | `sliding_window_truncation()` / `render_p0_truncation_scanner()` | `mechanism_mode="transmembrane_pore"` (`20–23 aa`) o `"carpet_surface"` (`12–18 aa`); rango personalizado desactivado (`custom_min_l=18` [8–40], `custom_max_l=24` [8–50]); `anchor_motifs=""`; `top_k_trunc=8` [3–25] | Ordena descendentemente por `membrane_matching_score`; si $L_{\text{padre}} < L_{\min}$, retorna lista vacía con mensaje informativo. Incorpora candidatos seleccionados como `Gen_{padre+1}`. |
| **Generador de biblioteca semilla** | `generate_seed_library()` / `render_p0_seed_library_generator()` | `max_mutations=3` (rango UI `1–5`, límite estricto $\le 5$); `n_variants=8` (rango UI `3–30`, defecto API `12`); `locked_positions=[]` (sin bloqueos por defecto); `allowed_aas=("K","R","A","L","V","I","F","W","H","G","S")`; `random_seed=42 + p0_seed_nonce` | Respeta estrictamente `locked_positions` y tope $\le 5$ mutaciones; límite de muestreo `n_variants * 15` intentos para evitar bucles infinitos ante secuencias muy bloqueadas. |
| **Controles internos del sistema** | `get_reference_control_records()` / `verify_system_controls()` | `FilterConfig(min_acp_score=2.5, min_amp_prob=0.75, max_tox_hemo_sum=0.7, min_hc50_um=120.0, targeting_mode="MIXED_DUAL")` | Evalúa `C0` (27 aa, excluido) y `C1–C4` (23, 23, 23, 22 aa, viables) comprobando longitudes, MW, carga a pH 7.0, pI, Boman, $\mu_H \in [0.60, 0.80]$, HR, AI y filtros M2. |

### Restricciones obligatorias y contratos de integración DBTL

1. **Límite estricto de mutaciones ($\le 5$):** tanto la API (`max_mut_clamped`) como el deslizador de UI impiden exceder 5 sustituciones simultáneas respecto a la secuencia base en la diversificación semilla.
2. **Cero bloqueos por defecto:** `locked_positions` se inicializa vacío (`[]`) en todo `PeptideRecord` ingresado o truncado; el bloqueo de residuos queda exclusivamente bajo control manual del usuario.
3. **Propagación en la sesión:** `_incorporate_dedup_records()` agrega únicamente variantes químicamente inéditas a `ctx.state.peptide_pool`, activa la generación correspondiente con `ensure_generation_active()`, invalida cachés derivados mediante `invalidate_derived_caches(keep_3d_ids=...)` y dispara la reevaluación automática hacia el Módulo 1 y el Módulo 2.

---

## 4. Fundamentos teóricos y científicos (con soportes)

### Justificación biofísica y quimioinformática

1. **Acoplamiento hidrofóbico de membrana y truncamiento racional:** Para formar poros transmembrana (toroidales o de barril-duela) en bicapas fosfolipídicas cuyo núcleo hidrofóbico mide típicamente $\sim 30\;\text{\AA}$, una hélice $\alpha$ requiere alrededor de $20\text{–}23$ residuos ($\sim 1.5\;\text{\AA}$ de avance axial por residuo) [1, 2]. Secuencias más largas ($\ge 27\;\text{aa}$) sufren desajuste hidrofóbico positivo o favorecen autoagregación/hemólisis, mientras que fragmentos de $12\text{–}18\;\text{aa}$ actúan mediante mecanismos superficiales tipo alfombra (*carpet model*) cuando mantienen densidad catiónica y anclaje interfacial adecuados [2, 3]. El escáner pondera momento hidrofóbico [4], propensión helicoidal [5, 6] y carga neta [7] junto con residuos aromáticos N-terminales y básicos C-terminales que anclan la interfase lipídica.
2. **Estabilización del macrodipolo helicoidal y resistencia proteolítica:** La acetilación N-terminal (`Ac-`) y la amidación C-terminal (`-NH2`) neutralizan las cargas terminales opuestas al macrodipolo de la hélice $\alpha$, incrementando la helicidad y la carga neta en el caso de la amidación [5, 6]. Asimismo, el ácido 2-aminoisobutírico (`[Aib]`) restringe los ángulos $\phi, \psi$ hacia conformaciones helicoidales mediante sustitución $\alpha,\alpha$-dimetilo (efecto Thorpe–Ingold), mientras que los enantiómeros D (`[dK]`, `[dR]`, `[dL]`, `[dF]`) y las cadenas catiónicas acortadas (`[Orn]`, `[Dab]`, `[Dap]`) bloquean el reconocimiento estereoespecífico de proteasas séricas [8, 9].
3. **Representación híbrida jerárquica y grafo atómico:** El uso conjunto de notaciones de línea (`BILN`, `HELM`) y grafos moleculares (`RDKit` / `pyPept`) permite calcular propiedades fisicoquímicas atómicas exactas —lipofilicidad y refractividad molar de Wildman–Crippen [10], área superficial polar topológica (TPSA) [11] y fracción $sp^3$— sin restringir la plataforma a los 20 aminoácidos canónicos, preservando al mismo tiempo la proyección a un esqueleto $\alpha$-aminoacídico para las métricas geométricas del Módulo 1 [12, 13].

### Soportes bibliográficos

1. Killian, J. A. (1998). Hydrophobic mismatch between proteins and lipids in membranes. *Biochimica et Biophysica Acta (BBA) - Reviews on Biomembranes*, 1376(3), 401–416.
2. Shai, Y. (1999). Mechanism of the binding, insertion and destabilization of phospholipid bilayer membranes by $\alpha$-helical antimicrobial and cell non-selective membrane-lytic peptides. *Biochimica et Biophysica Acta (BBA) - Biomembranes*, 1462(1–2), 55–70.
3. Wimley, W. C. (2010). Describing the mechanism of antimicrobial peptide action with the interfacial activity model. *ACS Chemical Biology*, 5(10), 905–917.
4. Eisenberg, D., Weiss, R. M., & Terwilliger, T. C. (1982). The helical hydrophobic moment: a measure of the amphiphilicity of a helix. *Nature*, 299, 371–374.
5. Chou, P. Y., & Fasman, G. D. (1974). Conformational parameters for amino acids in helical, $\beta$-sheet, and random coil regions calculated from proteins. *Biochemistry*, 13(2), 211–222.
6. Muñoz, V., & Serrano, L. (1994). Elucidating the folding problem of helical peptides using empirical parameters. *Nature Structural Biology*, 1(6), 399–409.
7. Cock, P. J. A., Antao, T., Chang, J. T., Chapman, B. A., Cox, C. J., Dalke, A., Friedberg, I., Hamelryck, T., Kauff, F., Wilczynski, B., & de Hoon, M. J. L. (2009). Biopython: freely available Python tools for computational molecular biology and bioinformatics. *Bioinformatics*, 25(11), 1422–1423.
8. Toniolo, C., Crisma, M., Formaggio, F., & Peggion, C. (2001). Control of peptide conformation by the Thorpe–Ingold effect ($\text{C}^\alpha$-tetrasubstituted $\alpha$-amino acids). *Biopolymers (Peptide Science)*, 60(6), 396–419.
9. Cavaco, M., Valle, J., Flores, I., Andreu, D., & Castanho, M. A. R. B. (2021). Estimating Peptide Half-Life in Serum from Tunable, Sequence-Related Physicochemical Properties. *ChemMedChem*, 16(18), 2825–2832. DOI: `10.1002/cmdc.202100237`.
10. Wildman, S. A., & Crippen, G. M. (1999). Prediction of Physicochemical Parameters by Atomic Contributions. *Journal of Chemical Information and Computer Sciences*, 39(5), 868–873.
11. Ertl, P., Rohde, B., & Selzer, P. (2000). Fast Calculation of Molecular Polar Surface Area as a Sum of Fragment-Based Contributions and Its Application to the Prediction of Drug Transport Properties. *Journal of Medicinal Chemistry*, 43(20), 3714–3717.
12. Landrum, G. et al. RDKit: Open-source cheminformatics. URL: `https://www.rdkit.org`.
13. Ochoa, R., Brown, J. B., & Fox, T. (2023). pyPept: a python library to generate atomistic 2D and 3D representations of peptides. *Journal of Cheminformatics*, 15, 79.

---

## 5. Qué elementos se asumen como verdades

El Panel 0 adopta supuestos biofísicos y quimioinformáticos explícitos para transformar notaciones heterogéneas en registros estandarizados dentro de `peptide_pool`:

| Supuesto | Categoría | Impacto si se incumple | Mitigación o señal en el software |
| :--- | :--- | :--- | :--- |
| La cadena principal puede representarse de forma lineal ($N \rightarrow C$) como péptido $\alpha$-aminoacídico o bien como grafo `SMILES` independiente. | Representación química | Ciclaciones cabeza-cola, puentes disulfuro, péptidos ramificados o conjugados no lineales ingresados como `MOD_INLINE`/`BILN` pierden la conectividad de cierre o ramificación en el esqueleto canónico. | Si se detectan símbolos de grafo (`=`, `(`, `)`, `#`, `@`) sin formato `MOD_INLINE`, `_detect_sequence_format()` deriva a `SMILES` directo (`is_smiles_only = True`), desactivando la geometría helicoidal 1D/2D y registrando nota explícita. |
| Cada monómero no natural (`NNAA`) admite un equivalente canónico de una letra para proyectar la hélice $\alpha$ y conservar compatibilidad con modelos basados en secuencia. | Mapeo estructural | Propiedades estéricas o electrónicas muy alejadas del aminoácido canónico de referencia introducen sesgo en descriptores basados en secuencia (por ejemplo, índice alifático o propensión helicoidal). | `custom_monomers.json` separa `canonical_aa` (para proyección helicoidal) de `delta_mw_vs_canonical`, `pka_sidechain` y `eisenberg_hydrophobicity`, mientras `build_peptide_smiles()` construye el grafo atómico real para `RDKit`. |
| El usuario conoce el contexto de la modificación química y las posiciones que desea conservar; ninguna región se bloquea automáticamente. | Gobernanza de diseño | Una secuencia base con residuos catalíticos o de unión críticos podría mutarse en la diversificación semilla si el usuario no declara bloqueos. | `locked_positions` inicia vacío (`[]`) en todo `PeptideRecord` y se expone explícitamente en el selector manual de `render_p0_seed_library_generator()`. |
| Las modificaciones terminales (`Ac-`, `For-`, `Myr-`, `-NH2`, `-OMe`) pertenecen únicamente a los extremos $N$ y $C$ de la cadena completa. | Truncamiento racional | Al recortar una subsecuencia interna mediante ventana deslizante, los grupos protectores terminales del péptido parental no se transfieren a los nuevos extremos generados. | `sliding_window_truncation()` conserva `n_term_mod` solo cuando `start_0 == 0` y `c_term_mod` solo cuando `end_0 == total_len`, manteniendo los `non_natural_positions` internos remapeados a `pos - start_0`. |
| La arquitectura helicoidal transmembrana requiere acoplamiento hidrofóbico de $20\text{–}23\;\text{aa}$ o actividad superficial de $12\text{–}18\;\text{aa}$, con anclaje aromático $N$-terminal y catiónico $C$-terminal. | Biofísica de membrana | Péptidos $\beta$-lámina, macrocíclicos o activos por receptores específicos pueden ser subvalorados por `membrane_matching_score`. | El usuario puede activar el rango de longitud personalizado (`8–50 aa`) y definir `anchor_motifs` propios sin sesgo fijo por familia. |
| Si `RDKit` o `pyagadir` no están disponibles en el entorno, un modelo aditivo lineal por monómero y la heurística Chou–Fasman preservan el orden relativo de los candidatos. | Disponibilidad de entorno | Los valores de `crippen_logp`, `tpsa` y `exact_mw_atomic` pierden efectos topológicos no aditivos (ciclación, proximidad conformacional) cuando `rdkit_available = False`. | El campo `ChemicalModInfo.rdkit_available` registra explícitamente si el cálculo provino del grafo real `RDKit` o del estimador aditivo `_EMPIRICAL_CRIPPEN_TPSA`. |

---

## 6. Fronteras de uso

La siguiente matriz delimita el dominio operativo verificado en [`src/ingest_panel0.py`](../src/ingest_panel0.py), [`data/monomers/custom_monomers.json`](../data/monomers/custom_monomers.json) y [`ui/sections/p0_sections.py`](../ui/sections/p0_sections.py):

| Escenario o entrada | Estado | Límite técnico real en código | Comportamiento esperado o advertencia |
| :--- | :--- | :--- | :--- |
| Secuencias lineales `FASTA`, `MOD_INLINE`, `BILN` o `HELM` de `PEPTIDE1{...}` compuestas por los 20 AA canónicos, las 5 tapas (`Ac`, `For`, `Myr`, `NH2`, `OMe`) y los 15 monómeros catalogados (`Orn`, `Dab`, `Dap`, `Aib`, `Nle`, `Nva`, `Cha`, `Cit`, `Hyp`, `dK`, `dR`, `dL`, `dF`, `dA`, `dW`). | **Dentro de frontera** | Tokenización exacta en `_tokenize_and_map_residues()`, firma única en `record_chemical_key()`, grafo `RDKit` lineal en `build_peptide_smiles()`. | Se generan `PeptideRecord` completos con descriptores atómicos reales, cálculo M1/M2 y deduplicación independiente de la notación. |
| Enantiómeros D adicionales (`dX` para cualquier aminoácido en `STANDARD_AAS`, por ejemplo `[dV]`, `[dI]`, `[dT]`) no listados explícitamente en `custom_monomers.json`. | **Dentro de frontera** | `_tokenize_and_map_residues()` detecta cualquier token `d` + letra estándar y `_invert_d_enantiomer_smiles()` invierte solo el primer centro quiral $\alpha$. | Se asigna masa e hidrofobicidad de su equivalente canónico `X` (ya que el monómero no tiene entrada propia en `nnaa_defs`), manteniendo la estereoquímica D en `SMILES` y la protección frente a proteasas. |
| Truncamiento por ventana deslizante estándar (`transmembrane_pore`: $20\text{–}23\;\text{aa}$; `carpet_surface`: $12\text{–}18\;\text{aa}$) o personalizado (`8–40` / `8–50 aa`). | **Dentro de frontera** | `sliding_window_truncation()` exige `len(canonical_sequence) >= min_l` (`20`, `12` o `custom_min_len`). | Si la secuencia precursora es más corta que `min_l`, retorna `[]` y la UI muestra mensaje informativo sin modificar el pool. |
| Diversificación semilla (`generate_seed_library`) respetando `locked_positions` y límite mutacional. | **Dentro de frontera** | `max_mut_clamped = max(1, min(int(max_mutations), 5))`; UI restringe `max_mut_seed` a `[1, 5]` y `n_seed_vars` a `[3, 30]`; máximo `n_variants * 15` intentos. | Si casi toda la secuencia está bloqueada (`not mutable_indices`), devuelve `[]`; si la diversidad combinatoria es baja, puede devolver menos variantes que `n_variants`. |
| Entradas `HELM` multicadena o con enlaces laterales (`PEPTIDE1{...}|PEPTIDE2{...}$...`), o cadenas `SMILES` directas sin esqueleto lineal mapeable. | **Uso con cautela** | `parse_modified_sequence_string()` extrae solo la primera coincidencia `\{([^}]+)\}` en `HELM`; `_parse_direct_smiles()` fija `canonical_sequence = ""` e `is_smiles_only = True`. | En `HELM` complejo, los polímeros secundarios o enlaces cruzados se omiten. En `SMILES` directo se calculan descriptores atómicos `RDKit` y `mw`, pero `compute_descriptors()`, rueda helicoidal, truncamiento y biblioteca semilla quedan inaplicables. |
| Entorno sin `RDKit` instalado o monómeros desconocidos entre corchetes `[XYZ]` fuera de `custom_monomers.json` y del patrón `dX`. | **Uso con cautela / Fuera de frontera** | Si `HAS_RDKIT = False`, usa `_EMPIRICAL_CRIPPEN_TPSA`; en `_tokenize_and_map_residues()`, un token `[XYZ]` no reconocido emite `logger.warning` y se omite al no coincidir con `nnaa_lower`, `dX` ni `STANDARD_AAS`. | Desactivar `RDKit` degrada precisión atómica en modificaciones no calibradas (`rdkit_available = False`). Tokens no catalogados quedan registrados en log y se omiten del esqueleto; si no queda ningún monómero reconocido, `parse_batch_input()` descarta la entrada y registra el error en `errors_out`. |
| Péptidos cíclicos cabeza-cola, macrociclos por puente disulfuro, dendrímeros ramificados o conjugados poliméricos representados en `MOD_INLINE` o enviados al escáner de truncamiento / biblioteca semilla. | **Fuera de frontera** | `build_peptide_smiles()` concatena bloques exclusivamente lineales $N \rightarrow C$; `sliding_window_truncation()` asume ventanas contiguas lineales. | La topología cíclica o ramificada no se modela en el esqueleto peptídico lineal; requiere representación `SMILES` directa (sin análisis helicoidal) o edición externa antes de reingresar variantes lineales. |

---

## 7. Manual de usuario (lógica de negocio)

### Prerrequisitos

1. Tener activa la aplicación Streamlit (`app.py`) en la página **`Panel 0: Ingesta`** (`url_path="panel0"`).
2. Verificar en la barra lateral el **Plan de Direccionamiento** (`MIXED_DUAL`, `AMP_FOCUSED` o `ACP_FOCUSED`), ya que cada candidato incorporado en el Panel 0 dispara automáticamente su evaluación funcional inicial en el Módulo 2.
3. Si se requieren monómeros no naturales adicionales a los 15 incluidos por defecto, declararlos previamente en [`data/monomers/custom_monomers.json`](../data/monomers/custom_monomers.json) respetando las claves `canonical_aa`, `delta_mw_vs_canonical`, `charge_ph7_4`, `pka_sidechain` y `eisenberg_hydrophobicity`.

### Flujo operativo paso a paso (`ui/sections/p0_sections.py`)

1. **Sección 1 — Carga de Secuencias (`render_p0_sequence_ingest`):**
   - Seleccionar **Formato de entrada:** (`AUTO` recomendado, o forzar `FASTA`, `MOD_INLINE`, `BILN`, `HELM`, `SMILES`).
   - Elegir **Origen de entrada:** `"Pegar texto"` (área de texto `p0_raw_text_area` precargada con ejemplos `Ac-...[Orn]...-NH2` y `[dK]`) o `"Subir archivo"` (`.fasta`, `.fa`, `.txt`, `.csv` en `p0_file_uploader`).
   - Pulsar **`➕ Procesar e Incorporar al Peptide Pool`**: el sistema ejecuta `parse_batch_input(..., generation=0, origin_module="Panel0_Ingest")`, deduplica químicamente respecto al pool activo mediante `deduplicate_records_by_chemistry()`, enciende `Gen_0` (`ensure_generation_active(0)`), invalida cachés derivados conservando modelos 3D existentes y recarga la vista.
2. **Sección 2 — Verificación en el Catálogo de Monómeros (`render_p0_monomer_catalog`):**
   - Consultar la tabla interactiva de tokens (`[Orn]` a `[dW]`) y el desplegable de modificaciones terminales (`Ac-`, `For-`, `Myr-`, `-NH2`, `-OMe`) para confirmar equivalentes canónicos y contribuciones de masa/carga antes de redactar notaciones `MOD_INLINE`.
3. **Sección 3 — Ajuste Racional de Longitud / Truncamiento (`render_p0_truncation_scanner`):**
   - Seleccionar la **Secuencia precursora a recortar:** (`p0_trunc_parent_id`) y el **Modo biofísico de interacción con membrana:** (`"transmembrane_pore"` `20–23 aa` o `"carpet_surface"` `12–18 aa`).
   - Ajustar **Mostrar mejores N subsecuencias:** (defecto `8`, rango `3–25`) y, opcionalmente, abrir **Opciones avanzadas de truncamiento** para activar `"Rango de longitud personalizado"` (`8–50 aa`) o definir `anchor_motifs` separados por coma (por ejemplo, `GFL, KAVK`).
   - Inspeccionar la tabla ordenada por `membrane_matching_score`, marcar las ventanas deseadas en el multiselector y pulsar **`✂️ Incorporar Subsecuencias Seleccionadas al Pool`**; los recortes ingresan como `Gen_{padre+1}` con `origin_module="Panel0_Truncation"`.
4. **Sección 4 — Diversificación Inicial Opcional (`render_p0_seed_library_generator`):**
   - Elegir la **Secuencia base para diversificar:** (`seed_parent_select_id`).
   - Fijar **Máximo de mutaciones simultáneas** (defecto `3`, rango estricto `1–5`), **Número de variantes semilla a generar** (defecto `8`, rango `3–30`) y marcar manualmente en **Posiciones a conservar/bloquear manualmente** los residuos que no deben mutar (vacío `[]` por defecto).
   - Pulsar **`🌱 Generar y Añadir Biblioteca Semilla al Pool`**: utiliza semilla determinista incremental (`42 + p0_seed_nonce`) e inyecta variantes únicas como `Gen_{padre+1}` (`origin_module="Panel0_SeedLibrary"`).

### Interpretación de alertas, errores frecuentes y acciones correctivas

| Mensaje o situación observada | Causa técnica | Acción correctiva recomendada |
| :--- | :--- | :--- |
| `⚠️ Error de formato: ... SMILES inválido o no parseable por RDKit` | Cadena `SMILES` mal formada o con caracteres no válidos para `Chem.MolFromSmiles()`. | Corregir paréntesis/anillos del `SMILES` o cambiar el selector de formato a `MOD_INLINE`/`BILN` si se trata de una secuencia peptídica anotada. |
| `Todas las secuencias (N) ya existían químicamente en el Peptide Pool.` | `record_chemical_key()` detectó la misma secuencia canónica y firma de modificación aunque variara la notación (por ejemplo, `FASTA` vs `BILN`). | No requiere acción; evita duplicidad en análisis posteriores. Si se desea variar la secuencia, usar el generador semilla o editar la modificación terminal. |
| `La secuencia seleccionada (L aa) es más corta que la ventana mínima del modo elegido.` | En `transmembrane_pore` se requieren $\ge 20\;\text{aa}$ y en `carpet_surface` $\ge 12\;\text{aa}$. | Cambiar a modo `"carpet_surface"` (`12–18 aa`) o habilitar `"Rango de longitud personalizado"` en opciones avanzadas. |
| `No se encontraron secuencias válidas para incorporar.` | La entrada contiene solo comentarios `#`, líneas vacías o tokens entre corchetes no reconocidos en `custom_monomers.json`. | Verificar la ortografía de los monómeros (por ejemplo `[Orn]`, `[dK]`) contra la tabla de la Sección 2. |
| Generación de variantes semilla menor a la solicitada (`< n_variants`) | Exceso de posiciones bloqueadas manualmente reduce el espacio combinatorio por debajo de `n_variants` en `n_variants * 15` intentos. | Reducir el número de posiciones bloqueadas o disminuir `n_variants`. |

---

## 8. Interrelación con los demás módulos

| Dirección | Módulo enlazado | Contrato / artefacto exacto | Propósito en el ciclo DBTL |
| :--- | :--- | :--- | :--- |
| **Bidireccional (Síncrono)** | [Módulo 1 — Descriptores y Desarrollabilidad](01_modulo1_descriptores_desarrollabilidad.md) | `enrich_peptide_record()`, `compute_descriptors()`, `compute_helical_vector()`, `AA_RESIDUE_MASS`, `WATER_MASS`, `STANDARD_AAS` | En cada ingesta, truncamiento o variante semilla, el Panel 0 invoca al Módulo 1 para calcular el vector fisicoquímico, la hélice $\alpha$ y el reporte de desarrollabilidad antes de almacenar el `PeptideRecord`. |
| **Downstream** | [Módulo 2 — Predicción Funcional Calibrada](02_modulo2_prediccion_funcional_plm_conformal.md) | `build_peptide_smiles()`, `load_monomer_dictionary()`, `ChemicalModInfo.smiles`, `FilterConfig`, `verify_system_controls()` | `src/ml_predictors_mod2.py` reutiliza `build_peptide_smiles()` para generar fingerprints `ECFP6` quirales sensibles a NNAAs y extremos; además, `verify_system_controls()` valida los controles `C0–C4` frente a las reglas `FilterConfig` de M2. |
| **Downstream** | [Módulo 3 — Bóveda, Topología y MSA](03_modulo3_boveda_topologia_msa.md) | `parse_modified_sequence_string()`, `ChemicalModInfo.modification_signature`, `PeptideVaultDB` | `src/vault/store_duckdb.py` emplea el traductor del Panel 0 para normalizar registros con modificaciones antes de indexarlos con clave `sequence::modification_signature` en `data/peptide_vault.duckdb`. |
| **Bidireccional (Ciclo DBTL)** | [Panel 4 — Mutagénesis y Vanguard MOEA](04_panel4_mutagenesis_vanguard_moea.md) | `format_modified_sequence()`, `load_monomer_dictionary()`, `record_chemical_key()`, `PeptideRecord.locked_positions` | El Panel 4 toma como semilla los candidatos ingresados o truncados en Panel 0, respeta las `locked_positions` y usa `format_modified_sequence()` y `record_chemical_key()` para formatear y deduplicar mutantes `Gen_N+1`. |
| **Downstream / Retroalimentación** | [Panel 5 — Validación 3D y Active Learning](05_panel5_validacion_3d_active_learning.md) | `parse_modified_sequence_string()`, `load_monomer_dictionary()`, `st.session_state["p5_structure_3d_reports"]` | `src/al/csv_ingest.py` traduce notaciones modificadas procedentes de ensayos *wet-lab* CSV mediante el diccionario de monómeros del Panel 0; al incorporar nuevos péptidos en Panel 0, `invalidate_derived_caches(keep_3d_ids=...)` preserva modelos 3D ya calculados. |
| **Upstream / Orquestación** | [Panel 6 — Autopilot DBTL y Calibración](06_panel6_autopilot_dbtl_calibracion.md) | `parse_modified_sequence_string()`, `sliding_window_truncation()`, `generate_seed_library()` | `src/autopilot/runner.py` y `src/autopilot/stages.py` automatizan ingesta, truncamiento y expansión semilla desde una única secuencia inicial en campañas DBTL desatendidas. |
| **Transversal** | [Infraestructura, Sesiones, Reportes y UI](07_infraestructura_sesiones_reportes_storage.md) | `AppSessionState` (`peptide_pool`, `active_generations`, `monomer_dict`, `p0_seed_nonce`), `invalidate_derived_caches()`, `ensure_generation_active()` | Garantiza persistencia atómica de secuencias y modificaciones en sesiones JSON v2.0, control de generaciones activas en barra lateral y reporte de `HAS_RDKIT`. |

### Efecto en cascada al modificar parámetros en el Panel 0

Cualquier incorporación en el Panel 0 (ingesta `Gen_0`, truncamiento o biblioteca semilla `Gen_N+1`) modifica `st.session_state["peptide_pool"]` y desencadena inmediatamente tres acciones en cascada: (1) enriquecimiento completo M1 + Desarrollabilidad + M2 en cada nuevo `PeptideRecord`, (2) activación automática del interruptor `toggle_pool_Gen_#` en la barra lateral (`ensure_generation_active()`), y (3) limpieza total de cachés analíticos downstream (`mod3_topology_cache`, `mod3_last_knn_hits`, `mod3_msa_result`, `p4_motor_a_results`, `p4_motor_b_results`, `p5_al_candidates`, `p5_bo_result` y paquetes de exportación preparados) mediante `invalidate_derived_caches()`, asegurando que ningún módulo posterior muestre análisis obsoletos respecto al nuevo estado del pool.

---
[Índice de Referencia](README.md) | [Siguiente: Módulo 1 →](01_modulo1_descriptores_desarrollabilidad.md)
