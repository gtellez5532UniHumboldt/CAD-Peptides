# Informe de Referencia Técnica — Módulo 1: Descriptores Fisicoquímicos y Desarrollabilidad Preclínica

El **Módulo 1** resuelve la caracterización biofísica, geométrica y de viabilidad farmacéutica temprana de todos los candidatos del conjunto activo `st.session_state["peptide_pool"]` dentro del ciclo **DBTL** de **CAD-Peptides**. Calcula el repertorio ampliado de descriptores fisicoquímicos 1D/2D (incluyendo carga exacta dependiente del pH para sangre, referencia neutra y microambiente tumoral ácido), proyecta la topografía anfipática de hélice $\alpha$ ($100^\circ/\text{residuo}$), evalúa de forma determinista cuatro ejes de desarrollabilidad preclínica (proteólisis, agregación amiloide `AGGRESCAN`, solubilidad acuosa intrínseca y dificultad de síntesis `Fmoc-SPPS`) y genera las visualizaciones interactivas en `Plotly` que alimentan la selección manual de bloqueos posicionales y el diseño dirigido hacia los Módulos 2–3 y el Panel 4.

| Campo | Detalle |
| :--- | :--- |
| **Módulos / archivos fuente** | [`src/descriptors_mod1.py`](../src/descriptors_mod1.py) (fachada pública), [`src/descriptors/__init__.py`](../src/descriptors/__init__.py), [`src/descriptors/scales.py`](../src/descriptors/scales.py), [`src/descriptors/physics.py`](../src/descriptors/physics.py), [`src/descriptors/plots.py`](../src/descriptors/plots.py), [`src/developability.py`](../src/developability.py), [`src/models.py`](../src/models.py), [`ui/sections/m1_sections.py`](../ui/sections/m1_sections.py), [`ui/pages/m1_descriptors.py`](../ui/pages/m1_descriptors.py) |
| **Interfaz UI / CLI** | Página Streamlit `Módulo 1: Descriptores` (`url_path="mod1"` en [`app.py`](../app.py)); API Python importable desde `src.descriptors_mod1` y `src.developability` (sin CLI dedicado). |
| **Entradas principales** | `st.session_state["peptide_pool"]` (`List[PeptideRecord]`), catálogo [`custom_monomers.json`](../data/monomers/custom_monomers.json), `locked_positions` (manual por el usuario), configuración de gráficos (`polar_arc_half_width_deg`, ejes de `PLOTTABLE_DESCRIPTOR_LABELS`, método `linkage`). |
| **Salidas principales** | Objetos `PhysicochemicalDescriptors`, `HelicalVectorResult`, `DevelopabilityReport` y disparo de `FunctionalPrediction` mediante `enrich_peptide_record()`; `DataFrame` plano (`records_to_dataframe()`); 4 visualizaciones interactivas (`Plotly`). |
| **Dependencias opcionales y fallback** | **`Biopython`** (`Bio.SeqUtils.ProtParam.ProteinAnalysis`, `HAS_BIOPYTHON`): cálculo de `instability_index`, con respaldo exacto a la matriz `_DIWV_MATRIX_RAW` de Guruprasad. **`pyagadir`** (`HAS_PYAGADIR`): cálculo de `%` de hélice $\alpha$ cuando no hay NNAAs, con respaldo a heurística Chou–Fasman + correcciones para `Ac`, `NH2`, `Aib`, `P` interna y D-aminoácidos. **`Plotly`** (`HAS_PLOTLY`): requerido para renderizado gráfico. Escalas estándar (`ExPASy`/`peptides`/`peptidy`/`modlAMP`) implementadas nativamente de forma vectorizada en `src/descriptors/scales.py`. |

---

## 1. Definiciones básicas

### Glosario técnico

| Término | Definición operativa en el Módulo 1 | Unidad / Rango |
| :--- | :--- | :--- |
| **Carga neta por pH ($Z$)** | Carga eléctrica teórica calculada con la ecuación de Henderson–Hasselbalch y $\text{p}K_a$ de Lehninger a $\text{pH}\;7.4$ (sangre), $7.0$ (referencia) y $6.4$ (microambiente tumoral ácido). | $e$ (cargas elementales) |
| **$\Delta Z_{\text{tumor-blood}}$** | Diferencial de carga `net_charge_ph6_4 - net_charge_ph7_4`, que cuantifica la protonación selectiva de Histidinas en tumores ácidos. | $e$ |
| **Punto isoeléctrico ($\text{pI}$)** | pH al cual la carga neta teórica $Z(\text{pH}) = 0$, estimado mediante bisección numérica con la escala $\text{p}K_a$ de EMBOSS. | Unidades de pH $[0, 14]$ |
| **Momento hidrofóbico ($\mu_H$)** | Magnitud vectorial de Eisenberg que mide la segregación espacial entre caras polar y apolar en una hélice $\alpha$ ideal ($100^\circ/\text{residuo}$). | Adimensional ($\ge 0$) |
| **Ángulos de cara ($\phi_{\text{apolar}}, \phi_{\text{polar}}$)** | Orientación angular del centro de la cara apolar ($\text{atan2}(\mu_{y,\text{global}}, \mu_{x,\text{global}})$) y de la cara polar opuesta ($\phi_{\text{apolar}} + 180^\circ$). | Grados $[0^\circ, 360^\circ)$ |
| **Desfase angular ($\Delta\phi_i$)** | Distancia angular mínima en $[0^\circ, 180^\circ]$ de cada residuo $i$ respecto a $\phi_{\text{polar}}$ o $\phi_{\text{apolar}}$. | Grados $[0^\circ, 180^\circ]$ |
| **GRAVY** | *Grand Average of Hydropathy*: promedio aritmético de los valores de hidropatía de Kyte–Doolittle a lo largo de la secuencia. | Adimensional |
| **Índice Alifático (AI)** | Volumen relativo ocupado por cadenas laterales alifáticas (`A`, `V`, `I`, `L`), asociado a termoestabilidad e inserción hidrofóbica. | Adimensional |
| **Índice de Inestabilidad (II)** | Suma ponderada de pesos dipeptídicos (`DIWV`) de Guruprasad; valores $< 40$ predicen estabilidad metabólica en solución. | Adimensional |
| **Índice de Boman** | Promedio de energía libre de solvatación invertida por residuo (`BOMAN_SCALE`); valores $\ge 2.48\;\text{kcal/mol}$ sugieren alta afinidad por proteínas. | $\text{kcal/mol}$ |
| **`AGGRESCAN` ($a3v$, $a4v$)** | Escala empírica de agregación amiloide por residuo ($a3v$) y promedio móvil en ventana de 5 aminoácidos ($a4v$; hotspot si $a4v > -0.02$). | Adimensional |
| **Dificultad `Fmoc-SPPS`** | Puntuación heurística de complejidad en síntesis en fase sólida considerando longitud, tramos hidrofóbicos/$\beta$-ramificados y motivos lábiles. | Escala $[0, 100]$ |

### Cobertura de descriptores y entidades de datos (`src/models.py` y `src/descriptors/scales.py`)

El repertorio analítico de **CAD-Peptides** se organiza en cuatro contenedores complementarios:
1. **`PhysicochemicalDescriptors`**: agrupa **25 descriptores escalares** (`length`, `mw`, `pi`, `net_charge_ph7_4`, `net_charge_ph7_0`, `net_charge_ph6_4`, `delta_charge_tumor_blood`, `charge_density`, `aliphatic_index`, `gravy`, `hydrophobicity_eisenberg`, `hydrophobic_ratio`, `boman_index`, `instability_index`, `aromaticity`, `flexibility_avg`, `shannon_entropy`, `extinction_coeff_reduced`, `biosynthesis_energy_cost`, `basic_fraction`, `acidic_fraction`, `polar_neutral_fraction`, `k_to_r_ratio`, `half_life_min`, `non_polar_pct`), junto con los diccionarios de abundancia (`aa_counts`, `aa_frequencies` para los 20 residuos canónicos).
2. **`HelicalVectorResult` y `ResidueWheelPoint`**: almacenan `mu_h`, `mu_h_global`, `mu_h_window_size`, `mu_x`, `mu_y`, `phi_apolar_deg`, `phi_polar_deg`, `helix_propensity_pct`, fracciones de estructura secundaria (`sec_struct_helix_frac`, `sec_struct_turn_frac`, `sec_struct_sheet_frac`), `conformational_warnings` y las coordenadas polares/cartesianas de cada residuo en `wheel_points`.
3. **`DevelopabilityReport`**: registra conteos y posiciones de clivaje para Tripsina, Quimotripsina, Elastasa y Pepsina, `proteolysis_density_per_10aa`, `proteolysis_protection_pct`, métricas `AGGRESCAN` (`aggregation_score`, `max_aggregation_window`, `aggregation_hotspots`), `solubility_score`, `spps_difficulty_score`, `spps_flags`, `conformational_warnings`, `developability_score` y `developability_pass`.
4. **Catálogo en UI (`PLOTTABLE_DESCRIPTOR_LABELS` y `_M1_ALL_TABLE_COLS`)**: el módulo expone **47 descriptores fisicoquímicos, estructurales, atómicos (`RDKit`) y de desarrollabilidad** en el menú graficable más **24 métricas funcionales, conformales y de Dominio de Aplicabilidad (M2)** (**71 variables en `PLOTTABLE_DESCRIPTOR_LABELS`**; la suite de 48 descriptores de diseño corresponde a las 47 variables biofísicas/atómicas/desarrollabilidad junto con los metadatos de tabla maestra de 49 columnas `_M1_ALL_TABLE_COLS`).

---

## 2. Detalle metodológico

### Flujo de enriquecimiento y análisis multidimensional

```mermaid
flowchart TD
    A["PeptideRecord en peptide_pool"] --> B["compute_descriptors(): MW, pI, Carga 7.4/7.0/6.4, AI, GRAVY, Boman, II, t1/2"]
    A --> C["compute_helical_vector(): Rueda 100 grados/residuo, muH global/ventana w=11, phi_polar/apolar"]
    A --> D["compute_developability(): Proteolisis, AGGRESCAN a3v/a4v, Solubilidad, Fmoc-SPPS"]
    B --> E["enrich_peptide_record(): Integra M1 + Desarrollabilidad + Evaluacion M2"]
    C --> E
    D --> E
    E --> F["records_to_dataframe(): Tabla plana (49 cols) y linaje Padre -> Hijo"]
    F --> G["plot_helical_wheel(): Rueda interactiva + bloqueos manuales"]
    F --> H["plot_chemical_space_2d(): Dispersion 4D (X, Y, Color, Tamano)"]
    F --> I["plot_response_surface_3d(): Malla 45x45 + soporte IDW + griddata"]
    F --> J["plot_hierarchical_clustering(): Z-score + pdist + linkage + Heatmap"]
```

### 2.1 Descriptores globales y selectividad electrostática por pH

1. **Masa molecular modificada (`_compute_modified_mw`):** parte de las masas promedio por residuo de `AA_RESIDUE_MASS` más $\text{H}_2\text{O} = 18.01528\;\text{Da}$, ajustando por tapas terminales y NNAAs:

$$\text{MW} = \sum_{i=1}^{L} \text{MW}(aa_i) + 18.01528 + \Delta\text{MW}_{N} + \Delta\text{MW}_{C} + \sum_{k \in \text{NNAA}} \Delta\text{MW}_k$$

2. **Carga neta exacta por Henderson–Hasselbalch (`calculate_net_charge`) y selectividad tumoral ($\Delta Z$):** emplea la escala `PKA_LEHNINGER` ($\text{N\_term}=9.69$, $\text{C\_term}=2.34$, $\text{K}=10.50$, $\text{R}=12.48$, $\text{H}=6.00$, $\text{D}=3.86$, $\text{E}=4.25$, $\text{C}=8.33$, $\text{Y}=10.07$). Los extremos bloqueados anulan la ionización terminal (`Ac`/`For`/`Myr` fijan $Q_N = 0$; `NH2`/`OMe` fijan $Q_C = 0$), mientras que los NNAAs con `pka_sidechain` reemplazan la contribución de su residuo canónico:

$$Z(\text{pH}) = Q_+(\text{pH}) - Q_-(\text{pH})$$

$$Q_+(\text{pH}) = \frac{\mathbb{I}_{\text{N-libre}}}{1 + 10^{\text{pH} - \text{p}K_{a,N}}} + \sum_{i \in \{K,R,H,\text{NNAA}_+\}} \frac{1}{1 + 10^{\text{pH} - \text{p}K_{a,i}}}$$

$$Q_-(\text{pH}) = \frac{\mathbb{I}_{\text{C-libre}}}{1 + 10^{\text{p}K_{a,C} - \text{pH}}} + \sum_{j \in \{D,E,C,Y,\text{NNAA}_-\}} \frac{1}{1 + 10^{\text{p}K_{a,j} - \text{pH}}}$$

Se evalúa a $\text{pH} \in \{7.4,\, 7.0,\, 6.4\}$, calculando el diferencial de activación en microambiente tumoral ácido y la densidad de carga fisiológica:

$$\Delta Z_{\text{tumor-blood}} = Z(6.4) - Z(7.4), \qquad \rho_Z = \frac{Z(7.4)}{L}$$

3. **Punto isoeléctrico (`calculate_isoelectric_point`):** resuelve $Z(\text{pH}) = 0$ mediante **60 iteraciones de bisección** en $[0.0, 14.0]$ utilizando `PKA_EMBOSS` ($\text{N\_term}=8.6$, $\text{C\_term}=3.6$, $\text{K}=10.8$, $\text{R}=12.5$, $\text{H}=6.5$, $\text{D}=3.9$, $\text{E}=4.1$, $\text{C}=8.5$, $\text{Y}=10.1$) más `pka_sidechain` de NNAAs.

4. **Hidrofobicidad, estabilidad e índices composicionales (`compute_descriptors`):**
   - **GRAVY (`gravy`):** promedio de `KYTE_DOOLITTLE_SCALE` (con `_NNAA_KD_DEFAULTS` cuando existen NNAAs en `non_nat_map`): $\text{GRAVY} = \frac{1}{L}\sum_{i=1}^L H_{\text{KD}}(i)$.
   - **Razón hidrofóbica (`hydrophobic_ratio`):** fracción de residuos en `HYDROPHOBIC_RESIDUES = {A, C, F, I, L, M, V}` (o con `category == "hydrophobic"` en NNAAs) sobre $L$.
   - **Índice Alifático de Ikai (`aliphatic_index`):** con $X_{aa} = 100 \cdot \frac{N(aa)}{L}$,
     $$\text{AI} = X_A + 2.9\,X_V + 3.9\,(X_I + X_L)$$
   - **Índice de Inestabilidad de Guruprasad (`calculate_instability_index`):** usa `Bio.SeqUtils.ProtParam.ProteinAnalysis(clean_seq).instability_index()` si `HAS_BIOPYTHON`, o directamente `_DIWV_MATRIX_RAW`:
     $$\text{II} = \frac{10}{L}\sum_{i=1}^{L-1} \text{DIWV}(aa_i,\, aa_{i+1})$$
   - **Índice de Boman (`boman_index`):** promedio de `BOMAN_SCALE` (escala de Radzicka–Wolfenden invertida en $\text{kcal/mol}$): $\text{BI} = \frac{1}{L}\sum_{i=1}^L \text{BOMAN\_SCALE}(aa_i)$.
   - **Aromaticidad, flexibilidad, entropía, extinción molar y costo metabólico:**
     $$\text{Aromaticidad} = \frac{N_F + N_W + N_Y}{L}, \qquad \text{Flexibilidad} = \frac{1}{L}\sum_{i=1}^L \text{Flex}_{\text{Vihinen}}(aa_i)$$
     $$H_{\text{Shannon}} = -\sum_{aa:\,c_{aa}>0} \frac{c_{aa}}{L}\log_2\!\left(\frac{c_{aa}}{L}\right), \qquad \varepsilon_{280} = 1490\,N_Y + 5500\,N_W\;(\text{M}^{-1}\text{cm}^{-1})$$
     además de `biosynthesis_energy_cost` (promedio de `AKASHI_ENERGY_COST` en equivalentes de ATP/residuo), fracciones `basic_fraction`, `acidic_fraction`, `polar_neutral_fraction` y `k_to_r_ratio` $= N_K / (N_K + N_R)$.
   - **Vida media analítica de Cavaco (`calculate_cavaco_half_life`):** con $\text{NP}_{\%}$ como porcentaje de residuos en `{A, C, G, I, L, M, F, P, W, Y, V}`, $W_{\text{flag}} = \mathbb{I}(N_W \ge 1)$, $Y_{\text{flag}} = \mathbb{I}(N_Y \ge 2)$ e $\text{IP}_{\text{flag}} = \mathbb{I}(\text{pI} > 10.0)$:
     $$\ln(t_{1/2}) = 2.226 + 0.053\,\text{NP}_{\%} - 1.515\,W_{\text{flag}} + 1.290\,Y_{\text{flag}} - 1.052\,\text{IP}_{\text{flag}}, \qquad t_{1/2} = e^{\ln(t_{1/2})}\;(\text{min})$$

### 2.2 Geometría de hélice alfa ($100^\circ/\text{residuo}$) y momento hidrofóbico ($\mu_H$)

En `compute_helical_vector()` (paso angular $\Delta\delta = 100.0^\circ$, equivalente a $3.6\text{ residuos/vuelta}$), cada residuo $i \in \{1,\dots,L\}$ recibe su fase angular $\delta_i = 100^\circ\,(i - 1) \pmod{360^\circ}$ y su hidrofobicidad $H_i$ de `EISENBERG_SCALE` (o `eisenberg_hydrophobicity` en `custom_monomers.json` si es NNAA/D-aa).

El vector global sobre toda la secuencia se calcula como:

$$\mu_{x,\text{global}} = \frac{1}{L}\sum_{i=1}^{L} H_i \cos(\delta_i), \qquad \mu_{y,\text{global}} = \frac{1}{L}\sum_{i=1}^{L} H_i \sin(\delta_i), \qquad \mu_{H,\text{global}} = \sqrt{\mu_{x,\text{global}}^2 + \mu_{y,\text{global}}^2}$$

Cuando $L \ge 11$ (`window_size=11`), se evalúa el momento anfipático local máximo en todas las ventanas deslizantes de $w = 11$ residuos:

$$\mu_H = \max_{0 \le s \le L - w} \sqrt{\left(\frac{1}{w}\sum_{k=s}^{s+w-1} H_k \cos\delta_k\right)^2 + \left(\frac{1}{w}\sum_{k=s}^{s+w-1} H_k \sin\delta_k\right)^2}$$

La orientación de las caras apolar y polar deriva del vector global:

$$\phi_{\text{apolar}} = \text{atan2}(\mu_{y,\text{global}},\, \mu_{x,\text{global}}) \pmod{360^\circ}, \qquad \phi_{\text{polar}} = (\phi_{\text{apolar}} + 180^\circ) \pmod{360^\circ}$$

manteniendo coherencia direccional en los componentes exportados ($\mu_x = \mu_H\cos\phi_{\text{apolar}}$, $\mu_y = \mu_H\sin\phi_{\text{apolar}}$). Para cada residuo se calcula la distancia angular mínima en $[0^\circ, 180^\circ]$:

$$\Delta\phi(\delta_i, \phi) = \left|\big((\delta_i - \phi + 180^\circ) \bmod 360^\circ\big) - 180^\circ\right|$$

y para la proyección gráfica en espiral cuando $L > 18$, cada punto se ubica en capas concéntricas de radio $r_i = 1.0 + 0.22\,\lfloor (i-1)/18 \rfloor + 0.008\,((i-1)\bmod 18)$.

La propensión a hélice $\alpha$ (`estimate_helix_propensity`) invoca `pyagadir.predict(sequence, ncap, ccap)` si `HAS_PYAGADIR` y no existen NNAAs; en caso contrario aplica la heurística calibrada con `HELIX_PROPENSITY_SCALE` (Chou–Fasman):

$$H_{\%\text{hélice}} = \text{clip}\!\left((\bar{P}_\alpha - 0.65)\cdot 115.0 - 9.5\,N_{P,\text{int}} + B_{\text{cap}} + \min(20.0, 8.0\,N_{\text{Aib}}) - D_{\text{D-aa}},\; 5.0,\; 98.0\right)$$

donde $B_{\text{cap}}$ suma $+4.5$ si `n_term_mod == "Ac"` y $+5.5$ si `c_term_mod == "NH2"`, $N_{P,\text{int}}$ cuenta prolinas fuera de los dos extremos, y $D_{\text{D-aa}} = \min(35.0,\, 10.5\,N_{\text{D-aa}})$ para diastereómeros mixtos ($0 < N_{\text{D-aa}} < L$).

### 2.3 Desarrollabilidad preclínica determinista (`src/developability.py`)

El módulo evalúa cuatro dimensiones independientes y las agrega en un puntaje compuesto en $[0, 1]$:

1. **Susceptibilidad proteolítica (`analyze_proteolytic_cleavage`):** inspecciona cada enlace peptídico $P_1\text{–}P_1'$ ($i, i+1$) para cuatro proteasas, aplicando la regla clásica de Keil (inmune si $P_1' = \text{P}$) y marcando el sitio como protegido si $P_1$ o $P_1'$ contiene un D-aminoácido o un NNAA de `PROTEASE_BLOCKING_NNAAS` (`Orn`, `Dab`, `Dap`, `Aib`, `Nle`, `Nva`, `Cha`, `Cit`, `Hyp`):
   - **Tripsina:** $P_1 \in \{K, R\}$ y $P_1' \neq P$.
   - **Quimotripsina:** $P_1 \in \{F, W, Y, L\}$ y $P_1' \neq P$.
   - **Elastasa de neutrófilos:** $P_1 \in \{V, A, I\}$ y $P_1' \neq P$.
   - **Pepsina:** $(P_1 \in \{F, L, W, Y\} \lor P_1' \in \{F, L, W, Y\})$ y $P_1' \neq P$.
   Calcula el porcentaje de protección $\%\text{Prot} = 100 \cdot \frac{N_{\text{prot}}}{N_{\text{unprot}} + N_{\text{prot}}}$ ($100\%$ si no hay sitios detectados) y la densidad de sitios vulnerables por cada 10 residuos ($\rho_{\text{prot}} = 10\,N_{\text{unprot}}/L$).

2. **Agregación amiloide `AGGRESCAN` (`analyze_aggregation_aggrescan`):** evalúa la escala empírica `AGGRESCAN_A3V` (desde $D = -1.836$ hasta $I = +1.822$), reporta el promedio global $a3v$ y calcula las medias móviles de ventana $w = 5$ ($a4v$). Las ventanas contiguas con $a4v > -0.02$ (`hotspot_threshold`) se agrupan como *hotspots* de agregación y se extrae $\max(a4v)$.

3. **Solubilidad acuosa intrínseca (`analyze_intrinsic_solubility`):** promedia `INTRINSIC_SOLUBILITY_SCALE`, reescala el rango $[-0.65, +0.75]$ a $[0, 1]$, suma un bono coloidal por repulsión electrostática si $|Z_{7.4}| \ge 1.5$ (o penaliza $-0.18$ cerca de neutralidad) y resta penalizaciones si `hydrophobic_ratio > 0.55` o si la fracción aromática supera $0.25$:
   $$S_{\text{sol}} = \text{clip}\!\left(\frac{\bar{s}_{\text{res}} + 0.65}{1.40} + B_{\text{carga}} - 0.90\max(0, \text{HR} - 0.55) - 0.70\max(0, f_{\text{arom}} - 0.25),\; 0,\; 1\right)$$

4. **Dificultad de síntesis `Fmoc-SPPS` (`analyze_spps_difficulty`, escala $[0, 100]$):** acumula penalizaciones por longitud $> 30\;\text{aa}$, corridas hidrofóbicas continuas $\ge 5\;\text{aa}$ (`{A,V,I,L,M,F,W}`), tramos $\beta$-ramificados $\ge 3\;\text{aa}$ (`{V,I,T}`), motivos de aspartimida (`DG`, `DS`, `DN`, `DD`, `DA`), presencia de `C` (dimerización) y `M` (oxidación), `Q` N-terminal sin protección (ciclación a piroglutamato), motivo `PP`, pares `[Aib]` adyacentes y fracción hidrofóbica $> 65\%$.

5. **Puntaje compuesto y umbral de aprobación (`compute_developability`):**
   $$S_{\text{dev}} = 0.30\,S_{\text{prot}} + 0.25\,S_{\text{agg}} + 0.25\,S_{\text{sol}} + 0.20\,S_{\text{spps}}$$
   donde $S_{\text{prot}} = \text{clip}(1 - \max(0, \frac{\rho_{\text{prot}} - 2.0}{10.0}) - \max(0, \frac{\rho_{\text{tripsina}} - 3.5}{8.0}), 0, 1)$, $S_{\text{agg}} = \text{clip}(1 - \max(0, \frac{\max(a4v) - 0.35}{1.15}), 0, 1)$ y $S_{\text{spps}} = \text{clip}(1 - \text{SPPS}/100, 0, 1)$. El criterio `developability_pass` exige simultáneamente $\max(a4v) \le 1.05$, $S_{\text{sol}} \ge 0.30$, $\text{SPPS} < 60.0$ y $\rho_{\text{tripsina}} \le 6.0$.

### 2.4 Visualizaciones interactivas (`src/descriptors/plots.py`)

- **Rueda helicoidal (`plot_helical_wheel`):** diferencia residuos básicos (`#2563EB`), ácidos (`#DC2626`), polares neutros (`#10B981`) e hidrofóbicos junto al arco de la cara apolar en gris (`#64748B`), dibuja el arco polar en azul (`#2563EB`), traza la flecha de $\mu_H$ en dirección $\phi_{\text{apolar}}$ y marca con `🔒` y borde oscuro (`#111827`) las posiciones bloqueadas manualmente.
- **Espacio químico 2D (`plot_chemical_space_2d`):** dispersión interactiva de cuatro dimensiones (`x_col`, `y_col`, color en escala `Viridis`, tamaño normalizado entre `12` y `32` px) con soporte de selección (`points`, `box`, `lasso`) sincronizada bidireccionalmente con la tabla maestra.
- **Superficies topográficas 3D (`plot_response_surface_3d`):** genera una malla uniforme de $45 \times 45$ (`grid_res=45`) expandida un $18\%$ en ambos ejes, añade una grilla de $6 \times 6 = 36$ puntos de soporte mediante ponderación inversa a la distancia (IDW) para estabilizar bordes, e interpola con `scipy.interpolate.griddata` usando método `"cubic"` con relleno jerárquico `"linear"` y `"nearest"` para valores `NaN`.
- **Clustering jerárquico (`plot_hierarchical_clustering`):** estandariza la matriz seleccionada a puntuaciones $Z$ ($z_{ij} = \frac{x_{ij} - \bar{x}_j}{\sigma_j}$, manteniendo divisor $1.0$ si $\sigma_j < 10^{-8}$), calcula distancias pareadas (`scipy.spatial.distance.pdist`), ejecuta agrupamiento aglomerativo (`scipy.cluster.hierarchy.linkage`; si `method="ward"` y `metric != "euclidean"`, conmuta automáticamente a `"average"`) y acopla dendrograma superior con mapa de calor `RdBu_r` centrado en $Z = 0$.

---

## 3. Detalle de las características y funcionalidades

### Tabla de funcionalidades y parámetros configurables

| Funcionalidad | Función / Sección UI | Parámetros configurables y valores por defecto | Comportamiento y restricciones |
| :--- | :--- | :--- | :--- |
| **Tabla maestra multivista y linaje** | `records_to_dataframe()` / `render_m1_master_table_and_lineage()` | Vistas predefinidas: `"Resumen Biofísico"` (defecto), `"Hélice y Carga"`, `"Desarrollabilidad"`, `"Completa (49 cols)"` | Permite selección múltiple de filas sincronizada en toda la app; el desplegable de linaje calcula $\Delta\text{Carga}(7.4)$, $\Delta\mu_H$ y $\Delta\text{HC}_{50}$ frente al padre. |
| **Rueda helicoidal y bloqueos manuales** | `plot_helical_wheel()` / `render_m1_helical_wheels_and_locks()` | `angle_step_deg=100.0`; `window_size=11`; `compare_mode=True`; `polar_arc_half_width_deg=70` (slider `45°–90°`, paso `5°`); `locked_positions=[]` (vacío por defecto) | Cero bloqueos automáticos; al modificar bloqueos actualiza `primary_rec.locked_positions`, re-enriquece el registro e invalida cachés derivados conservando modelos 3D. |
| **Espacio químico 2D** | `plot_chemical_space_2d()` / `render_m1_chemical_space_2d()` | Defectos UI: `x="aliphatic_index"`, `y="boman_index"`, `z/color="hc50_um"`, `size="mu_h"` (API: `hydrophobic_ratio`, `net_charge_ph7_4`, `hc50_um`, `mu_h`); catálogo completo de 71 variables (`PLOTTABLE_DESCRIPTOR_LABELS`) | La selección mediante clic, caja o lazo resalta candidatos (`⭐`) en todas las vistas. |
| **Panel de 4 superficies 3D** | `plot_response_surface_3d()` / `render_m1_3d_surfaces_fragment()` | `chk_render_m1_3d=False` (desactivado por defecto para latencia cero); `grid_res=45`; 4 presets (`HC50`, `ACP`, `AMP`, `Desarrollabilidad`) | Si hay $< 6$ péptidos en el pool visible, muestra advertencia de tendencia exploratoria por dominio de los 36 puntos IDW de borde. |
| **Clustering jerárquico + Heatmap** | `plot_hierarchical_clustering()` / `render_m1_clustering_fragment()` | `default_clust_cols`: 13 variables biofísicas y funcionales (`_M1_DEFAULT_CLUST_COLS`); `method="ward"` (`ward`, `complete`, `average`, `single`); `metric="euclidean"` | Requiere $\ge 2$ péptidos y $\ge 2$ descriptores seleccionados; muestra valor real sobre cada celda del mapa de calor Z-score. |

### Contratos de integración DBTL

1. **Punto único de enriquecimiento:** `enrich_peptide_record()` orquesta secuencialmente `compute_descriptors()`, `compute_helical_vector()`, `compute_developability()` y `evaluate_peptide_functional()` (Módulo 2), asegurando coherencia entre cambios químicos/bloqueos del Panel 0/Módulo 1 y las predicciones funcionales posteriores.
2. **Provisión hacia Panel 4 y Módulo 3:** los desfases angulares individuales (`delta_phi_polar_deg`, `delta_phi_apolar_deg`) y bloqueos manuales (`is_locked`) almacenados en `helical.wheel_points` son consumidos directamente por el Mutador Anfipático y el optimizador `NSGA-II`/`SMS-EMOA` del Panel 4, mientras que `compute_descriptors()` y `compute_helical_vector()` precalculan por lotes las entradas de la bóveda `PeptideVaultDB` en el Módulo 3.

---

## 4. Fundamentos teóricos y científicos (con soportes)

### Justificación biofísica y algorítmica

1. **Anfipaticidad en hélice $\alpha$ y segregación de caras:** Las hélices $\alpha$ canónicas poseen $3.6$ residuos por vuelta ($\Delta\delta = 100^\circ/\text{residuo}$). El momento hidrofóbico vectorial de Eisenberg ($\mu_H$) cuantifica la asimetría entre una cara apolar que se inserta en el núcleo acílico de la bicapa y una cara polar catiónica que interactúa con las cabezas fosfolipídicas aniónicas [1, 2]. Reportar $\mu_H$ en ventana deslizante de $11$ residuos junto con $\mu_{H,\text{global}}$ evita subestimar dominios anfipáticos locales en secuencias con colas flexibles, mientras que $\phi_{\text{polar}}$ y $\Delta\phi_i$ permiten restringir sustituciones a la cara correcta sin colapsar la anfipaticidad.
2. **Termodinámica composicional, carga dependiente de pH y estabilidad:** La integración de hidropatía de Kyte–Doolittle [3], volumen alifático de Ikai [4], inestabilidad dipeptídica de Guruprasad [5], índice de interacción proteica de Boman [6, 7], flexibilidad de Vihinen [8], costo biosintético de Akashi [9] y aromaticidad de Lobry [10] cubre ortogonalmente inserción membranaria, agregación y estabilidad conformacional. A su vez, evaluar Henderson–Hasselbalch a $\text{pH}\;7.4$ y $6.4$ captura el efecto de protonación de Histidinas ($\text{p}K_a = 6.0$) en el microambiente tumoral ácido, explicando la ganancia de selectividad electrostática ($\Delta Z$) frente a células sanas.
3. **Desarrollabilidad preclínica determinista:** El fracaso traslacional de péptidos terapéuticos suele originarse en degradación proteolítica rápida, fibrilación amiloide o baja síntesis/solubilidad, no en falta de potencia inicial. Por ello se combinan la ecuación sérica de Cavaco et al. [11], la escala empírica `AGGRESCAN` para detección de núcleos agregantes [12], las reglas de especificidad proteolítica con protección explícita por D-enantiómeros/NNAAs, la estimación de helicidad mediante `pyagadir`/Chou–Fasman [13, 14] y la auditoría de motivos conflictivos en química `Fmoc-SPPS`.

### Soportes bibliográficos

1. Eisenberg, D., Weiss, R. M., & Terwilliger, T. C. (1982). The helical hydrophobic moment: a measure of the amphiphilicity of a helix. *Nature*, 299, 371–374.
2. Eisenberg, D., Schwarz, E., Komaromy, M., & Wall, R. (1984). Analysis of membrane and surface protein sequences with the hydrophobic moment plot. *Journal of Molecular Biology*, 179(1), 125–142.
3. Kyte, J., & Doolittle, R. F. (1982). A simple method for displaying the hydropathic character of a protein. *Journal of Molecular Biology*, 157(1), 105–132.
4. Ikai, A. (1980). Thermostability and aliphatic index of globular proteins. *The Journal of Biochemistry*, 88(6), 1895–1898.
5. Guruprasad, K., Reddy, B. V. B., & Pandit, M. W. (1990). Correlation between stability of a protein and its dipeptide composition: a novel approach for predicting in vivo stability of a protein from its primary sequence. *Protein Engineering*, 4(2), 155–161.
6. Boman, H. G. (2003). Antibacterial peptides: basic facts and emerging concepts. *Journal of Internal Medicine*, 254(3), 197–215.
7. Radzicka, A., & Wolfenden, R. (1988). Comparing the polarities of the amino acids: side-chain distribution coefficients between the vapor phase, cyclohexane, 1-octanol, and neutral aqueous solution. *Biochemistry*, 27(5), 1664–1670.
8. Vihinen, M., Torkkila, E., & Riikonen, P. (1994). Accuracy of protein flexibility predictions. *Proteins: Structure, Function, and Bioinformatics*, 19(2), 141–149.
9. Akashi, H., & Gojobori, T. (2002). Metabolic efficiency and amino acid composition in the proteomes of *Escherichia coli* and *Bacillus subtilis*. *Proceedings of the National Academy of Sciences*, 99(6), 3695–3700.
10. Lobry, J. R., & Gautier, C. (1994). Hydrophobicity, expressivity and aromaticity are the major trends of amino-acid usage in 999 *Escherichia coli* chromosome-encoded genes. *Nucleic Acids Research*, 22(15), 3174–3180.
11. Cavaco, M., Valle, J., Flores, I., Andreu, D., & Castanho, M. A. R. B. (2021). Estimating Peptide Half-Life in Serum from Tunable, Sequence-Related Physicochemical Properties. *ChemMedChem*, 16(18), 2825–2832. DOI: `10.1002/cmdc.202100237`.
12. Conchillo-Solé, O., de Groot, N. S., Avilés, F. X., Vendrell, J., Daura, X., & Ventura, S. (2007). AGGRESCAN: a server for the prediction and evaluation of "hot spots" of aggregation in polypeptides. *BMC Bioinformatics*, 8, 65. DOI: `10.1186/1471-2105-8-65`.
13. Chou, P. Y., & Fasman, G. D. (1974). Conformational parameters for amino acids in helical, $\beta$-sheet, and random coil regions calculated from proteins. *Biochemistry*, 13(2), 211–222.
14. Muñoz, V., & Serrano, L. (1994). Elucidating the folding problem of helical peptides using empirical parameters. *Nature Structural Biology*, 1(6), 399–409.
15. Cock, P. J. A., Antao, T., Chang, J. T., Chapman, B. A., Cox, C. J., Dalke, A., Friedberg, I., Hamelryck, T., Kauff, F., Wilczynski, B., & de Hoon, M. J. L. (2009). Biopython: freely available Python tools for computational molecular biology and bioinformatics. *Bioinformatics*, 25(11), 1422–1423.

---

## 5. Qué elementos se asumen como verdades

El Módulo 1 y el submódulo de desarrollabilidad preclínica (`src/developability.py`) operan bajo los siguientes supuestos biofísicos y computacionales explícitos:

| Supuesto | Categoría | Impacto si se incumple | Mitigación o señal en el software |
| :--- | :--- | :--- | :--- |
| El péptido adopta una conformación monomérica en hélice $\alpha$ ideal rígida con paso angular constante de $100^\circ/\text{residuo}$ ($3.6\text{ residuos/vuelta}$). | Geometría helicoidal | Prolinas internas, bisagras `GG`, mezclas L/D o secuencias $< 10\;\text{aa}$ introducen codos, desdoblamientos o hélices $3_{10}$/$\pi$ donde la rueda 2D pierde precisión espacial. | `detect_conformational_warnings()` emite alertas explícitas en UI sobre Prolina interna (`3 <= pos <= n-2`), `GG`/Gly $\ge 22\%$, diastereómeros L/D y longitud $< 10$ o $> 27\;\text{aa}$; el Panel 5 valida en 3D con `3D-HM`. |
| Los valores $\text{p}K_a$ de `PKA_LEHNINGER` y `PKA_EMBOSS` permanecen constantes y sin perturbación por entorno hidrofóbico o proximidad electrostática. | Electrostática | En la interfase apolar de la membrana o en aglomerados catiónicos densos, los $\text{p}K_a$ reales pueden desplazarse varias décimas de unidad de pH respecto al valor en solución acuosa diluida. | El uso uniforme de escalas estándar garantiza comparabilidad relativa entre análogos y reproducibilidad frente a `ExPASy`/`Biopython`, complementándose con la validación experimental en Panel 5. |
| Las escalas 1D de Boman, Ikai, Vihinen, Akashi, Guruprasad y Kyte–Doolittle operan sobre el esqueleto canónico equivalente cuando hay modificaciones no naturales. | Mapeo de NNAAs | Residuos sintéticos con propiedades muy divergentes de `canonical_aa` pueden subestimar o sobreestimar el índice de Boman, inestabilidad `DIWV` o hidrofobicidad `GRAVY`. | La carga neta, $\text{pI}$, masa molecular y vector de Eisenberg ($\mu_H$) sí incorporan directamente `pka_sidechain`, `delta_mw_vs_canonical` y `eisenberg_hydrophobicity` de `custom_monomers.json` (más `_NNAA_KD_DEFAULTS` en `GRAVY`). |
| Las heurísticas de `src/developability.py` (proteólisis, `AGGRESCAN`, solubilidad y `Fmoc-SPPS`) reflejan tendencias promedio sin considerar formulación ni cinética enzimática real. | Desarrollabilidad | La presencia de cosolventes, sales, tampón, encapsulación o protección supramolecular puede alterar drásticamente agregación, solubilidad y vida media *in vivo*. | Se reporta como evaluación determinista temprana (`developability_score` y `developability_pass`) para priorizar síntesis, no como sustituto de ensayos de RP-HPLC, DLS o suero *wet-lab*. |
| En una secuencia todo-D (`len(d_positions) == n`), la anfipaticidad radial proyectada sobre la rueda de $100^\circ$ se conserva especularmente respecto al enantiómero L. | Estereoquímica | Aunque la hélice levógira especular mantiene $\mu_H$ y resistencia a proteasas, su interacción con dianas quirales (receptores proteicos) difiere de la forma L. | `detect_conformational_warnings()` distingue explícitamente entre péptido todo-D (hélice levógira especular), diastereómero parcial ($\le \max(3, n//3)$) y mezcla heterogénea L/D. |
| La interpolación topográfica 3D (`griddata`) sobre el pool activo requiere suficiente densidad de candidatos reales para representar tendencias continuas. | Análisis espacial | Con pocos péptidos ($< 6$), la superficie 3D está dominada por los 36 puntos sintéticos de soporte IDW en bordes y no debe interpretarse como paisaje empírico real. | `render_m1_3d_surfaces_fragment()` muestra una advertencia explícita cuando `len(filtered_pool) < 6`. |

---

## 6. Fronteras de uso

La siguiente matriz establece las fronteras reales implementadas en [`src/descriptors/physics.py`](../src/descriptors/physics.py), [`src/descriptors/plots.py`](../src/descriptors/plots.py), [`src/developability.py`](../src/developability.py) y [`ui/sections/m1_sections.py`](../ui/sections/m1_sections.py):

| Escenario o entrada | Estado | Límite técnico real en código | Comportamiento esperado o advertencia |
| :--- | :--- | :--- | :--- |
| Péptidos lineales de $10\text{–}27\;\text{aa}$ con estructura helicoidal $\alpha$ anfipática (canónicos o con `Ac`/`NH2` y NNAAs catalogados). | **Dentro de frontera** | Rango óptimo de hélice monomérica en `compute_helical_vector()`, ventana local `window_size=11` cuando $L \ge 11$, y desarrollabilidad completa. | Cálculos exactos de los 48+ descriptores, $\mu_H$ local/global, carga a $\text{pH}\;7.4/7.0/6.4$, rueda helicoidal y semáforo `developability_pass`. |
| Cálculo de carga, $\text{pI}$, masa y propiedades globales en secuencias cortas ($2 \le L < 10\;\text{aa}$) o largas ($L > 27\;\text{aa}$). | **Uso con cautela** | `mu_h` iguala a `mu_h_global` cuando $L < 11$ (`eff_window = 0`); `analyze_spps_difficulty()` penaliza $L > 30\;\text{aa}$; `detect_conformational_warnings()` advierte en $L < 10$ y $L > 27$. | Los descriptores escalares son matemáticamente válidos, pero la hipótesis de hélice $\alpha$ estable o inserción transmembrana sin agregación pierde sustento biofísico. |
| Péptidos con Prolina interna (`3 <= pos <= n-2`), doble Glicina (`GG`), alta proporción de `G` ($\ge 22\%$) o diastereómeros L/D. | **Uso con cautela** | `estimate_helix_propensity()` aplica penalizaciones (`-9.5` por `P` interna y hasta `-35.0` por D-aa) y desactiva `pyagadir` si hay `non_natural_positions`. | Se calculan todas las métricas asumiendo rueda de $100^\circ$, pero se añaden `conformational_warnings` visibles bajo las métricas de la rueda helicoidal. |
| Superficie topográfica 3D (`plot_response_surface_3d`) con $1 \le N < 6$ péptidos en `filtered_pool`. | **Uso con cautela** | `plot_response_surface_3d()` inyecta $6 \times 6 = 36$ puntos sintéticos IDW alrededor de los datos antes de `griddata` (`cubic`/`linear`/`nearest`). | Renderiza una malla suave sin errores numéricos, pero la UI despliega alerta indicando que la superficie refleja interpolación IDW exploratoria y no cobertura real. |
| Clustering jerárquico (`plot_hierarchical_clustering`) con parámetros límite. | **Dentro de frontera / Límite** | Requiere `len(filtered_pool) >= 2` y `len(feature_cols) >= 2`; si `method == "ward"` y `metric != "euclidean"`, conmuta automáticamente a `"average"`. | Si hay $< 2$ péptidos o $< 2$ descriptores, no calcula dendrograma y muestra mensaje informativo en UI o título vacío en figura. |
| Entradas solo-`SMILES` sin esqueleto peptídico mapeable (`canonical_sequence == ""`). | **Fuera de frontera** | `compute_descriptors()` retorna `PhysicochemicalDescriptors()` en ceros; `compute_helical_vector()` retorna vector vacío; `compute_developability()` retorna `developability_score = 0.0` y `developability_pass = False`. | Solo permanecen válidos los descriptores atómicos `RDKit` (`exact_mw_atomic`, `crippen_logp`, `crippen_mr`, `tpsa`, `fraction_csp3`) calculados en el Panel 0. |
| Péptidos cíclicos, con puentes disulfuro reales o estructura terciaria globular multidominio. | **Fuera de frontera** | La rueda helicoidal de $100^\circ$, la ventana lineal `AGGRESCAN` y el conteo proteolítico no modelan topología de enlaces cruzados ni plegamiento terciario de largo alcance. | Los resultados reflejan únicamente propiedades locales de secuencia lineal; se requiere validación 3D externa o en el Panel 5 (`ESMFold`/`PDB`). |

---

## 7. Manual de usuario (lógica de negocio)

### Prerrequisitos

1. Disponer de al menos un `PeptideRecord` activo en `st.session_state["peptide_pool"]` (ingresado desde el Panel 0 o mediante los controles de calibración inicializados en barra lateral). Si el pool filtrado está vacío, `m1_descriptors.py` detiene el renderizado con el aviso `"El Peptide Pool activo está vacío. Carga secuencias en el Panel 0 o restaura los controles."`.
2. Verificar en la barra lateral qué generaciones (`toggle_pool_Gen_#`) están encendidas, ya que todas las tablas y gráficos del Módulo 1 operan sobre `ctx.filtered_pool`.

### Flujo operativo paso a paso (`ui/sections/m1_sections.py`)

1. **Inspección de Tabla Maestra y Linaje (`render_m1_master_table_and_lineage`):**
   - Alternar entre las cuatro vistas de tabla mediante el selector **`Vista de tabla:`**: `"Resumen Biofísico"` (predeterminada), `"Hélice y Carga"`, `"Desarrollabilidad"` o `"Completa (49 cols)"`.
   - Seleccionar una o más filas en la tabla `tbl_m1_master`: la selección se sincroniza globalmente en todos los gráficos de la aplicación (`selected_peptide_ids`).
   - Abrir **`🧬 Linaje de Generaciones (Padre → Hijo)`** para auditar la evolución incremental ($\Delta\text{Carga (7.4)}$, $\Delta\mu_H$, $\Delta\text{HC}_{50}$) de cada derivado respecto a su secuencia parental.
2. **Análisis de Rueda Helicoidal y Bloqueo Manual de Posiciones (`render_m1_helical_wheels_and_locks`):**
   - Seleccionar **`Péptido principal:`** (`m1_primary_pep_sel`) y, opcionalmente, mantener activo **`Comparar lado a lado con un segundo péptido`** (`m1_secondary_pep_sel`) para contrastar padre frente a hijo o dos generaciones.
   - Ajustar **`Semi-apertura del hemisferio polar (Δφ máx. en grados):`** (`45°–90°`, defecto `70°`) para visualizar los arcos polar (azul) y apolar (gris `#64748B`).
   - En **`Bloqueo Manual de Posiciones`**, elegir los residuos críticos a conservar (`lock_sel_{id}`, vacío por defecto): al cambiar la selección, el módulo re-enriquece el candidato (`enrich_peptide_record`), marca las posiciones con `🔒` en la rueda y sincroniza los bloqueos hacia el Panel 4.
   - Revisar los 5 indicadores superiores ($\mu_H$ ventana/global, Carga $7.4 / 6.4$, Desarrollabilidad `OK`/`Alerta`, Tripsina/SPPS y $\phi_{\text{polar}}$) y abrir **`📋 Ver Tabla Posicional de Fase Angular e Hidrofobicidad`** para verificar qué residuos caen dentro de la cara polar (`<= Δφ`).
3. **Exploración del Espacio Químico 2D (`render_m1_chemical_space_2d`):**
   - Consultar si se requiere el desplegable **`📖 Ver Catálogo Completo de Variables...`** (71 códigos en `PLOTTABLE_DESCRIPTOR_LABELS`).
   - Elegir variables para **Eje X**, **Eje Y**, **Eje Z (Color 2D)** y **Tamaño de Burbuja (2D)** (defectos: `aliphatic_index`, `boman_index`, `hc50_um`, `mu_h`). Usar clic, caja o lazo (`plt_m1_2d`) para seleccionar candidatos directamente sobre el gráfico.
4. **Superficies Topográficas 3D (`render_m1_3d_surfaces_fragment`):**
   - Activar la casilla **`Renderizar 4 Superficies Topográficas 3D interpoladas`** (`chk_render_m1_3d`, desactivada por defecto para mantener interacción instantánea) para visualizar simultáneamente los 4 paisajes preconfigurados (`HC50`, `ACP`, `AMP`, `Desarrollabilidad`) o reasignar sus ejes individualmente.
5. **Clustering Jerárquico y Heatmap Z-Score (`render_m1_clustering_fragment`):**
   - Ajustar **`Variables incluidas en la matriz de similitud jerárquica:`** (13 descriptores por defecto en `_M1_DEFAULT_CLUST_COLS`) y el **`Método de agrupamiento (Linkage):`** (`ward` por defecto, o `complete`, `average`, `single`) para identificar familias fisicoquímicas y redundancias entre generaciones.

### Criterios de interpretación, alertas y acciones correctivas

| Alerta / Indicador | Condición en código | Interpretación y acción recomendada |
| :--- | :--- | :--- |
| **`Desarrollabilidad: Alerta`** (`developability_pass = False`) | Falla al menos uno de: `max_aggregation_window <= 1.05`, `solubility_score >= 0.30`, `spps_difficulty_score < 60.0` o `trypsin_dens <= 6.0`. | Revisar `summary_flags` y la vista `"Desarrollabilidad"`: reemplazar residuos `K/R` vulnerables por `[Orn]`/`[dK]`/`[dR]`, sustituir `M` por `[Nle]`, o reducir tramos hidrofóbicos continuos $\ge 5\;\text{aa}$ en Panel 4. |
| **Índice de Inestabilidad $\ge 40$** | `instability_index >= 40.0` | Posible labilidad dipeptídica en solución; priorizar variantes con menor `instability_index` y mayor `half_life_min` de Cavaco. |
| **Advertencia de Prolina interna o `GG`** | `3 <= pos <= n-2` con `P`, `"GG" in seq`, o `G/n >= 0.22` | La hélice $\alpha$ puede presentar quiebres o flexibilidad excesiva; confirmar geometría real en el Panel 5 (`ESMFold`/`PDB`) antes de asumir la rueda de $100^\circ$. |
| **`⚠️ Pool pequeño (< 6 péptidos)` en 3D** | `len(filtered_pool) < 6` al activar `chk_render_m1_3d` | Generar biblioteca semilla (Panel 0) o mutantes (Panel 4) antes de extraer conclusiones topográficas sobre máximos/mínimos de la superficie 3D. |
| **Sin dendrograma en Clustering** | `< 2` péptidos activos o `< 2` descriptores elegidos | Activar más generaciones en la barra lateral o seleccionar al menos 2 variables en el multiselector de clustering. |

---

## 8. Interrelación con los demás módulos

| Dirección | Módulo enlazado | Contrato / artefacto exacto | Propósito en el ciclo DBTL |
| :--- | :--- | :--- | :--- |
| **Upstream (Síncrono)** | [Panel 0 — Ingesta, Química y Truncamiento](00_panel0_ingesta_quimica.md) | `enrich_peptide_record()`, `compute_descriptors()`, `compute_helical_vector()`, `ChemicalModInfo` | Recibe secuencias recién parseadas o truncadas (con `n_term_mod`, `c_term_mod`, `non_natural_positions` y `rdkit` atómico) para calcular sus descriptores M1 y desarrollabilidad. |
| **Downstream (Síncrono)** | [Módulo 2 — Predicción Funcional Calibrada](02_modulo2_prediccion_funcional_plm_conformal.md) | `evaluate_peptide_functional()`, `PROTEASE_BLOCKING_NNAAS`, `PhysicochemicalDescriptors`, `HelicalVectorResult`, `DevelopabilityReport` | `enrich_peptide_record()` transfiere el perfil M1 y de desarrollabilidad hacia M2; `src/ml_predictors_mod2.py` extrae descriptores M1 normalizados y `src/functional/connectors.py` usa `PROTEASE_BLOCKING_NNAAS` para ajustar `t_half_modified_min`. |
| **Downstream** | [Módulo 3 — Bóveda, Topología y MSA](03_modulo3_boveda_topologia_msa.md) | `compute_descriptors()`, `compute_helical_vector()`, `PLOTTABLE_DESCRIPTOR_LABELS`, `PeptideVaultDB` | `src/vault/store_duckdb.py` precalcula por lotes los descriptores M1 de todas las secuencias almacenadas en `data/peptide_vault.duckdb` para búsquedas `k-NN` y mapas `UMAP`/`KDE`/`SOM`. |
| **Bidireccional (Ciclo DBTL)** | [Panel 4 — Mutagénesis y Vanguard MOEA](04_panel4_mutagenesis_vanguard_moea.md) | `wheel_points` (`delta_phi_polar_deg`, `delta_phi_apolar_deg`), `locked_positions`, `EISENBERG_SCALE`, `enrich_peptide_record()` | El Panel 4 lee los bloqueos manuales fijados en M1 (`_pending_lock_sync_ids`) y los desfases angulares de la rueda helicoidal para dirigir mutaciones sobre caras específicas, reinyectando `Gen_N+1` de vuelta a M1. |
| **Downstream / Validación** | [Panel 5 — Validación 3D y Active Learning](05_panel5_validacion_3d_active_learning.md) | `EISENBERG_SCALE`, `compute_descriptors()`, `HelicalVectorResult` (`hydrophobic_moment_3d`, `helix_content_3d_pct`, `mean_plddt_3d`) | `src/structure/geometry.py` reutiliza `EISENBERG_SCALE` para calcular `3D-HM` sobre coordenadas PDB y escribe las métricas 3D de vuelta en `HelicalVectorResult`; `src/al/csv_ingest.py` usa `mw` de M1 para convertir $\mu\text{g/mL} \rightarrow \mu\text{M}$. |
| **Orquestación** | [Panel 6 — Autopilot DBTL y Calibración](06_panel6_autopilot_dbtl_calibracion.md) | `enrich_peptide_record()`, `DevelopabilityReport` | Las campañas autónomas (`src/autopilot/`) evalúan cada generación intermedia mediante `enrich_peptide_record()` y diagnostican cuellos de botella de desarrollabilidad y carga. |
| **Transversal** | [Infraestructura, Sesiones, Reportes y UI](07_infraestructura_sesiones_reportes_storage.md) | `records_to_dataframe()`, `compute_helical_vector()`, `compute_developability()`, `AppSessionState` | `src/session_manager.py` reconstruye vectores helicoidales y desarrollabilidad al restaurar sesiones; `src/reporting/` exporta tablas M1, ruedas helicoidales, espacio 2D y clustering a `PDF`, `HTML` offline y `ZIP`. |

### Efecto en cascada al modificar parámetros en el Módulo 1

En el Módulo 1, la modificación interactiva de **`locked_positions`** sobre un candidato (`lock_sel_{id}`) ejecuta cuatro actualizaciones en cascada: (1) actualiza `primary_rec.locked_positions` ordenadamente, (2) re-ejecuta `enrich_peptide_record()` recalculando `wheel_points` (`is_locked`), desarrollabilidad y predicción M2, (3) registra la clave en `_pending_lock_sync_ids` para purgar el widget homólogo del Panel 4 (`p4_lock_multiselect_{id}`) evitando conflictos de estado, y (4) invoca `invalidate_derived_caches(keep_3d_ids=...)`, forzando la regeneración limpia de análisis posteriores (`k-NN`, `Motor A/B`, `Active Learning` y exportadores) sin destruir las estructuras 3D ya calculadas. Asimismo, cualquier cambio en las generaciones activas o en el **Plan de Direccionamiento** desde la barra lateral filtra y recalcula inmediatamente las tablas, gráficos 2D/3D y dendrogramas del Módulo 1.

---
[← Anterior: Panel 0](00_panel0_ingesta_quimica.md) | [Índice de Referencia](README.md) | [Siguiente: Módulo 2 →](02_modulo2_prediccion_funcional_plm_conformal.md)
