# Informe de Referencia Técnica — Panel 4: Mutagénesis Dirigida, Vanguard MOEA y Reinyección Cíclica

El Panel 4 constituye el núcleo generativo de optimización racional del ciclo *Design–Build–Test–Learn* (DBTL) en **CAD-Peptides** [1]. Resuelve el problema de explorar variantes peptídicas cercanas a una secuencia semilla sin degradar la arquitectura anfipática de la hélice $\alpha$ ni perder la pertenencia a la familia estructural, combinando restricciones obligatorias de edición ($\le 5$ mutaciones simultáneas por ronda y cero bloqueos automáticos por defecto) con dos motores complementarios: un mutador determinista guiado por intencionalidad biofísica y fase angular (**Motor A**) y un optimizador evolutivo multiobjetivo discreto vectorizado por lotes (**Motor B v2**, basado en `pymoo` con `SMS-EMOA`, `NSGA-II` y `NSGA-III`, guía `ESM-2` *zero-shot* LLR, cruce epistático por caras helicoidales, archivo de calidad-diversidad `MAP-Elites` y evaluación conformal `AD-Guarded`). Como salida principal produce candidatos `MutantCandidate` completamente caracterizados con los Módulos 1 y 2, frentes de Pareto con detección automática de *Knee Points* y la reinyección trazable de la nueva generación (`Gen_N+1`) en `st.session_state["peptide_pool"]`.

| Campo | Detalle |
| :--- | :--- |
| **Módulos / archivos fuente** | [`src/mutator_panel4.py`](../src/mutator_panel4.py) (fachada pública), [`src/mutator/alphabet.py`](../src/mutator/alphabet.py), [`src/mutator/intention_engine.py`](../src/mutator/intention_engine.py), [`src/mutator/infill_context.py`](../src/mutator/infill_context.py), [`src/mutator/infill_nsga.py`](../src/mutator/infill_nsga.py), [`src/mutator/plots.py`](../src/mutator/plots.py) |
| **Interfaz UI / CLI** | [`ui/pages/p4_mutator.py`](../ui/pages/p4_mutator.py), [`ui/sections/p4_cross_and_motor_a.py`](../ui/sections/p4_cross_and_motor_a.py), [`ui/sections/p4_motor_b.py`](../ui/sections/p4_motor_b.py) |
| **Entradas principales** | Secuencia semilla `PeptideRecord` desde `peptide_pool`, `locked_positions` manuales (vacío por defecto), `FilterConfig`, `PLMEmbeddingEngine`, `ConformalPLMSuite` opcional y diana `(target_x, target_y)` importada desde Módulo 3 o Panel 5 (`infill_target_point`) |
| **Salidas principales** | Listas ordenadas de `MutantCandidate`, DataFrame de cruce M1+M2+M3, tabla guía posicional, diccionarios de resultados Pareto (`pareto_candidates`, `all_candidates`, `knee_candidates`, `map_elites`, `convergence_history`), gráficos Plotly y reinyección `Gen_N+1` |
| **Dependencias opcionales y fallback** | `pymoo` (`SMS-EMOA`, `NSGA-II`, `NSGA-III`, `HV`): si no está instalado o falla, degrada a `_run_native_discrete_nsga` (NSGA-II discreto nativo vectorizado por lotes) y cálculo Monte Carlo ($4096$ muestras) de hipervolumen; `ESM-2` (`torch`/`transformers`): si no está disponible, degrada a matriz LLR neutra y guía biofísica local (`Biophysical_Only`) |

---

## 1. Definiciones básicas

| Término / Símbolo | Definición técnica en el contexto del Panel 4 | Unidad / Rango |
| :--- | :--- | :--- |
| **Distancia de Hamming ($d_H$)** | Número de posiciones discretas en las que difieren la secuencia mutante y la secuencia semilla (incluyendo cambios de residuo canónico o de estado D-aa/NNAA). Acotada obligatoriamente por ronda. | Entero, $1 \le d_H \le \text{max\_mut} \le 5$ |
| **Bloqueo posicional manual (`locked_positions`)** | Lista de índices 1-based elegidos explícitamente por el usuario para permanecer invariantes durante la mutagénesis. Por regla obligatoria inicia vacía (`[]`). | Lista de enteros $\subseteq \{1, \dots, L\}$ |
| **Desfase angular polar ($\Delta\phi_{\text{polar}, i}$)** | Distancia angular mínima en la rueda helicoidal ($100^\circ/\text{residuo}$) entre el residuo $i$ y el centro de la cara polar $\phi_{\text{polar}}$. Define el hemisferio polar cuando $\Delta\phi_{\text{polar}, i} \le \theta_{\text{polar}}$. | Grados $[0^\circ, 180^\circ]$ (defecto $\theta_{\text{polar}} = 70^\circ$) |
| **Momento hidrofóbico ($\mu_H$)** | Magnitud del vector hidrofóbico de Eisenberg en hélice $\alpha$ ideal; mide la segregación anfipática entre caras polar y apolar [2]. | Adimensional ($\approx 0.0\text{–}1.2$) |
| **Log-Likelihood Ratio (`ESM-2 LLR`)** | Diferencia de log-probabilidad predicha por el modelo de lenguaje proteico enmascarado `ESM-2` entre el aminoácido mutante y el residuo silvestre: $\text{LLR}_{i,a} = \log P(a \mid s_{\setminus i}) - \log P(s_i \mid s_{\setminus i})$ [3]. | Adimensional (nats) |
| **Alfabeto químico discreto ($\mathcal{A}$)** | Conjunto de tokens genéticos $(aa, \text{mod\_code})$ codificados como enteros en Motor B: `canonical` ($20$ L-aa), `d_aa` ($26$ tokens con `dK, dR, dL, dF, dV, dA`) y `d_aa_and_nnaa` ($30$ tokens añadiendo `Orn, Dab, Aib, Nle`). | Cardinalidad $|\mathcal{A}| \in \{20, 26, 30\}$ |
| **Dominancia restringida de Deb** | Criterio de ordenamiento no dominado donde toda solución factible ($CV \le 0$) domina a cualquier infactible ($CV > 0$), las infactibles se ordenan por menor violación acumulada $CV$ y las factibles por dominancia de Pareto estándar [4]. | Rangos $1, 2, \dots$ |
| **Hipervolumen normalizado ($HV_t$)** | Volumen del espacio objetivo dominado por las soluciones factibles de la generación $t$ acotado por un punto de referencia $r_{\text{ref}}$, normalizado por $\prod_m r_{\text{ref}, m}$. | $[0, 1]$ |
| ***Pareto Knee Point*** | Solución no dominada de `Rank 1` que minimiza la función de escalarización aumentada de Chebyshev (ASF) respecto al punto utópico normalizado, representando el compromiso más equilibrado del frente. | Booleano (`is_knee_point`) |
| **Archivo `MAP-Elites` (MOQD)** | Grilla de Calidad-Diversidad ($5 \times 5$) sobre dos descriptores conductuales que retiene el mejor representante único por nicho para prevenir el colapso poblacional a clones. | Cobertura $[0, 100]\%$, `qd_score` |

### Entidades de datos y contratos clave

- **`PeptideRecord`** ([`src/models.py`](../src/models.py#L349-L511)): registro central del pool que transporta secuencia canónica y modificada (`chem_info`), `locked_positions`, linaje (`id`, `parent_id`, `generation`, `origin_module`), descriptores M1 (`descriptors`, `helical`, `developability`) y predicciones M2 (`functional`).
- **`MutantCandidate`** ([`src/models.py`](../src/models.py#L315-L346)): encapsula el `PeptideRecord` mutante ya evaluado junto con trazabilidad del padre (`parent_id`, `parent_name`, `parent_sequence`), lista de mutaciones (`['A5K', ...]`), `mutated_positions`, `hamming_distance`, `engine_type`, diferenciales respecto a la semilla (`delta_charge`, `delta_mu_h`, `delta_hydrophobic_ratio`, `delta_acp_score`, `delta_hc50_um`, `delta_half_life_min`), métricas de Pareto (`target_distance_xy`, `within_target_tolerance`, `pareto_rank`, `crowding_distance`, `is_knee_point`), puntuaciones desacopladas (`potency_score`, `safety_score`) y `esm2_llr_delta`.
- **`_InfillSearchContext`** ([`src/mutator/infill_context.py`](../src/mutator/infill_context.py#L62-L436)): estructura de estado cohesiva para Motor B que mantiene las posiciones editables `editable_0based`, alfabeto discreto, matrices `llr_full`, `bio_mat`, `combined_score_mat`, `proposal_probs`, pesos posicionales por entropía `edit_pos_weights`, máscara hemisférica `polar_var_mask`, caché de evaluaciones por clave química `eval_cache` e historial generacional `convergence_history`.

---

## 2. Detalle metodológico

### 2.1 Flujo operativo integral del Panel 4

```mermaid
flowchart TD
    POOL["Pool Activo (PeptideRecord)"] --> CROSS["Tabla de Cruce M1 + M2 + M3 (build_cross_module_summary_df)"]
    CROSS --> SEED["Seleccion de Semilla + Decision Advisor"]
    SEED --> LOCKS["Bloqueos Manuales (vacio por defecto) + Max Mutaciones (<= 5)"]
    LOCKS --> GUIDE["Guia Posicional No Bloqueante (delta_phi, MERCI, ESM-2 LLR)"]
    LOCKS --> MA["Motor A: Mutador por Intencionalidad (6 modos)"]
    LOCKS --> MB["Motor B v2: MOEA Discreto (SMS-EMOA / NSGA-II / NSGA-III)"]
    TARGET["Diana (X*, Y*) de Mod 3 / Optuna BO"] --> MB
    MA --> EVALA["Evaluacion M1 + Dev + M2 y Ranking por Intencion"]
    MB --> INIT["Warm-Start 35% + Aleatorio Valido"]
    INIT --> EVOL["Cruce Caras + Mutacion Softmax LLR + Reparacion <= 5"]
    EVOL --> BATCH["Evaluacion en Lote (M1 + Dev + M2 + Conformal AD-Guarded)"]
    BATCH --> CHECK{"Meseta HV o n_gen?"}
    CHECK -- "No" --> EVOL
    CHECK -- "Si" --> POST["Pareto Sort + Knee Points + MAP-Elites 5x5"]
    EVALA --> REINJ["Reinyeccion Ciclica Gen_N+1 (reinject_mutants_into_pool)"]
    POST --> REINJ
    REINJ --> POOL
```

### 2.2 Restricciones obligatorias y guía posicional no bloqueante

1. **Cota estricta de distancia de Hamming:** tanto `run_physicochemical_intention_mutator` como `_prepare_infill_search_space` acotan el parámetro de entrada mediante $\text{max\_mut} = \max(1, \min(5, \text{int}(\text{max\_mutations})))$. Ninguna variante generada puede superar $5$ ediciones simultáneas ni permanecer idéntica a la semilla ($1 \le d_H \le \text{max\_mut}$).
2. **Cero bloqueos automáticos:** `locked_positions` inicia vacío en `PeptideRecord`. La función `compute_positional_conservation_guide` clasifica cada posición en `🔵 Cara Polar` ($\Delta\phi_{\text{polar}, i} \le \theta_{\text{polar}}$), `⬜ Cara Apolar (Gris)` ($\Delta\phi_{\text{apolar}, i} \le \theta_{\text{polar}}$) o `↔️ Interfaz Lateral`, y adjunta notas heurísticas no bloqueantes (ancla aromática N-terminal en posiciones $1\text{–}4$, bisagra `G/P` en $8 \le i \le L-4$, motivos `MERCI`) y, cuando `use_esm2=True`, métricas *zero-shot* reales calculadas por `PLMEmbeddingEngine.compute_zero_shot_conservation` (enmascarando cada posición $i=1\dots L$ en un lote MLM):

$$H_i = -\sum_{a=1}^{20} P(a \mid s_{\setminus i}) \log_2 P(a \mid s_{\setminus i}), \qquad C_i = \text{clip}\!\left(1 - \frac{H_i}{\log_2 20},\; 0,\; 1\right)$$

$$\text{LLR}_{i,a} = \log P(a \mid s_{\setminus i}) - \log P(s_i \mid s_{\setminus i})$$

### 2.3 Motor A — Mutador guiado por intencionalidad fisicoquímica

El Motor A opera en dos rutas dentro de [`src/mutator/intention_engine.py`](../src/mutator/intention_engine.py):

- **Ruta de sustituciones canónicas (modos 1–4 y 6):** `_collect_intention_substitutions` asigna sustituciones permitidas por posición no bloqueada con un puntaje de prioridad según el modo:
  1. `increase_cationicity_polar`: restringido exclusivamente a posiciones con $\Delta\phi_{\text{polar}, i} \le \theta_{\text{polar}}$ (defecto $70^\circ$). Prioriza reemplazar aniónicos `D/E` ($3.0$), polares neutros `N/Q/S/T/Y/G/H` ($2.4$) e hidrofóbicos ($1.9$) hacia `K`, `R` o `K/R`, añadiendo un bono angular $0.5 \cdot (\theta_{\text{polar}} - \Delta\phi_{\text{polar}, i}) / \theta_{\text{polar}}$. Descarta variantes cuyo momento hidrofóbico caiga por debajo de $\mu_{H,\text{base}} - 0.04$ (cuando hay más de $5$ secuencias candidatas).
  2. `maximize_amphipathicity_muh`: reemplaza no básicos en cara polar por `K/R` ($2.5$) y residuos polares/cargados atrapados en cara apolar ($\Delta\phi_{\text{apolar}, i} \le \theta_{\text{polar}}$) por `L, I, A, F` ($2.6\text{–}2.1$). Aplica el mismo resguardo $\mu_H \ge \mu_{H,\text{base}} - 0.04$.
  3. `modulate_apolar_hydrophobicity`: suaviza residuos aromáticos o muy hidrofóbicos (`W, F, L, M, Y`) en cara apolar hacia alifáticos moderados (`A, V, I`) para incrementar la `HC50` por encima de $120\;\mu\text{M}$, y opcionalmente refuerza la cara polar.
  4. `extend_half_life_cavaco`: sustituye triptófanos lábiles (`W`, que activan $W_{\text{flag}}=1$ en la ecuación de Cavaco [5]) por `F/L/Y` e introduce `Y` para activar el término estabilizante $Y_{\text{flag}}=1$ ($N(Y) \ge 2$).
  5. `esm2_evolutionary_guided`: toma las mejores sustituciones con $\text{LLR}_{i,a}$ favorable de `ESM-2` (`top_k_suggestions=3`, máximo $2$ por posición) sobre posiciones libres, con respaldo a mutaciones catiónicas en cara polar si el modelo PLM no está disponible.

  A continuación, `_sample_stratified_sequences` ordena las mejores $10$ posiciones y realiza muestreo estratificado determinista (`random.Random(42)`) para cada nivel $k = 1 \dots \text{max\_mut}$, con presupuesto por estrato $\text{per\_k\_budget} = \max(14, \lfloor 120 / \max(k_{\max}, 1) \rfloor)$ y hasta $2$ opciones de aminoácido por posición.

- **Ruta diastereomérica (`diastereomeric_d_scan_apolar`, modo 5):** `_run_diastereomeric_d_scan` selecciona hasta $8$ posiciones libres más cercanas al centro apolar ($\Delta\phi_{\text{apolar}, i} \le \max(\theta_{\text{polar}}, 80^\circ)$, excluyendo `G` y D-aminoácidos previos) y genera combinaciones de $k_d = 1 \dots \min(3, \text{max\_mut})$ enantiómeros D (`dX`) manteniendo la secuencia canónica intacta en `non_natural_positions_override` (límite de $45$ variantes evaluadas), ordenando por viabilidad, desarrollabilidad, $\Delta \text{HC}_{50}$ y $\Delta t_{1/2}$.

### 2.4 Motor B v2 — Optimización evolutiva multiobjetivo discreta (`pymoo` y fallback nativo)

#### Codificación, alfabeto y kernel de mutación Softmax LLR + Biofísica
Cada individuo es un vector entero $v \in \{0, \dots, |\mathcal{A}| - 1\}^{n_{\text{edit}}}$ sobre las posiciones no bloqueadas `editable_0based`. La matriz de puntuación combinada por posición $p \in \{0, \dots, L-1\}$ y token $t \in \{0, \dots, |\mathcal{A}|-1\}$ integra el modelo evolutivo y el gradiente biofísico hacia $(X^*, Y^*)$:

$$M_{p,t} = w_{\text{LLR}} \cdot \text{LLR}_{p,t}^{\text{full}} + 0.90 \cdot B_{p,t}$$

donde $w_{\text{LLR}} = 0.85$ si la matriz LLR es activa ($0.0$ en caso contrario), $\text{LLR}_{p,t}^{\text{full}}$ penaliza en $-0.15$ los tokens no canónicos para evitar sobreedición sintética injustificada, y $B_{p,t}$ es la matriz de preferencia biofísica de `_compute_biophysical_preference_matrix` (sensible a cara polar/apolar, D-aa/NNAAs y signos de $\Delta X, \Delta Y$ en carga pH 7.4/6.4, hidrofobicidad, $\mu_H$, Boman, $t_{1/2}$, aromaticidad e inestabilidad).

La distribución de propuesta en cada posición aplica Softmax con temperatura $\tau = 0.95$ y mezcla uniforme $\epsilon = 0.10$:

$$P(t \mid p) = 0.90 \cdot \frac{\exp\!\left(\text{clip}\!\left(\frac{M_{p,t} - \max_{u} M_{p,u}}{0.95},\; -20,\; 20\right)\right)}{\sum_{u=1}^{|\mathcal{A}|} \exp(\dots)} + \frac{0.10}{|\mathcal{A}|}$$

La selección de la posición a mutar pondera las posiciones editables según su entropía normalizada de `ESM-2`:

$$\tilde{w}_{v} \propto 0.35 + 0.65 \cdot \text{clip}\!\left(\frac{H_{p(v)}}{\log_2 20},\; 0,\; 1\right)$$

#### Operadores evolutivos, *Warm-Start* y reparación guiada
- **Inicialización (*Warm-Start* 35%):** `_WarmStartDiscreteSampling` siembra $\max(1, \text{round}(0.35 \cdot N_{\text{pop}}))$ vectores informados combinando los mejores mutantes simples ($d_H=1$, máx. $2$ por posición) y pares ($d_H=2$) según $M_{p,t}$; el resto se genera con `random_valid_vec` evitando duplicados.
- **Cruce epistático por caras helicoidales:** con probabilidad $0.55$ (si `helical_crossover=True`), `_HelicalFaceDiscreteCrossover` intercambia íntegramente el bloque polar ($\Delta\phi_{\text{polar}, i} \le 90^\circ$, `polar_var_mask`) entre padres $p_1$ y $p_2$, preservando la coherencia local de cada cara de la hélice; en el resto de los cruces recombina solo las posiciones mutadas.
- **Mutación discreta PLM:** con probabilidad $0.78$, `_PLMGuidedDiscreteMutation` altera una posición muestreada según $\tilde{w}_v$: con probabilidad $0.25$ revierte una mutación al residuo semilla (*back-mutation* parsimoniosa) o muestrea un nuevo token según $P(t \mid p)$.
- **Reparación guiada por calidad (`repair_vec`):** si las ediciones no canónicas superan `max_nc`, revierte primero las de menor $M_{p,t}$ (con perturbación uniforme $\pm 0.20$); si $d_H > \text{max\_mut}$, revierte las mutaciones de menor $M_{p,t}$ ($\pm 0.25$) hasta cumplir $d_H \le \text{max\_mut}$; si $d_H = 0$, introduce una mutación válida garantizando $d_H \ge 1$.

#### Formulaciones multiobjetivo y restricciones duras ($g_1, g_2$)
Sea $d_{XY}(s)$ la distancia euclidiana normalizada hacia la diana $(X^*, Y^*)$:

$$d_{XY}(s) = \sqrt{\left(\frac{X(s) - X^*}{\sigma_X}\right)^2 + \left(\frac{Y(s) - Y^*}{\sigma_Y}\right)^2}$$

donde $\sigma_X = \max(|X^* - X_{\text{seed}}|,\; 0.15|X^*|,\; 0.25)$ (y análogo para $\sigma_Y$). Las puntuaciones ortogonales de potencia ($\text{Pot}$) y seguridad ($\text{Seg}$) en $[0, 1]$ (`_compute_potency_and_safety_scores`) normalizan $\text{ACP}_{\text{norm}} = \text{clip}((\text{acp} - 1.2)/1.8, 0, 1)$, $\text{AMP}_{\text{norm}} = \text{clip}((\text{amp} - 0.35)/0.65, 0, 1)$ (ponderadas $0.50/0.50$ en `MIXED_DUAL`, $0.85/0.15$ en `ACP_FOCUSED`, $0.15/0.85$ en `AMP_FOCUSED`) y:

$$\text{Seg}(s) = 0.40 \cdot \text{clip}\!\left(\frac{\text{HC}_{50} - 50}{250}, 0, 1\right) + 0.35 \cdot \text{clip}\!\left(1 - \frac{\text{tox\_hemo}}{1.4}, 0, 1\right) + 0.15 \cdot \text{clip}\!\left(\frac{\ln(1 + t_{1/2})}{\ln(61)}, 0, 1\right) + 0.10 \cdot \text{Dev}(s)$$

Cuando `ad_guarded=True` y `prediction_source == "PLM_Conformal_90%"`, se emplean las cotas inferiores conformales al $90\%$ (`acp_ci_low`, `amp_ci_low`, `hc50_ci_low`), la cota superior de toxicidad (`tox_ci_high + hemolysis_prob`) y la deseabilidad conservadora $D_{\text{cons}}$ (`conservative_desirability`) [6, 7]. Las tres formulaciones minimizan:

1. **`infill_3obj`:** $\mathbf{F}(s) = \big[d_{XY}(s),\; d_H(s),\; 1 - D_{\text{eff}}(s)\big]$ (punto de referencia HV: $[3.5,\; \text{max\_mut}+1,\; 1.15]$).
2. **`infill_4obj`:** $\mathbf{F}(s) = \big[d_{XY}(s),\; d_H(s),\; 1 - \text{Pot}(s),\; 1 - \text{Seg}(s)\big]$ (punto de referencia HV: $[3.5,\; \text{max\_mut}+1,\; 1.15,\; 1.15]$).
3. **`pareto_free_3obj`:** $\mathbf{F}(s) = \big[d_H(s),\; 1 - \text{Pot}(s),\; 1 - \text{Seg}(s)\big]$ (punto de referencia HV: $[\text{max\_mut}+1,\; 1.15,\; 1.15]$).

Las dos restricciones de desigualdad ($g_k(s) \le 0$ para factibilidad) penalizan:
- **$g_1(s)$ (viabilidad funcional M2):** incumplimiento de `passes_exclusion_filters` proporcional a los déficits respecto a `min_acp_score`, `min_amp_prob`, `max_tox_hemo_sum` y `min_hc50_um / 100.0` (mínimo $0.05$ si falla).
- **$g_2(s)$ (desarrollabilidad y Dominio de Aplicabilidad):** incumplimiento de `developability_pass` (agregación $> 1.05$, solubilidad $< 0.30$, dificultad SPPS $> 60.0$), más $0.50 + \text{ad\_distance}$ si `ad_guarded=True` y `ad_status == "Out-of-Domain"`.

#### Post-procesamiento: *Knee Points*, convergencia HV y `MAP-Elites`
- **Parada temprana por meseta de Hipervolumen:** `_HypervolumeCallback` registra el $HV_t$ en cada generación; si `early_stop_patience > 0`, existen al menos $\max(5, \text{patience}+1)$ generaciones, el porcentaje factible es $> 0$ y $HV_t - HV_{t-\text{patience}} < 10^{-4}$, detiene la optimización.
- **Detección de *Knee Points*:** `_identify_pareto_knee_points` normaliza los vectores objetivos de `Rank 1` al rango $[0, 1]^M$ y ordena por función ASF aumentada:
  $$\text{ASF}(z) = \max_m z_m + 0.15 \sum_m z_m + 0.25 \|z\|_2$$
  seleccionando hasta $3$ candidatos con distancia euclidiana mínima $\ge 0.08$ entre sí para evitar redundancia.
- **Archivo `MAP-Elites` ($5\times 5$):** `_build_map_elites_archive` discretiza el espacio $(x_{\text{col}}, y_{\text{col}})$ (o $(\text{Potencia}, \text{Seguridad})$ en modo libre) en $25$ nichos y conserva el élite por `(factibilidad, is_knee_point, D_eff, -d_H)`.
- **Fallback nativo (`_run_native_discrete_nsga`):** cuando `pymoo` no está disponible o falla, ejecuta NSGA-II discreto nativo con ordenamiento no dominado restringido de Deb (`_constrained_non_dominated_sort`) y *Crowding Distance* (`_compute_crowding_distance`), reutilizando exactamente el mismo `_InfillSearchContext` y evaluación por lotes.

---

## 3. Detalle de las características y funcionalidades

### 3.1 Inventario de capacidades y parámetros por defecto

| Submódulo / Función | Capacidad | Parámetros configurables y valores por defecto | Restricciones y salidas |
| :--- | :--- | :--- | :--- |
| **Cruce M1+M2+M3** (`build_cross_module_summary_df`) | Consolida 26 columnas con descriptores M1, predicciones M2 y vecino más cercano M3 (`k=1`) | `pool_records`, `db_df` | Tabla seleccionable cacheada por firma en `p4_cross_cache` |
| **Guía posicional y bloqueos** (`compute_positional_conservation_guide`) | Tabla posicional de hélice $\alpha$, `MERCI` y `ESM-2` *zero-shot* MLM | `polar_angle_limit_deg=70.0` (UI: `45–90`), `use_esm2=False`, `max_mutations=5` (UI: `1–5`), `locked_positions=[]` | Cero bloqueos automáticos por defecto; recálculo de `PeptideRecord` al editar bloqueos |
| **Motor A** (`run_physicochemical_intention_mutator`) | 6 modos de intencionalidad con muestreo estratificado o escaneo D-aa | `intention_mode="increase_cationicity_polar"`, `cationic_preference="KR"` (`KR/K/R`), `max_candidates=15` (UI: `5–25`, defecto `12`), `polar_angle_limit_deg=70.0` | Preserva modificaciones N/C y NNAAs no mutados; protege $\Delta\mu_H \ge -0.04$ en modos 1 y 2 |
| **Motor B v2** (`run_infill_mutator_nsga2`) | Optimización evolutiva discreta vectorizada (`SMS-EMOA`, `NSGA-II`, `NSGA-III`) | `algorithm="nsga2"` (UI defecto `sms_emoa`), `objective_mode="infill_3obj"`, `chemical_alphabet_mode="canonical"`, `max_non_canonical_edits=2`, `pop_size=36` (UI defecto `32`, rango `16–64`), `n_generations=12` (UI `4–25`), `random_seed=42`, `use_esm2_llr=True`, `helical_crossover=True`, `ad_guarded=False`, `early_stop_patience=0` (UI `4` si activo) | Tolerancias automáticas `0.35 * scale` si son `None`; evaluación por lote en GPU/DuckDB con deduplicación en `eval_cache` |
| **Visualizaciones** (`src/mutator/plots.py`) | Trayectoria hacia $(X^*, Y^*)$, frente Pareto, curva $HV_t$, grilla `MAP-Elites`, matriz de alineamiento y rueda helicoidal | `max_rows=12` (UI: `10`), `colorscale="Plasma"` / `"Viridis"` | Gráficos Plotly oscuros interactivos (`plotly_dark`) |
| **Reinyección cíclica** (`reinject_mutants_into_pool`) | Inserta mutantes elegidos en `peptide_pool` con `generation = parent.generation + 1` | `peptide_pool`, `selected_candidates` | Deduplicación estricta por `record_chemical_key` (`canonical_sequence + modification_signature`); activa `Gen_N+1` e invalida cachés derivadas |

### 3.2 Contrato de integración en el ciclo DBTL

- **Entrada desde Módulo 3 y Panel 5:** `st.session_state["infill_target_point"]` (gestionado con `set_infill_target_point`) inyecta coordenadas biofísicas procedentes de `UnexploredHotspot` (Módulo 3) o de `BayesianTargetSuggestion` (`Optuna` en Panel 5) directamente en los campos $(X^*, Y^*)$ del Motor B.
- **Salida hacia Módulo 1 y Panel 5:** cada candidato reinyectado conserva `parent_id`, `origin_module` (`Panel4_MotorA_Intention`, `Panel4_MotorA_Diastereomer` o `Panel4_MotorB_<ALGO>`) y `generation = parent.generation + 1`, cerrando el ciclo de diseño *in silico* y habilitando la evaluación 3D/Active Learning de la nueva generación.

---

## 4. Fundamentos teóricos y científicos (con soportes)

El Panel 4 parte de la evidencia biofísica de que la actividad antimicrobiana y anticancerígena selectiva de péptidos helicoidales depende de un equilibrio estrecho entre carga neta catiónica, segregación anfipática en la hélice $\alpha$ (paso angular de $100^\circ$, momento hidrofóbico $\mu_H$ de Eisenberg [2]) y una hidrofobicidad apolar controlada que evite la lisis inespecífica de eritrocitos (`HC50 > 120 µM`). Dado que desplazarse demasiado lejos de la secuencia parental destruye los motivos funcionales y saca al péptido del Dominio de Aplicabilidad de los predictores, la restricción dura de $\le 5$ mutaciones simultáneas garantiza un paso de optimización local interpretable y sintéticamente abordable, mientras que la ausencia de bloqueos por defecto preserva el criterio del especialista sobre qué residuos críticos conservar.

En el Motor A, la restricción geométrica al hemisferio polar ($\Delta\phi_{\text{polar}, i} \le 70^\circ$) implementa el principio clásico de ingeniería de péptidos helicoidales: aumentar la cationicidad en la cara hidrofílica mejora la atracción electrostática hacia bicapas aniónicas bacterianas y tumorales sin perturbar el núcleo apolar ni colapsar $\mu_H$ [2]. El escaneo diastereomérico apolar (1–3 D-enantiómeros) explota la disrupción controlada de la hélice en fase acuosa y la protección estérica frente a proteasas séricas sin alterar la carga neta, mientras que el modo de vida media traduce directamente los coeficientes empíricos de Cavaco et al. [5] (penalización por `W` y beneficio por `Y`).

En el Motor B, la búsqueda combinatoria discreta se formula mediante algoritmos evolutivos multiobjetivo de referencia en `pymoo` (`NSGA-II` [4, 8], `SMS-EMOA` basado en contribución al hipervolumen y `NSGA-III` con direcciones de referencia de Das-Dennis para 4 objetivos [8]). Reemplazar la mutación uniforme ciega por un muestreo Softmax informado por `ESM-2` LLR [3] y entropía posicional concentra el presupuesto de evaluaciones en sustituciones evolutivamente plausibles, mientras que el cruce por caras helicoidales preserva la epistasis de cada hemisferio de la hélice. Finalmente, la integración de predicción conformal al $90\%$ (`AD-Guarded`, optimizando cotas LCB/UCB y penalizando candidatos `Out-of-Domain` [6, 7]) junto con el archivo `MAP-Elites` evita el fenómeno de *reward hacking* sobre modelos QSAR y mantiene diversidad estructural en todo el frente de Pareto.

### Soportes bibliográficos

[1] Téllez Ramirez, G. A. (2026). *CAD-Peptides: Characterize, Analyze, Design & Predict Amphipathic Alpha-Helical Antimicrobial and Anticancer Peptides* (v1.0.0). Corporación Universitaria Empresarial Alexander Von Humboldt (Licencia Apache-2.0).

[2] Eisenberg, D., Weiss, R. M., & Terwilliger, T. C. (1982). The helical hydrophobic moment: a measure of the amphiphilicity of a helix. *Nature*, 299, 371–374; Eisenberg, D., Schwarz, E., Komaromy, M., & Wall, R. (1984). Analysis of membrane and surface protein sequences with the hydrophobic moment plot. *Journal of Molecular Biology*, 179(1), 125–142.

[3] Lin, Z., Akin, H., Rao, R., Hie, B., Zhu, Z., Lu, W., Smetanin, N., Verkuil, R., Kabeli, O., Shmueli, Y., dos Santos Costa, A., Fazel-Zarandi, M., Sercu, T., Candido, S., & Rives, A. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science*, 379(6637), 1123–1130. DOI: `10.1126/science.ade2574`.

[4] Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II. *IEEE Transactions on Evolutionary Computation*, 6(2), 182–197.

[5] Cavaco, M., Valle, J., Flores, I., Andreu, D., & Castanho, M. A. R. B. (2021). Estimating Peptide Half-Life in Serum from Tunable, Sequence-Related Physicochemical Properties. *ChemMedChem*, 16(18), 2825–2832. DOI: `10.1002/cmdc.202100237`.

[6] Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer; Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized Quantile Regression. *Advances in Neural Information Processing Systems (NeurIPS)*.

[7] Taquet, V., Blot, V., Morzadec, T., Lacombe, L., & Brunel, N. (2022). MAPIE: an open-source library for distribution-free uncertainty quantification. *arXiv:2207.12274*.

[8] Blank, J., & Deb, K. (2020). pymoo: Multi-Objective Optimization in Python. *IEEE Access*, 8, 89497–89509.

---

## 5. Qué elementos se asumen como verdades

El diseño algorítmico del Panel 4 descansa sobre un conjunto de supuestos estructurales, evolutivos y predictivos que acotan la validez de los mutantes generados:

| Supuesto | Categoría | Impacto si se incumple | Mitigación o señal en el software |
| :--- | :--- | :--- | :--- |
| **Paisaje de aptitud local acotado a $\le 5$ mutaciones** | Evolutivo / Dominio | Variantes con $>5$ sustituciones salen rápidamente del vecindario de la familia parental, invalidando la extrapolación local y elevando el riesgo `Out-of-Domain`. | Cota dura en código `max_mut = max(1, min(5, int(max_mutations)))` en Motor A y Motor B; reparación `repair_vec` revierte excesos de distancia de Hamming. |
| **Registro helicoidal ideal ($100^\circ/\text{residuo}$) preservado** | Biofísico / Geométrico | Si el péptido es desordenado, $\beta$-laminar o contiene quiebres por Prolina o D-aminoácidos, el hemisferio polar calculado por $\Delta\phi_{\text{polar}, i}$ deja de corresponder a la geometría real. | Motor A protege $\Delta\mu_H \ge -0.04$ en modos 1–2; el Panel 5 verifica el plegamiento real (`3D-HM` y `% Hélice 3D`) antes de síntesis. |
| **Cero bloqueos por defecto (`locked_positions = []`)** | Regla de diseño / Experto | Si el usuario olvida bloquear residuos catalíticos, puentes disulfuro o motivos funcionales críticos, ambos motores pueden mutarlos libremente. | La tabla guía posicional (`compute_positional_conservation_guide`) expone motivos `MERCI`, anclas N-terminales, bisagras `G/P` y entropía `ESM-2` como advertencia visual no bloqueante. |
| **Fidelidad de los modelos sustitutos M2 y `ESM-2` LLR** | Predictivo / ML | La optimización puede sobreexplotar artefactos de regresores QSAR (*reward hacking*) cuando se aleja de la distribución de entrenamiento o introduce química no natural no vista por `ESM-2`. | Activar modo `AD-Guarded` (cotas conformales LCB/UCB al $90\%$ + penalización `Out-of-Domain` en $g_2$); `ESM-2` LLR penaliza tokens no canónicos con $-0.15$ y recalibra tras ingesta *wet-lab*. |
| **Separabilidad epistática por hemisferios en hélice $\alpha$** | Genético / Operadores | El cruce por caras helicoidales asume que intercambiar la cara polar de un padre con la apolar de otro conserva motivos $(i, i+3)/(i, i+4)$ compatibles. | Se aplica con probabilidad $0.55$ (complementado con cruce uniforme en posiciones mutadas) y se filtra mediante `repair_vec` y restricciones $g_1, g_2$. |

En conjunto, el Panel 4 asume que toda optimización *in silico* es un **paso de refinamiento local** alrededor de una semilla validada y no una generación *de novo* sin restricciones; por ello subordina la búsqueda a la conservación manual explícita del investigador y a la incertidumbre calibrada del Módulo 2.

---

## 6. Fronteras de uso

La matriz siguiente delimita los regímenes operativos verificados en el código fuente del Panel 4 (`src/mutator/`):

| Escenario o entrada | Estado | Límite técnico real en código | Comportamiento esperado o advertencia |
| :--- | :--- | :--- | :--- |
| **Secuencia semilla $\ge 5$ aa con posiciones libres** | `Dentro de frontera` | `len(base_seq) >= 5`; $1 \le \text{max\_mutations} \le 5$; `editable_0based` no vacío. | Motor A y Motor B generan variantes trazables `Gen_N+1` respetando `locked_positions` y preservando modificaciones terminales y NNAAs no mutados. |
| **Ediciones peptidomiméticas SPPS (`d_aa`, `d_aa_and_nnaa`)** | `Uso con cautela` | `max_non_canonical_edits` acotado en UI a $\min(3, \text{max\_mutations})$ (defecto $2$); catálogo restringido a `dK, dR, dL, dF, dV, dA` y `Orn, Dab, Aib, Nle`. | `ESM-2` tokeniza únicamente la letra canónica subyacente (con penalización LLR $-0.15$); la sensibilidad química real recae en `ECFP6` quiral y desarrollabilidad M1. |
| **Optimización sin modo `AD-Guarded` o sin `pymoo`** | `Uso con cautela` | `ad_guarded=False` por defecto en UI; `HAS_PYMOO=False` activa `_run_native_discrete_nsga` (solo `NSGA-II`) y HV Monte Carlo ($4096$ muestras). | Mayor velocidad, pero optimiza valores puntuales susceptibles a incertidumbre alta; en fallback nativo no se ejecutan `SMS-EMOA` ni `NSGA-III`. |
| **Frente libre o diana $(X^*, Y^*)$ muy lejana en M3/BO** | `Uso con cautela` | `pop_size` en UI `16–64` (defecto `32`), `n_generations` `4–25` (defecto `12`), parada temprana si $\Delta HV < 10^{-4}$ por $4$ generaciones. | Si la diana requiere $>5$ cambios, el frente convergerá al límite $d_H = 5$ sin alcanzar `within_target_tolerance=True`, señalando necesidad de iterar a `Gen_N+2`. |
| **Secuencia $< 5$ aa o 100% bloqueada** | `Fuera de frontera` | `len(base_seq) < 5` retorna `[]` en Motor A; `not editable_0based` retorna `"Blocked (All positions locked)"` en Motor B. | La UI muestra advertencia explícita indicando que no es posible generar mutantes y sugiere liberar posiciones bloqueadas. |
| **Edición $> 5$ mutaciones simultáneas o bloqueo automático** | `Fuera de frontera` | Clamping duro $\min(5, \text{max\_mutations})$ y `locked_positions = []` por defecto. | Imposible por diseño sin editar la regla maestra; si se desean $>5$ cambios acumulados, deben encadenarse rondas cíclicas (`Gen_0 -> Gen_1 -> Gen_2`). |

---

## 7. Manual de usuario (lógica de negocio)

### 7.1 Prerrequisitos
1. Contar con al menos un `PeptideRecord` activo en `st.session_state["peptide_pool"]` (cargado en el Panel 0) y visible según los filtros de generación de la barra lateral.
2. Haber ejecutado o inicializado la evaluación M1/M2 (el Panel 4 llama automáticamente a `enrich_peptide_record` si la semilla carece de rueda helicoidal o predicciones M2).
3. Opcionalmente: haber sincronizado la bóveda en el Módulo 3 (para enriquecer la tabla de cruce M1+M2+M3) o enviado una coordenada objetivo desde el Módulo 3 o el Panel 5 (`infill_target_point`).

### 7.2 Flujo operativo paso a paso en la interfaz
1. **Inspección de cruce (`render_p4_cross_module_table`):** revisar la tabla unificada `Módulo 1 + Módulo 2 + Módulo 3` para identificar qué péptido presenta cuellos de botella (baja carga, baja `HC50`, `t1/2` corta o estado `EXCLUIDO`).
2. **Selección de semilla y bloqueos manuales (`render_p4_seed_and_locks`):**
   - Elegir la semilla en `Secuencia semilla a optimizar:` (`p4_seed_selector_id`) y revisar el diagnóstico del `Decision Advisor` (`suggest_next_best_action`).
   - Ajustar `Máximo de mutaciones simultáneas por ronda` (`1–5`, defecto `5`) y el semiángulo del hemisferio polar (`45–90°`, defecto `70°`).
   - En el selector `🔒 Selecciona manualmente las posiciones o motivos que deseas bloquear/conservar`, marcar las posiciones críticas (vacío por defecto). Desplegar opcionalmente la **Guía Posicional** y activar `🧠 Calcular conservación y top mutaciones Zero-Shot con ESM-2 (MLM)` para consultar `H_i` y `LLR` antes de fijar bloqueos.
3. **Ruta Motor A (`⚡ Motor A` en `render_p4_motor_a_tab`):**
   - Elegir una de las 6 intencionalidades (`INTENTION_MODES`), preferencia catiónica (`KR`, `K`, `R`) y número máximo de candidatos (`5–25`, defecto `12`).
   - Pulsar **⚡ Ejecutar Motor A**. Inspeccionar la tabla diferencial, la rueda helicoidal del mutante seleccionado (cara apolar/hidrófobos en gris) y la matriz de alineamiento con marcas `*` (mutación) y `🔒` (bloqueo).
4. **Ruta Motor B v2 (`🎯 Motor B` en `render_p4_motor_b_tab`):**
   - Si existe una diana importada (`infill_target_point`), verificar los ejes `X*` e `Y*` o limpiarla con `✖ Limpiar Diana`.
   - Seleccionar algoritmo (`SMS-EMOA`, `NSGA-II` o `NSGA-III`), formulación (`infill_3obj`, `infill_4obj` o `pareto_free_3obj`), alfabeto SPPS (`canonical`, `d_aa` o `d_aa_and_nnaa`), tamaño de población (`16–64`, defecto `32`) y generaciones (`4–25`, defecto `12`).
   - Activar según el objetivo: `🧠 Mutación ESM-2 LLR + Cruce por Caras Helicoidales` (activo por defecto), `🛡️ Modo Conservador AD-Guarded` (evalúa Conformal 90% por lote GPU) y `⚡ Parada temprana por meseta HV` (activo por defecto, paciencia $4$).
   - Pulsar **🎯 Ejecutar Optimizador Evolutivo**. Analizar las métricas KPI ($HV$, evaluaciones únicas, `🏆 Knee Points`, cobertura `MAP-Elites` y tiempo), la trayectoria hacia $(X^*, Y^*)$, el frente de Pareto, la curva de convergencia $HV_t$ y la grilla $5\times 5$ de `MAP-Elites`.
5. **Cierre del bucle cíclico (`Gen_N+1`):** seleccionar los mejores mutantes (el selector preselecciona por defecto hasta $3$) y pulsar **🚀 Enviar Mutantes Seleccionados al Módulo 1 (Nueva Generación)**. Confirmar en el banner superior y pulsar **📊 Ver Gen_N+1 en Módulo 1**.

### 7.3 Errores frecuentes y acciones correctivas

| Síntoma / Mensaje en UI | Causa técnica probable | Acción correctiva recomendada |
| :--- | :--- | :--- |
| *"No se encontraron sustituciones válidas con las restricciones actuales"* (Motor A) | Posiciones polares o apolares relevantes bloqueadas manualmente, o $\theta_{\text{polar}}$ demasiado estrecho ($45^\circ$). | Liberar posiciones en `p4_lock_multiselect` o ampliar el semiángulo polar a $70^\circ\text{–}85^\circ$. |
| *"No fue posible generar mutantes en el Motor B porque todas las posiciones están bloqueadas"* | `len(locked_positions) == len(canonical_sequence)`. | Desbloquear al menos $1$ posición para que `editable_0based` no quede vacío. |
| `Hipervolumen (HV) = 0.0000` o `0% Soluciones Factibles` en la curva de convergencia | Ninguna variante a $\le 5$ mutaciones logró cumplir simultáneamente todos los umbrales de `FilterConfig` y `developability_pass`. | Revisar `all_candidates` en el frente de Pareto, reinyectar el mejor `Knee Point` como `Gen_N+1` y ejecutar una segunda ronda evolutiva acumulada, o relajar temporalmente `FilterConfig` en Módulo 2. |
| Mutantes reinyectados no aumentan el conteo reportado (`0` añadidos) | La secuencia y su firma química ya existían en `peptide_pool` (`record_chemical_key` duplicado). | Seleccionar variantes distintas de la grilla `MAP-Elites` o cambiar el modo de alfabeto/intencionalidad. |

---

## 8. Interrelación con los demás módulos

| Dirección | Módulo enlazado | Contrato / artefacto exacto | Propósito en el ciclo DBTL |
| :--- | :--- | :--- | :--- |
| **Upstream** | [Panel 0 — Ingesta y Química](00_panel0_ingesta_quimica.md) | `PeptideRecord.chem_info` (`n_term_mod`, `c_term_mod`, `non_natural_positions`), `format_modified_sequence`, `parse_modified_sequence_string`, `record_chemical_key` | Preserva modificaciones terminales y NNAAs durante la mutagénesis y deduplica mutantes al reinyectar en el pool. |
| **Upstream** | [Módulo 1 — Descriptores y Desarrollabilidad](01_modulo1_descriptores_desarrollabilidad.md) | `enrich_peptide_record`, `compute_helical_vector`, `HelicalVectorResult.wheel_points` ($\delta_i, \Delta\phi_{\text{polar}}, \Delta\phi_{\text{apolar}}$), `DevelopabilityReport`, `plot_helical_wheel` | Provee la geometría helicoidal usada por Motor A, el cruce por caras de Motor B, la restricción $g_2$ y los ejes `PLOTTABLE_DESCRIPTOR_LABELS`. |
| **Upstream** | [Módulo 2 — Predicción Funcional Calibrada](02_modulo2_prediccion_funcional_plm_conformal.md) | `FilterConfig`, `FunctionalPrediction` (`acp_score`, `amp_ensemble_prob`, `hc50_um`, `tox_hemo_sum`, `desirability_score`, `conservative_desirability`, `ad_status`), `PLMEmbeddingEngine.get_full_llr_matrix`, `ConformalPLMSuite.predict_batch`, `suggest_next_best_action` | Evalúa en lote la aptitud multiobjetivo, impone la restricción de viabilidad $g_1$, provee la guía `ESM-2` LLR y protege contra `Out-of-Domain` en modo `AD-Guarded`. |
| **Upstream** | [Módulo 3 — Bóveda, Topología y MSA](03_modulo3_boveda_topologia_msa.md) | `find_nearest_neighbors`, `UnexploredHotspot.target_descriptors` vía `st.session_state["infill_target_point"]` | Alimenta la tabla de cruce M1+M2+M3 con homología conocida y envía coordenadas de zonas vacías confiables al Motor B. |
| **Upstream** | [Panel 5 — Validación 3D y Active Learning](05_panel5_validacion_3d_active_learning.md) | `BayesianTargetSuggestion.target_descriptors` vía `st.session_state["infill_target_point"]` (`infill_target_version`) | Transfiere blancos biofísicos optimizados con `Optuna NSGAIISampler` sobre evidencia *wet-lab* hacia la siguiente ronda de Motor B. |
| **Downstream** | [Panel 6 — Autopilot DBTL y Calibración](06_panel6_autopilot_dbtl_calibracion.md) | `run_physicochemical_intention_mutator`, `run_infill_mutator_nsga2`, `reinject_mutants_into_pool` | El orquestador autónomo invoca programáticamente ambos motores del Panel 4 según los cuellos de botella diagnosticados en la semilla. |
| **Transversal** | [Infraestructura Transversal, Sesiones, Reportes y UI](07_infraestructura_sesiones_reportes_storage.md) | `AppSessionState` (`peptide_pool`, `p4_motor_a_results`, `p4_motor_b_results`, `p4_cross_cache`), `ensure_generation_active`, `invalidate_derived_caches` | Mantiene la persistencia cíclica de `Gen_N+1`, limpia cachés obsoletas tras reinyección y habilita la exportación de resultados en informes globales. |

**Efectos en cascada ante cambios de parámetros:** modificar `FilterConfig` en el Módulo 2 altera inmediatamente las restricciones duras $g_1$ y el cálculo de `potency_score`/`safety_score` de Motor B; editar `locked_positions` en el Panel 4 dispara `enrich_peptide_record` e `invalidate_derived_caches`; y pulsar reinyección (`Gen_N+1`) activa la nueva generación mediante `ensure_generation_active`, invalida las cachés derivadas de M3/P4 (`p4_motor_a_results`, `p4_motor_b_results`, `mod3_topology_cache`) preservando los reportes 3D existentes de `peptide_pool`, y actualiza las entradas disponibles para el Módulo 1 y el Panel 5.

---
[← Anterior: Módulo 3](03_modulo3_boveda_topologia_msa.md) | [Índice de Referencia](README.md) | [Siguiente: Panel 5 →](05_panel5_validacion_3d_active_learning.md)
