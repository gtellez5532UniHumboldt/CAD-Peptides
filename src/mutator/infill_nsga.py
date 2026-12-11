"""
Motor B — Explorador Multiobjetivo Discreto (SMS-EMOA / NSGA-II / NSGA-III + fallback nativo)
para Infill de Espacios Vacíos y Optimización Libre de Pareto.
"""

from __future__ import annotations

import itertools
import math
import random
import time as _time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.constants import AA_TO_IDX
from src.descriptors_mod1 import enrich_peptide_record
from src.embeddings_plm import PLMEmbeddingEngine
from src.functional_mod2 import apply_conformal_plm_result_to_record
from src.ingest_panel0 import format_modified_sequence, load_monomer_dictionary
from src.models import (
    FilterConfig,
    MutantCandidate,
    PeptideRecord,
)
from src.mutator.alphabet import (
    HAS_PYMOO,
    NSGA2,
    NSGA3,
    SMSEMOA,
    Callback,
    Crossover,
    ElementwiseDuplicateElimination,
    Mutation,
    Problem,
    Sampling,
    TournamentSelection,
    _build_discrete_alphabet,
    _build_map_elites_archive,
    _build_mutant_record,
    _compute_biophysical_preference_matrix,
    _compute_crowding_distance,
    _compute_normalized_hypervolume,
    _compute_potency_and_safety_scores,
    _constrained_non_dominated_sort,
    _identify_pareto_knee_points,
    _select_das_dennis_partitions,
    get_reference_directions,
    pymoo_minimize,
)


@dataclass
class _InfillSearchContext:
    """Contexto cohesivo del espacio de búsqueda y caché de evaluación para Motor B."""

    seed_record: PeptideRecord
    x_col: str
    y_col: str
    target_x: float
    target_y: float
    scale_x: float
    scale_y: float
    eff_tol_x: float
    eff_tol_y: float
    algo_key: str
    obj_mode: str
    n_obj: int
    max_mut: int
    max_nc: int
    helical_crossover: bool
    chemical_alphabet_mode: str
    ad_guarded: bool
    conformal_suite: Optional[Any]
    plm_engine: Optional[PLMEmbeddingEngine]
    monomer_dict: Dict[str, Any]
    filter_cfg: FilterConfig
    editable_0based: List[int]
    alphabet: List[Tuple[str, Optional[str]]]
    tok_to_idx: Dict[Tuple[str, Optional[str]], int]
    base_seq: str
    base_nnaas_1based: Dict[int, str]
    base_edit_vec: np.ndarray
    base_raw_key: str
    llr_full: np.ndarray
    llr_source: str
    has_active_llr: bool
    combined_score_mat: np.ndarray
    proposal_probs: np.ndarray
    edit_pos_weights: np.ndarray
    polar_var_mask: np.ndarray
    hv_ref_point: np.ndarray
    n_term_seed: Optional[str]
    c_term_seed: Optional[str]
    eval_cache: Dict[str, Tuple[np.ndarray, np.ndarray, MutantCandidate]] = field(default_factory=dict)
    convergence_history: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def n_res(self) -> int:
        return len(self.base_seq)

    @property
    def n_tok(self) -> int:
        return len(self.alphabet)

    @property
    def n_edit(self) -> int:
        return len(self.editable_0based)

    def decode_vec(self, vec: np.ndarray) -> Tuple[str, Dict[int, str], str]:
        chars = list(self.base_seq)
        nnaas = dict(self.base_nnaas_1based)
        for vi, pos0 in enumerate(self.editable_0based):
            t_idx = int(vec[vi]) % self.n_tok
            aa, mod_code = self.alphabet[t_idx]
            chars[pos0] = aa
            pos1 = pos0 + 1
            if mod_code is not None:
                nnaas[pos1] = mod_code
            elif t_idx != int(self.base_edit_vec[vi]):
                nnaas.pop(pos1, None)
        can_seq = "".join(chars)
        raw_key = format_modified_sequence(
            can_seq,
            n_term_mod=self.n_term_seed,
            c_term_mod=self.c_term_seed,
            non_natural_positions=nnaas,
        )
        return can_seq, nnaas, raw_key

    def compute_edits_from_decoded(
        self,
        can_seq: str,
        nnaas: Dict[int, str],
    ) -> Tuple[List[str], List[int], float]:
        muts: List[str] = []
        positions: List[int] = []
        llr_sum = 0.0
        for idx1 in range(1, self.n_res + 1):
            a0 = self.base_seq[idx1 - 1]
            m0 = self.base_nnaas_1based.get(idx1)
            a1 = can_seq[idx1 - 1]
            m1 = nnaas.get(idx1)
            if a1 != a0 or m1 != m0:
                positions.append(idx1)
                if m1 is not None:
                    muts.append(f"{a0}{idx1}[{m1}]")
                    t_i = self.tok_to_idx.get((a1, m1), AA_TO_IDX.get(a1, 0))
                else:
                    muts.append(f"{a0}{idx1}{a1}")
                    t_i = AA_TO_IDX.get(a1, 0)
                llr_sum += float(self.llr_full[idx1 - 1, t_i])
        return muts, positions, round(llr_sum, 3)

    def sample_token_for_var(self, vi: int, local_rng: random.Random, exclude_idx: int) -> int:
        pos0 = self.editable_0based[vi]
        probs = self.proposal_probs[pos0].copy()
        if 0 <= exclude_idx < self.n_tok:
            probs[exclude_idx] = 0.0
        total = float(np.sum(probs))
        if total <= 1e-12:
            choices = [ti for ti in range(self.n_tok) if ti != exclude_idx]
            return local_rng.choice(choices) if choices else 0
        probs = probs / total
        r = local_rng.random()
        cdf = 0.0
        for ti, pv in enumerate(probs):
            cdf += float(pv)
            if r <= cdf:
                return ti
        return self.n_tok - 1

    def sample_var_index(self, local_rng: random.Random) -> int:
        r = local_rng.random()
        cdf = 0.0
        for vi, w in enumerate(self.edit_pos_weights):
            cdf += float(w)
            if r <= cdf:
                return vi
        return len(self.editable_0based) - 1

    def repair_vec(self, vec: np.ndarray, local_rng: random.Random) -> np.ndarray:
        """Reparación guiada por calidad (LLR + biofísica) con cota estricta de mutaciones."""
        arr = np.asarray(vec, dtype=int).copy() % self.n_tok

        if self.n_tok > 20:
            nc_diff = [
                vi for vi in range(len(arr))
                if int(arr[vi]) != int(self.base_edit_vec[vi]) and int(arr[vi]) >= 20
            ]
            if len(nc_diff) > self.max_nc:
                nc_diff.sort(
                    key=lambda vi: float(self.combined_score_mat[self.editable_0based[vi], int(arr[vi])])
                    + local_rng.uniform(-0.20, 0.20)
                )
                for vi in nc_diff[: len(nc_diff) - self.max_nc]:
                    arr[vi] = self.base_edit_vec[vi]

        diff_vis = [vi for vi in range(len(arr)) if int(arr[vi]) != int(self.base_edit_vec[vi])]
        if len(diff_vis) > self.max_mut:
            diff_vis.sort(
                key=lambda vi: float(self.combined_score_mat[self.editable_0based[vi], int(arr[vi])])
                + local_rng.uniform(-0.25, 0.25)
            )
            for vi in diff_vis[: len(diff_vis) - self.max_mut]:
                arr[vi] = self.base_edit_vec[vi]
        elif len(diff_vis) == 0:
            vi = self.sample_var_index(local_rng)
            chosen_tok = self.sample_token_for_var(vi, local_rng, exclude_idx=int(self.base_edit_vec[vi]))
            if chosen_tok >= 20 and self.max_nc == 0:
                chosen_tok = self.sample_token_for_var(vi, local_rng, exclude_idx=int(self.base_edit_vec[vi])) % 20
                if chosen_tok == int(self.base_edit_vec[vi]):
                    chosen_tok = (chosen_tok + 1) % 20
            arr[vi] = chosen_tok
        return arr

    def random_valid_vec(self, local_rng: random.Random) -> np.ndarray:
        k_mut = local_rng.randint(1, min(self.max_mut, len(self.editable_0based)))
        chosen_vis: List[int] = []
        attempts = 0
        while len(chosen_vis) < k_mut and attempts < k_mut * 6:
            attempts += 1
            vi = self.sample_var_index(local_rng)
            if vi not in chosen_vis:
                chosen_vis.append(vi)
        if not chosen_vis:
            chosen_vis = [local_rng.randrange(len(self.editable_0based))]
        vec = self.base_edit_vec.copy()
        for vi in chosen_vis:
            vec[vi] = self.sample_token_for_var(vi, local_rng, exclude_idx=int(self.base_edit_vec[vi]))
        return self.repair_vec(vec, local_rng)

    def build_warm_start_vectors(self, n_warm: int, local_rng: random.Random) -> List[np.ndarray]:
        """Genera mutantes semilla informados (top 1-mut y 2-mut según LLR + dirección biofísica)."""
        if n_warm <= 0:
            return []
        ranked_single: List[Tuple[float, int, int]] = []
        for vi, pos0 in enumerate(self.editable_0based):
            base_ti = int(self.base_edit_vec[vi])
            for ti in range(self.n_tok):
                if ti == base_ti or (ti >= 20 and self.max_nc == 0):
                    continue
                ranked_single.append((float(self.combined_score_mat[pos0, ti]), vi, ti))
        ranked_single.sort(key=lambda t: t[0], reverse=True)

        warm_vecs: List[np.ndarray] = []
        seen_keys: set[str] = set()
        used_per_pos: Dict[int, int] = {}

        n_single = max(1, n_warm // 2)
        top_singles_kept: List[Tuple[int, int]] = []
        for _, vi, ti in ranked_single:
            if len(warm_vecs) >= n_single:
                break
            if used_per_pos.get(vi, 0) >= 2:
                continue
            v = self.base_edit_vec.copy()
            v[vi] = ti
            v = self.repair_vec(v, local_rng)
            _, _, rk = self.decode_vec(v)
            if rk != self.base_raw_key and rk not in seen_keys:
                seen_keys.add(rk)
                warm_vecs.append(v)
                used_per_pos[vi] = used_per_pos.get(vi, 0) + 1
                top_singles_kept.append((vi, ti))

        if self.max_mut >= 2 and len(top_singles_kept) >= 2:
            for (vi1, ti1), (vi2, ti2) in itertools.combinations(top_singles_kept[:10], 2):
                if len(warm_vecs) >= n_warm:
                    break
                if vi1 == vi2:
                    continue
                v = self.base_edit_vec.copy()
                v[vi1] = ti1
                v[vi2] = ti2
                v = self.repair_vec(v, local_rng)
                _, _, rk = self.decode_vec(v)
                if rk != self.base_raw_key and rk not in seen_keys:
                    seen_keys.add(rk)
                    warm_vecs.append(v)

        return warm_vecs

    def evaluate_decoded_batch(self, items: Sequence[Tuple[str, Dict[int, str], str]]) -> None:
        """Evalúa en lote las secuencias no cacheadas (M1 + Desarrollabilidad + M2 + Conformal)."""
        pending: List[Tuple[str, Dict[int, str], str]] = []
        seen_batch: set[str] = set()
        for can_seq, nnaas, raw_key in items:
            if raw_key == self.base_raw_key or raw_key in self.eval_cache or raw_key in seen_batch:
                continue
            seen_batch.add(raw_key)
            pending.append((can_seq, nnaas, raw_key))

        if not pending:
            return

        built_records: List[PeptideRecord] = []
        built_meta: List[Tuple[str, List[str], List[int], float]] = []

        for can_seq, nnaas, raw_key in pending:
            mut_list, mut_pos, llr_delta = self.compute_edits_from_decoded(can_seq, nnaas)
            hamming = len(mut_list)
            mut_tag = "_".join(mut_list[:3]) + (f"_+{hamming - 3}" if hamming > 3 else "")
            target_desc = (
                f"ParetoLibre({self.filter_cfg.targeting_mode})"
                if self.obj_mode == "pareto_free_3obj"
                else f"Infill ({self.x_col}={self.target_x:.2f}, {self.y_col}={self.target_y:.2f})"
            )
            rec = _build_mutant_record(
                parent_record=self.seed_record,
                mutant_seq=can_seq,
                engine_origin=f"Panel4_MotorB_{self.algo_key.upper()}",
                name_suffix=f"Inf_{mut_tag}",
                notes=f"{self.algo_key.upper()} {target_desc}: {', '.join(mut_list)}",
                monomer_dict=self.monomer_dict,
                filter_cfg=self.filter_cfg,
                non_natural_positions_override=nnaas,
            )
            built_records.append(rec)
            built_meta.append((raw_key, mut_list, mut_pos, llr_delta))

        if self.ad_guarded and self.conformal_suite is not None and getattr(self.conformal_suite, "is_fitted", False):
            conf_preds = self.conformal_suite.predict_batch(
                sequences=[r.canonical_sequence for r in built_records],
                descriptors_list=[r.descriptors for r in built_records],
                helical_list=[r.helical for r in built_records],
                smiles_list=[r.chem_info.smiles for r in built_records],
                engine=self.plm_engine,
            )
            for rec, cp in zip(built_records, conf_preds, strict=False):
                apply_conformal_plm_result_to_record(rec, cp, filter_cfg=self.filter_cfg)

        base_charge = self.seed_record.descriptors.net_charge_ph7_4
        base_mu_h = self.seed_record.helical.mu_h
        base_hr = self.seed_record.descriptors.hydrophobic_ratio
        base_acp = self.seed_record.functional.acp_score
        base_hc50 = self.seed_record.functional.hc50_um
        base_hl = self.seed_record.functional.half_life_min

        for rec, (raw_key, mut_list, mut_pos, llr_delta) in zip(built_records, built_meta, strict=False):
            hamming = len(mut_list)
            flat = rec.to_flat_dict()
            val_x = float(flat.get(self.x_col, 0.0))
            val_y = float(flat.get(self.y_col, 0.0))

            dist_xy = math.hypot((val_x - self.target_x) / self.scale_x, (val_y - self.target_y) / self.scale_y)
            in_tol = (
                rec.functional.passes_exclusion_filters
                if self.obj_mode == "pareto_free_3obj"
                else ((abs(val_x - self.target_x) <= self.eff_tol_x) and (abs(val_y - self.target_y) <= self.eff_tol_y))
            )
            eff_des = (
                rec.functional.conservative_desirability
                if (self.ad_guarded and self.conformal_suite is not None and rec.functional.conservative_desirability > 0.0)
                else rec.functional.desirability_score
            )
            potency_s, safety_s = _compute_potency_and_safety_scores(rec, self.filter_cfg, ad_guarded=self.ad_guarded)

            if self.obj_mode == "infill_4obj":
                obj_vec = np.array([dist_xy, float(hamming), 1.0 - potency_s, 1.0 - safety_s], dtype=float)
            elif self.obj_mode == "pareto_free_3obj":
                obj_vec = np.array([float(hamming), 1.0 - potency_s, 1.0 - safety_s], dtype=float)
            else:
                obj_vec = np.array([dist_xy, float(hamming), float(1.0 - eff_des)], dtype=float)

            g1 = 0.0
            if not rec.functional.passes_exclusion_filters:
                mode = getattr(self.filter_cfg, "targeting_mode", "MIXED_DUAL")
                if mode in ("MIXED_DUAL", "ACP_FOCUSED"):
                    g1 += max(0.0, self.filter_cfg.min_acp_score - rec.functional.acp_score)
                if mode in ("MIXED_DUAL", "AMP_FOCUSED"):
                    amp_val = rec.functional.amp_ensemble_prob or rec.functional.amp_probability
                    g1 += max(0.0, self.filter_cfg.min_amp_prob - amp_val)
                g1 += max(0.0, rec.functional.tox_hemo_sum - self.filter_cfg.max_tox_hemo_sum)
                g1 += max(0.0, self.filter_cfg.min_hc50_um - rec.functional.hc50_um) / 100.0
                g1 = max(g1, 0.05)

            dev = rec.developability
            g2 = 0.0
            if not dev.developability_pass:
                g2 += max(0.0, dev.max_aggregation_window - 1.05)
                g2 += max(0.0, 0.30 - dev.solubility_score) * 2.0
                g2 += max(0.0, dev.spps_difficulty_score - 60.0) / 50.0
                g2 = max(g2, 0.05)
            if self.ad_guarded and rec.functional.ad_status == "Out-of-Domain":
                g2 += 0.50 + float(rec.functional.ad_distance)

            constr_vec = np.array([g1, g2], dtype=float)
            rationale = (
                f"{self.algo_key.upper()} Discreto ({', '.join(mut_list)}): "
                f"{self.x_col}={val_x:.2f}, {self.y_col}={val_y:.2f}, "
                f"Pot={potency_s:.2f}, Seg={safety_s:.2f}, dH={hamming}, Dev={dev.developability_score:.2f}."
            )
            cand = MutantCandidate(
                record=rec,
                parent_id=self.seed_record.id,
                parent_name=self.seed_record.name,
                parent_sequence=self.base_seq,
                mutations=mut_list,
                mutated_positions=mut_pos,
                hamming_distance=hamming,
                engine_type="MotorB_Infill_NSGA2",
                intention_or_target=(
                    f"Pareto Libre ({self.filter_cfg.targeting_mode})"
                    if self.obj_mode == "pareto_free_3obj"
                    else f"Infill ({self.x_col}={self.target_x:.2f}, {self.y_col}={self.target_y:.2f})"
                ),
                delta_charge=round(rec.descriptors.net_charge_ph7_4 - base_charge, 2),
                delta_mu_h=round(rec.helical.mu_h - base_mu_h, 3),
                delta_hydrophobic_ratio=round(rec.descriptors.hydrophobic_ratio - base_hr, 3),
                delta_acp_score=round(rec.functional.acp_score - base_acp, 2),
                delta_hc50_um=round(rec.functional.hc50_um - base_hc50, 1),
                delta_half_life_min=round(rec.functional.half_life_min - base_hl, 2),
                target_distance_xy=round(dist_xy, 4),
                within_target_tolerance=in_tol,
                pareto_rank=1,
                crowding_distance=0.0,
                is_knee_point=False,
                potency_score=potency_s,
                safety_score=safety_s,
                esm2_llr_delta=llr_delta,
                rationale=rationale,
            )
            self.eval_cache[raw_key] = (obj_vec, constr_vec, cand)

    def record_generation_metrics(self, gen_num: int) -> float:
        if not self.eval_cache:
            return 0.0
        all_o = np.array([v[0] for v in self.eval_cache.values()], dtype=float)
        all_c = np.array([float(np.sum(np.maximum(0.0, v[1]))) for v in self.eval_cache.values()], dtype=float)
        hv_now = _compute_normalized_hypervolume(all_o, all_c, self.hv_ref_point)
        feas_ratio = round(float(np.mean(all_c <= 1e-12)), 4)
        fronts_now = _constrained_non_dominated_sort(all_o, all_c)
        n_r1 = len(fronts_now[0]) if fronts_now else 0
        self.convergence_history.append(
            {
                "generation": int(gen_num),
                "hypervolume": hv_now,
                "feasible_ratio": feas_ratio,
                "n_pareto_rank1": int(n_r1),
                "unique_evaluated": len(self.eval_cache),
            }
        )
        return hv_now


def _prepare_infill_search_space(
    seed_record: PeptideRecord,
    x_col: str,
    y_col: str,
    target_x: float,
    target_y: float,
    tol_x: Optional[float],
    tol_y: Optional[float],
    max_mutations: int,
    locked_positions: Optional[Sequence[int]],
    monomer_dict: Dict[str, Any],
    filter_cfg: FilterConfig,
    conformal_suite: Optional[Any],
    ad_guarded: bool,
    plm_engine: Optional[PLMEmbeddingEngine],
    algorithm: str,
    objective_mode: str,
    use_esm2_llr: bool,
    helical_crossover: bool,
    chemical_alphabet_mode: str,
    max_non_canonical_edits: int,
    llr_matrix_override: Optional[np.ndarray],
    entropy_override: Optional[np.ndarray],
) -> Optional[_InfillSearchContext]:
    """Inicializa alfabeto, kernel Softmax LLR + biofísica y contexto del espacio de búsqueda."""
    algo_key = (algorithm or "nsga2").strip().lower()
    if algo_key not in ("sms_emoa", "nsga2", "nsga3"):
        algo_key = "nsga2"
    obj_mode = (objective_mode or "infill_3obj").strip().lower()
    if obj_mode not in ("infill_3obj", "infill_4obj", "pareto_free_3obj"):
        obj_mode = "infill_3obj"
    n_obj = 4 if obj_mode == "infill_4obj" else 3

    max_mut = max(1, min(5, int(max_mutations)))
    max_nc = max(0, min(max_mut, int(max_non_canonical_edits)))
    locked_set_1based = set(locked_positions if locked_positions is not None else seed_record.locked_positions)
    base_seq = seed_record.canonical_sequence
    n_res = len(base_seq)

    if not seed_record.helical.wheel_points or (
        seed_record.functional.acp_score == 0.0 and seed_record.functional.hc50_um == 0.0
    ):
        enrich_peptide_record(seed_record, monomer_dict=monomer_dict, filter_cfg=filter_cfg)

    editable_0based = [i for i in range(n_res) if (i + 1) not in locked_set_1based]
    if not editable_0based:
        return None

    seed_flat = seed_record.to_flat_dict()
    seed_x = float(seed_flat.get(x_col, 0.0))
    seed_y = float(seed_flat.get(y_col, 0.0))
    scale_x = max(abs(target_x - seed_x), abs(target_x) * 0.15, 0.25)
    scale_y = max(abs(target_y - seed_y), abs(target_y) * 0.15, 0.25)
    eff_tol_x = float(tol_x) if (tol_x is not None and tol_x > 0) else round(scale_x * 0.35, 3)
    eff_tol_y = float(tol_y) if (tol_y is not None and tol_y > 0) else round(scale_y * 0.35, 3)

    alphabet = _build_discrete_alphabet(chemical_alphabet_mode, monomer_dict)
    n_tok = len(alphabet)
    tok_to_idx: Dict[Tuple[str, Optional[str]], int] = {tok: idx for idx, tok in enumerate(alphabet)}
    base_nnaas_1based: Dict[int, str] = dict(seed_record.chem_info.non_natural_positions or {})
    base_edit_vec = np.array(
        [
            tok_to_idx.get((base_seq[p0], base_nnaas_1based.get(p0 + 1)), AA_TO_IDX.get(base_seq[p0], 0))
            for p0 in editable_0based
        ],
        dtype=int,
    )

    llr_full = np.zeros((n_res, n_tok), dtype=np.float64)
    pos_entropies = np.full((n_res,), float(math.log2(20.0)), dtype=np.float64)
    llr_source = "Biophysical_Only"

    if llr_matrix_override is not None and llr_matrix_override.shape == (n_res, 20):
        llr_20 = np.asarray(llr_matrix_override, dtype=np.float64)
        llr_source = "Custom_LLR_Matrix"
        if entropy_override is not None and len(entropy_override) == n_res:
            pos_entropies = np.asarray(entropy_override, dtype=np.float64)
    elif use_esm2_llr and plm_engine is not None:
        llr_20_raw, ent_raw, llr_source = plm_engine.get_full_llr_matrix(base_seq)
        llr_20 = np.asarray(llr_20_raw, dtype=np.float64) if llr_20_raw.shape == (n_res, 20) else np.zeros((n_res, 20))
        if len(ent_raw) == n_res:
            pos_entropies = np.asarray(ent_raw, dtype=np.float64)
    else:
        llr_20 = np.zeros((n_res, 20), dtype=np.float64)

    for ti, (aa, mod_code) in enumerate(alphabet):
        aa_i = AA_TO_IDX.get(aa, 0)
        llr_full[:, ti] = llr_20[:, aa_i]
        if mod_code is not None:
            llr_full[:, ti] -= 0.15

    bio_mat = _compute_biophysical_preference_matrix(
        seed_record=seed_record,
        x_col=x_col,
        y_col=y_col,
        target_x=target_x,
        target_y=target_y,
        alphabet=alphabet,
        objective_mode=obj_mode,
    )

    has_active_llr = float(np.max(np.abs(llr_20))) > 1e-6
    w_llr = 0.85 if has_active_llr else 0.0
    combined_score_mat = w_llr * llr_full + 0.90 * bio_mat
    proposal_probs = np.zeros((n_res, n_tok), dtype=np.float64)
    for pos0 in range(n_res):
        logits = combined_score_mat[pos0] / 0.95
        logits = logits - float(np.max(logits))
        exps = np.exp(np.clip(logits, -20.0, 20.0))
        soft = exps / max(float(np.sum(exps)), 1e-12)
        probs = 0.90 * soft + (0.10 / float(n_tok))
        proposal_probs[pos0] = probs / float(np.sum(probs))

    max_ent = float(math.log2(20.0))
    edit_pos_weights = np.array(
        [0.35 + 0.65 * float(np.clip(pos_entropies[p0] / max_ent, 0.0, 1.0)) for p0 in editable_0based],
        dtype=np.float64,
    )
    edit_pos_weights = edit_pos_weights / max(float(np.sum(edit_pos_weights)), 1e-12)

    wheel_by_pos0 = {pt.index - 1: pt for pt in seed_record.helical.wheel_points}
    polar_var_mask = np.array(
        [
            (wheel_by_pos0[p0].delta_phi_polar_deg <= 90.0) if p0 in wheel_by_pos0 else (vi % 2 == 0)
            for vi, p0 in enumerate(editable_0based)
        ],
        dtype=bool,
    )

    if obj_mode == "infill_3obj":
        hv_ref_point = np.array([3.5, float(max_mut) + 1.0, 1.15], dtype=float)
    elif obj_mode == "infill_4obj":
        hv_ref_point = np.array([3.5, float(max_mut) + 1.0, 1.15, 1.15], dtype=float)
    else:
        hv_ref_point = np.array([float(max_mut) + 1.0, 1.15, 1.15], dtype=float)

    n_term_seed = seed_record.chem_info.n_term_mod
    c_term_seed = seed_record.chem_info.c_term_mod
    base_raw_key = format_modified_sequence(
        base_seq,
        n_term_mod=n_term_seed,
        c_term_mod=c_term_seed,
        non_natural_positions=base_nnaas_1based,
    )

    return _InfillSearchContext(
        seed_record=seed_record,
        x_col=x_col,
        y_col=y_col,
        target_x=target_x,
        target_y=target_y,
        scale_x=scale_x,
        scale_y=scale_y,
        eff_tol_x=eff_tol_x,
        eff_tol_y=eff_tol_y,
        algo_key=algo_key,
        obj_mode=obj_mode,
        n_obj=n_obj,
        max_mut=max_mut,
        max_nc=max_nc,
        helical_crossover=helical_crossover,
        chemical_alphabet_mode=chemical_alphabet_mode,
        ad_guarded=ad_guarded,
        conformal_suite=conformal_suite,
        plm_engine=plm_engine,
        monomer_dict=monomer_dict,
        filter_cfg=filter_cfg,
        editable_0based=editable_0based,
        alphabet=alphabet,
        tok_to_idx=tok_to_idx,
        base_seq=base_seq,
        base_nnaas_1based=base_nnaas_1based,
        base_edit_vec=base_edit_vec,
        base_raw_key=base_raw_key,
        llr_full=llr_full,
        llr_source=llr_source,
        has_active_llr=has_active_llr,
        combined_score_mat=combined_score_mat,
        proposal_probs=proposal_probs,
        edit_pos_weights=edit_pos_weights,
        polar_var_mask=polar_var_mask,
        hv_ref_point=hv_ref_point,
        n_term_seed=n_term_seed,
        c_term_seed=c_term_seed,
    )


def _run_pymoo_discrete_nsga(
    ctx: _InfillSearchContext,
    pop_size: int,
    n_generations: int,
    random_seed: int,
    early_stop_patience: int,
) -> Tuple[bool, str]:
    """Ejecuta optimización evolutiva discreta por lotes mediante pymoo (SMS-EMOA / NSGA-II / NSGA-III)."""
    backend_used = f"NSGA-II Discreto Integrado (Deb Constrained Dominance | {ctx.obj_mode})"
    if not HAS_PYMOO or Problem is None or pymoo_minimize is None:
        return False, backend_used

    try:
        op_rng = random.Random(random_seed + 101)  # noqa: S311  # deterministic scientific PRNG
        pen_f = np.concatenate([[10.0], np.ones(ctx.n_obj - 1, dtype=float)])
        pen_g = np.array([5.0, 5.0], dtype=float)

        class _PeptideBatchProblem(Problem):  # type: ignore
            def __init__(self) -> None:
                super().__init__(
                    n_var=ctx.n_edit,
                    n_obj=ctx.n_obj,
                    n_ieq_constr=2,
                    xl=0,
                    xu=ctx.n_tok - 1,
                    vtype=int,
                )

            def _evaluate(self, X: np.ndarray, out: Dict[str, Any], *args: Any, **kwargs: Any) -> None:
                decoded = [ctx.decode_vec(row) for row in X]
                ctx.evaluate_decoded_batch(decoded)
                F_mat = np.zeros((len(X), ctx.n_obj), dtype=float)
                G_mat = np.zeros((len(X), 2), dtype=float)
                for i, (_, _, rk) in enumerate(decoded):
                    if rk == ctx.base_raw_key or rk not in ctx.eval_cache:
                        F_mat[i] = pen_f
                        G_mat[i] = pen_g
                    else:
                        o_v, c_v, _ = ctx.eval_cache[rk]
                        F_mat[i] = o_v
                        G_mat[i] = c_v
                out["F"] = F_mat
                out["G"] = G_mat

        class _WarmStartDiscreteSampling(Sampling):  # type: ignore
            def _do(self, problem: Any, n_samples: int, **kwargs: Any) -> np.ndarray:
                X = np.zeros((n_samples, ctx.n_edit), dtype=int)
                seen: set[str] = set()
                warm_budget = max(1, int(round(n_samples * 0.35)))
                warm_list = ctx.build_warm_start_vectors(warm_budget, op_rng)
                idx_out = 0
                for wv in warm_list:
                    if idx_out >= n_samples:
                        break
                    _, _, rk = ctx.decode_vec(wv)
                    seen.add(rk)
                    X[idx_out, :] = wv
                    idx_out += 1
                while idx_out < n_samples:
                    vec = ctx.random_valid_vec(op_rng)
                    for _ in range(8):
                        _, _, rk = ctx.decode_vec(vec)
                        if rk not in seen:
                            break
                        vec = ctx.random_valid_vec(op_rng)
                    _, _, rk = ctx.decode_vec(vec)
                    seen.add(rk)
                    X[idx_out, :] = vec
                    idx_out += 1
                return X

        class _HelicalFaceDiscreteCrossover(Crossover):  # type: ignore
            def __init__(self) -> None:
                super().__init__(n_parents=2, n_offsprings=2)

            def _do(self, problem: Any, X: np.ndarray, **kwargs: Any) -> np.ndarray:
                _, n_matings, n_var = X.shape
                Y = np.zeros((2, n_matings, n_var), dtype=int)
                for k in range(n_matings):
                    p1, p2 = X[0, k], X[1, k]
                    if ctx.helical_crossover and op_rng.random() < 0.55:
                        c1 = np.where(ctx.polar_var_mask, p1, p2)
                        c2 = np.where(ctx.polar_var_mask, p2, p1)
                    else:
                        c1 = ctx.base_edit_vec.copy()
                        c2 = ctx.base_edit_vec.copy()
                        active_vis = [
                            vi for vi in range(n_var)
                            if int(p1[vi]) != int(ctx.base_edit_vec[vi]) or int(p2[vi]) != int(ctx.base_edit_vec[vi])
                        ]
                        for vi in active_vis:
                            if op_rng.random() < 0.5:
                                c1[vi], c2[vi] = p1[vi], p2[vi]
                            else:
                                c1[vi], c2[vi] = p2[vi], p1[vi]
                    Y[0, k] = ctx.repair_vec(c1, op_rng)
                    Y[1, k] = ctx.repair_vec(c2, op_rng)
                return Y

        class _PLMGuidedDiscreteMutation(Mutation):  # type: ignore
            def _do(self, problem: Any, X: np.ndarray, **kwargs: Any) -> np.ndarray:
                Y = X.copy()
                for i in range(len(Y)):
                    if op_rng.random() < 0.78:
                        vi = ctx.sample_var_index(op_rng)
                        if op_rng.random() < 0.25 and int(Y[i, vi]) != int(ctx.base_edit_vec[vi]):
                            Y[i, vi] = ctx.base_edit_vec[vi]
                        else:
                            Y[i, vi] = ctx.sample_token_for_var(vi, op_rng, exclude_idx=int(Y[i, vi]))
                    Y[i] = ctx.repair_vec(Y[i], op_rng)
                return Y

        class _PeptideDuplicateElimination(ElementwiseDuplicateElimination):  # type: ignore
            def is_equal(self, a: Any, b: Any) -> bool:
                return bool(np.array_equal(a.X, b.X))

        class _HypervolumeCallback(Callback):  # type: ignore
            def notify(self, algorithm_obj: Any) -> None:
                gen_n = int(getattr(algorithm_obj, "n_gen", len(ctx.convergence_history) + 1))
                ctx.record_generation_metrics(gen_n)
                if (
                    early_stop_patience > 0
                    and len(ctx.convergence_history) >= max(5, early_stop_patience + 1)
                    and ctx.convergence_history[-1]["feasible_ratio"] > 0.0
                ):
                    prev_hv = ctx.convergence_history[-1 - early_stop_patience]["hypervolume"]
                    curr_hv = ctx.convergence_history[-1]["hypervolume"]
                    if (curr_hv - prev_hv) < 1e-4:
                        algorithm_obj.termination.force_termination = True

        pymoo_prob = _PeptideBatchProblem()
        common_ops = dict(
            sampling=_WarmStartDiscreteSampling(),
            crossover=_HelicalFaceDiscreteCrossover(),
            mutation=_PLMGuidedDiscreteMutation(),
            eliminate_duplicates=_PeptideDuplicateElimination(),
        )
        if ctx.algo_key == "sms_emoa":
            pymoo_algo = SMSEMOA(pop_size=pop_size, n_offsprings=pop_size, **common_ops)
            algo_title = "pymoo SMS-EMOA Discreto (Hipervolumen"
        elif ctx.algo_key == "nsga3":
            n_part = _select_das_dennis_partitions(ctx.n_obj, pop_size)
            ref_dirs = get_reference_directions("das-dennis", ctx.n_obj, n_partitions=n_part)
            eff_pop = max(pop_size, len(ref_dirs))

            def _det_nsga3_tournament(
                pop_arg: Any, P_arg: np.ndarray, random_state: Any = None, **kw_arg: Any
            ) -> np.ndarray:
                rng_t = random_state if random_state is not None else np.random.default_rng(random_seed)
                S_out = np.zeros(P_arg.shape[0], dtype=int)
                for idx_p in range(P_arg.shape[0]):
                    a_i, b_i = int(P_arg[idx_p, 0]), int(P_arg[idx_p, 1])
                    cva = float(pop_arg[a_i].CV[0]) if hasattr(pop_arg[a_i].CV, "__len__") else float(pop_arg[a_i].CV)
                    cvb = float(pop_arg[b_i].CV[0]) if hasattr(pop_arg[b_i].CV, "__len__") else float(pop_arg[b_i].CV)
                    if cva < cvb:
                        S_out[idx_p] = a_i
                    elif cvb < cva:
                        S_out[idx_p] = b_i
                    else:
                        S_out[idx_p] = a_i if float(rng_t.random()) < 0.5 else b_i
                return S_out[:, None]

            pymoo_algo = NSGA3(
                ref_dirs=ref_dirs,
                pop_size=eff_pop,
                selection=TournamentSelection(func_comp=_det_nsga3_tournament),
                **common_ops,
            )
            algo_title = f"pymoo NSGA-III Discreto ({len(ref_dirs)} RefDirs"
        else:
            pymoo_algo = NSGA2(pop_size=pop_size, **common_ops)
            algo_title = "pymoo NSGA-II Discreto (Restricciones Duras M2 + Desarrollabilidad"

        pymoo_minimize(
            pymoo_prob,
            pymoo_algo,
            ("n_gen", max(1, n_generations)),
            seed=random_seed,
            callback=_HypervolumeCallback(),
            verbose=False,
        )
        if ctx.eval_cache:
            ad_suffix = (
                " + AD-Guarded Conformal LCB/UCB"
                if (ctx.ad_guarded and ctx.conformal_suite is not None)
                else ""
            )
            llr_suffix = " + ESM-2 LLR" if ctx.has_active_llr else ""
            chem_suffix = f" + {ctx.chemical_alphabet_mode}" if ctx.chemical_alphabet_mode != "canonical" else ""
            return True, f"{algo_title}{llr_suffix}{chem_suffix}{ad_suffix})"
    except Exception as exc:
        backend_used = f"NSGA-II Discreto Integrado (Fallback de pymoo: {type(exc).__name__})"

    return False, backend_used


def _run_native_discrete_nsga(
    ctx: _InfillSearchContext,
    pop_size: int,
    n_generations: int,
    random_seed: int,
) -> None:
    """Ejecuta el fallback nativo vectorizado por lotes de NSGA-II con cota estricta de lazos."""
    rng_nat = random.Random(random_seed)  # noqa: S311  # deterministic scientific PRNG
    pop_vecs: List[np.ndarray] = ctx.build_warm_start_vectors(max(1, pop_size // 3), rng_nat)
    seen_nat: set[str] = {ctx.decode_vec(v)[2] for v in pop_vecs}
    attempts = 0
    while len(pop_vecs) < pop_size and attempts < pop_size * 6:
        attempts += 1
        v = ctx.random_valid_vec(rng_nat)
        rk = ctx.decode_vec(v)[2]
        if rk != ctx.base_raw_key and rk not in seen_nat:
            seen_nat.add(rk)
            pop_vecs.append(v)
    if not pop_vecs:
        pop_vecs = [ctx.random_valid_vec(rng_nat)]

    for gen_idx in range(1, max(1, n_generations) + 1):
        decoded_pop = [ctx.decode_vec(v) for v in pop_vecs]
        ctx.evaluate_decoded_batch(decoded_pop)
        pop_keys = [d[2] for d in decoded_pop]
        pop_objs = np.array([ctx.eval_cache[rk][0] for rk in pop_keys], dtype=float)
        pop_cvs = np.array([float(np.sum(np.maximum(0.0, ctx.eval_cache[rk][1]))) for rk in pop_keys], dtype=float)
        fronts = _constrained_non_dominated_sort(pop_objs, pop_cvs)

        rank_map: Dict[int, int] = {}
        crowd_map: Dict[int, float] = {}
        for f_idx, front in enumerate(fronts, start=1):
            c_dists = _compute_crowding_distance(pop_objs, front)
            for idx_p in front:
                rank_map[idx_p] = f_idx
                crowd_map[idx_p] = c_dists.get(idx_p, 0.0)

        def _tournament_select(
            _pv: Sequence[np.ndarray] = pop_vecs,
            _rm: Dict[int, int] = rank_map,
            _cm: Dict[int, float] = crowd_map,
        ) -> np.ndarray:
            i1, i2 = rng_nat.randrange(len(_pv)), rng_nat.randrange(len(_pv))
            r1, r2 = _rm.get(i1, 99), _rm.get(i2, 99)
            if r1 < r2:
                return _pv[i1]
            if r2 < r1:
                return _pv[i2]
            return _pv[i1] if _cm.get(i1, 0.0) >= _cm.get(i2, 0.0) else _pv[i2]

        offspring_vecs: List[np.ndarray] = []
        offspring_attempts = 0
        max_offspring_attempts = max(pop_size * 12, 24)
        while len(offspring_vecs) < pop_size and offspring_attempts < max_offspring_attempts:
            offspring_attempts += 1
            p1, p2 = _tournament_select(), _tournament_select()
            if ctx.helical_crossover and rng_nat.random() < 0.55:
                child = np.where(ctx.polar_var_mask, p1, p2)
            else:
                child = np.where([rng_nat.random() < 0.5 for _ in range(ctx.n_edit)], p1, p2)
            if rng_nat.random() < 0.75:
                vi = ctx.sample_var_index(rng_nat)
                if rng_nat.random() < 0.25 and int(child[vi]) != int(ctx.base_edit_vec[vi]):
                    child[vi] = ctx.base_edit_vec[vi]
                else:
                    child[vi] = ctx.sample_token_for_var(vi, rng_nat, exclude_idx=int(child[vi]))
            child = ctx.repair_vec(child, rng_nat)
            if ctx.decode_vec(child)[2] != ctx.base_raw_key:
                offspring_vecs.append(child)

        if not offspring_vecs and not pop_vecs:
            break

        combined_vecs = pop_vecs + offspring_vecs
        uniq_vecs: List[np.ndarray] = []
        uniq_keys: List[str] = []
        seen_comb: set[str] = set()
        decoded_comb: List[Tuple[str, Dict[int, str], str]] = []
        for v in combined_vecs:
            dec = ctx.decode_vec(v)
            if dec[2] != ctx.base_raw_key and dec[2] not in seen_comb:
                seen_comb.add(dec[2])
                uniq_vecs.append(v)
                uniq_keys.append(dec[2])
                decoded_comb.append(dec)

        ctx.evaluate_decoded_batch(decoded_comb)
        comb_objs = np.array([ctx.eval_cache[rk][0] for rk in uniq_keys], dtype=float)
        comb_cvs = np.array([float(np.sum(np.maximum(0.0, ctx.eval_cache[rk][1]))) for rk in uniq_keys], dtype=float)
        comb_fronts = _constrained_non_dominated_sort(comb_objs, comb_cvs)

        next_pop: List[np.ndarray] = []
        for front in comb_fronts:
            if len(next_pop) + len(front) <= pop_size:
                next_pop.extend(uniq_vecs[idx_f] for idx_f in front)
            else:
                c_dists = _compute_crowding_distance(comb_objs, front)
                sorted_by_crowd = sorted(front, key=lambda idx_f: c_dists.get(idx_f, 0.0), reverse=True)
                next_pop.extend(uniq_vecs[idx_f] for idx_f in sorted_by_crowd[: pop_size - len(next_pop)])
                break
        pop_vecs = next_pop
        ctx.record_generation_metrics(gen_idx)


def _finalize_infill_pareto_result(
    ctx: _InfillSearchContext,
    backend_used: str,
    t_start: float,
) -> Dict[str, Any]:
    """Ordena el archivo completo por dominancia restringida, knee points y MAP-Elites."""
    all_keys = list(ctx.eval_cache.keys())
    all_objs = np.array([ctx.eval_cache[k][0] for k in all_keys], dtype=float)
    all_cvs = np.array([float(np.sum(np.maximum(0.0, ctx.eval_cache[k][1]))) for k in all_keys], dtype=float)
    final_fronts = _constrained_non_dominated_sort(all_objs, all_cvs)

    all_candidates: List[MutantCandidate] = []
    obj_by_key: Dict[str, np.ndarray] = {k: ctx.eval_cache[k][0] for k in all_keys}
    for f_rank, front in enumerate(final_fronts, start=1):
        c_dists = _compute_crowding_distance(all_objs, front)
        for idx_s in front:
            key_s = all_keys[idx_s]
            _, _, cand_obj = ctx.eval_cache[key_s]
            cand_obj.pareto_rank = f_rank
            cand_obj.crowding_distance = round(float(c_dists.get(idx_s, 0.0)), 3)
            all_candidates.append(cand_obj)

    knee_keys = _identify_pareto_knee_points(all_candidates, obj_by_key, max_knees=3)
    knee_set = set(knee_keys)

    all_candidates.sort(
        key=lambda c: (
            c.pareto_rank,
            not (c.record.functional.passes_exclusion_filters and c.record.developability.developability_pass),
            not c.is_knee_point,
            c.target_distance_xy if ctx.obj_mode != "pareto_free_3obj" else -c.potency_score,
            -(c.record.functional.conservative_desirability or c.record.functional.desirability_score),
            c.hamming_distance,
        )
    )

    pareto_candidates = [c for c in all_candidates if c.pareto_rank == 1]
    if len(pareto_candidates) < 5:
        pareto_candidates = all_candidates[:12]

    knee_candidates = [c for c in all_candidates if c.record.raw_sequence in knee_set]
    final_hv = (
        ctx.convergence_history[-1]["hypervolume"]
        if ctx.convergence_history
        else _compute_normalized_hypervolume(all_objs, all_cvs, ctx.hv_ref_point)
    )
    map_elites = _build_map_elites_archive(
        candidates=all_candidates,
        x_col=ctx.x_col,
        y_col=ctx.y_col,
        objective_mode=ctx.obj_mode,
        target_x=ctx.target_x,
        target_y=ctx.target_y,
        grid_size=5,
    )

    return {
        "pareto_candidates": pareto_candidates[:20],
        "all_candidates": all_candidates,
        "knee_candidates": knee_candidates,
        "backend_used": backend_used,
        "algorithm": ctx.algo_key,
        "objective_mode": ctx.obj_mode,
        "chemical_alphabet_mode": ctx.chemical_alphabet_mode,
        "llr_source": ctx.llr_source,
        "x_col": ctx.x_col,
        "y_col": ctx.y_col,
        "target_x": ctx.target_x,
        "target_y": ctx.target_y,
        "tol_x": ctx.eff_tol_x,
        "tol_y": ctx.eff_tol_y,
        "convergence_history": ctx.convergence_history,
        "final_hypervolume": final_hv,
        "map_elites": map_elites,
        "runtime_sec": round(_time.perf_counter() - t_start, 3),
        "n_unique_evaluated": len(ctx.eval_cache),
    }


def run_infill_mutator_nsga2(
    seed_record: PeptideRecord,
    x_col: str,
    y_col: str,
    target_x: float,
    target_y: float,
    tol_x: Optional[float] = None,
    tol_y: Optional[float] = None,
    max_mutations: int = 5,
    locked_positions: Optional[Sequence[int]] = None,
    pop_size: int = 36,
    n_generations: int = 12,
    random_seed: int = 42,
    monomer_dict: Optional[Dict[str, Any]] = None,
    filter_cfg: Optional[FilterConfig] = None,
    use_pymoo: bool = True,
    conformal_suite: Optional[Any] = None,
    ad_guarded: bool = False,
    plm_engine: Optional[PLMEmbeddingEngine] = None,
    algorithm: str = "nsga2",
    objective_mode: str = "infill_3obj",
    use_esm2_llr: bool = True,
    helical_crossover: bool = True,
    chemical_alphabet_mode: str = "canonical",
    max_non_canonical_edits: int = 2,
    early_stop_patience: int = 0,
    llr_matrix_override: Optional[np.ndarray] = None,
    entropy_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Motor B v2 (Infill & Pareto Multiobjetivo Discreto con Evaluación Vectorizada por Lotes).
    """
    t_start = _time.perf_counter()
    eff_monomer = monomer_dict if monomer_dict is not None else load_monomer_dictionary()
    eff_filter = filter_cfg if filter_cfg is not None else FilterConfig()

    ctx = _prepare_infill_search_space(
        seed_record=seed_record,
        x_col=x_col,
        y_col=y_col,
        target_x=target_x,
        target_y=target_y,
        tol_x=tol_x,
        tol_y=tol_y,
        max_mutations=max_mutations,
        locked_positions=locked_positions,
        monomer_dict=eff_monomer,
        filter_cfg=eff_filter,
        conformal_suite=conformal_suite,
        ad_guarded=ad_guarded,
        plm_engine=plm_engine,
        algorithm=algorithm,
        objective_mode=objective_mode,
        use_esm2_llr=use_esm2_llr,
        helical_crossover=helical_crossover,
        chemical_alphabet_mode=chemical_alphabet_mode,
        max_non_canonical_edits=max_non_canonical_edits,
        llr_matrix_override=llr_matrix_override,
        entropy_override=entropy_override,
    )
    if ctx is None:
        algo_key = (algorithm or "nsga2").strip().lower()
        obj_mode = (objective_mode or "infill_3obj").strip().lower()
        return {
            "pareto_candidates": [],
            "all_candidates": [],
            "knee_candidates": [],
            "backend_used": "Blocked (All positions locked)",
            "algorithm": algo_key if algo_key in ("sms_emoa", "nsga2", "nsga3") else "nsga2",
            "objective_mode": obj_mode if obj_mode in ("infill_3obj", "infill_4obj", "pareto_free_3obj") else "infill_3obj",
            "chemical_alphabet_mode": chemical_alphabet_mode,
            "llr_source": "None",
            "x_col": x_col,
            "y_col": y_col,
            "target_x": target_x,
            "target_y": target_y,
            "tol_x": tol_x or 0.1,
            "tol_y": tol_y or 0.1,
            "convergence_history": [],
            "final_hypervolume": 0.0,
            "map_elites": _build_map_elites_archive([], x_col, y_col, obj_mode, target_x, target_y),
            "runtime_sec": round(_time.perf_counter() - t_start, 3),
            "n_unique_evaluated": 0,
        }

    pymoo_succeeded, backend_used = (
        _run_pymoo_discrete_nsga(ctx, pop_size, n_generations, random_seed, early_stop_patience)
        if (HAS_PYMOO and use_pymoo)
        else (False, f"NSGA-II Discreto Integrado (Deb Constrained Dominance | {ctx.obj_mode})")
    )
    if not pymoo_succeeded:
        _run_native_discrete_nsga(ctx, pop_size, n_generations, random_seed)

    return _finalize_infill_pareto_result(ctx, backend_used=backend_used, t_start=t_start)
