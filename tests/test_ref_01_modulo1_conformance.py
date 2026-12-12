"""
Scientific Verification & Documentation Conformance Suite for Module 1 & Developability
(ref/01_modulo1_descriptores_desarrollabilidad.md <-> src/descriptors/* & src/developability.py).

Scope:
- First-principles verification of Henderson-Hasselbalch charge (pH 7.4/7.0/6.4, PKA_LEHNINGER),
  His-rich tumor/blood delta Z, terminal cap neutralization, and 60-step bisection pI (PKA_EMBOSS).
- First-principles verification of Eisenberg hydrophobic moment (100 deg/res, mu_x, mu_y, mu_h,
  mu_h_global, phi_apolar_deg, phi_polar_deg), GRAVY, Ikai AI, Boman Index, Guruprasad II,
  and Cavaco serum half-life.
- Preclinical developability probes: IIIIII AGGRESCAN hotspot, [dK]/[dR] + caps trypsin/SPPS
  protection, internal P / GG conformational warnings, all-D mirror amphipathicity probe,
  < 6 peptides 3D surface IDW interpolation, and < 2 peptides hierarchical clustering boundary.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pytest

from src.descriptors.physics import (
    calculate_cavaco_half_life,
    calculate_instability_index,
    calculate_isoelectric_point,
    calculate_net_charge,
    compute_descriptors,
    compute_helical_vector,
    enrich_peptide_record,
)
from src.descriptors.plots import (
    plot_chemical_space_2d,
    plot_helical_wheel,
    plot_hierarchical_clustering,
    plot_response_surface_3d,
)
from src.descriptors.scales import (
    _DIWV_MATRIX_RAW,
    _DIWV_ROWS,
    BOMAN_SCALE,
    CATEGORY_COLORS,
    CAVACO_NON_POLAR_RESIDUES,
    EISENBERG_SCALE,
    KYTE_DOOLITTLE_SCALE,
    PKA_EMBOSS,
    PKA_LEHNINGER,
    PLOTTABLE_DESCRIPTOR_LABELS,
)
from src.developability import (
    AGGRESCAN_A3V,
    analyze_aggregation_aggrescan,
    analyze_proteolytic_cleavage,
    analyze_spps_difficulty,
    compute_developability,
    detect_conformational_warnings,
)
from src.ingest_panel0 import (
    get_reference_control_records,
    load_monomer_dictionary,
    parse_batch_input,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REF_DOC_01 = PROJECT_ROOT / "ref" / "01_modulo1_descriptores_desarrollabilidad.md"


@pytest.fixture(scope="module")
def monomer_dict() -> Dict[str, dict]:
    return load_monomer_dictionary()


def _ref_henderson_hasselbalch(
    seq: str,
    ph: float,
    pka: Dict[str, float],
    n_cap: Optional[str] = None,
    c_cap: Optional[str] = None,
    nnaas: Optional[Dict[int, str]] = None,
    nnaa_defs: Optional[Dict[str, dict]] = None,
) -> float:
    q_pos = 0.0 if n_cap in {"Ac", "For", "Myr"} else 1.0 / (1.0 + 10.0 ** (ph - pka["N_term"]))
    q_neg = 0.0 if c_cap in {"NH2", "OMe"} else 1.0 / (1.0 + 10.0 ** (pka["C_term"] - ph))
    nnaa_map = nnaas or {}
    defs = nnaa_defs or {}
    for idx, aa in enumerate(seq, start=1):
        mod = nnaa_map.get(idx)
        if mod and mod in defs:
            pka_sc = defs[mod].get("pka_sidechain")
            cat = defs[mod].get("category", "polar_neutral")
            if pka_sc is not None:
                if cat == "basic":
                    q_pos += 1.0 / (1.0 + 10.0 ** (ph - float(pka_sc)))
                elif cat == "acidic":
                    q_neg += 1.0 / (1.0 + 10.0 ** (float(pka_sc) - ph))
            continue
        if aa in ("K", "R", "H"):
            q_pos += 1.0 / (1.0 + 10.0 ** (ph - pka[aa]))
        elif aa in ("D", "E", "C", "Y"):
            q_neg += 1.0 / (1.0 + 10.0 ** (pka[aa] - ph))
    return q_pos - q_neg


def _ref_bisection_pi(
    seq: str,
    n_cap: Optional[str] = None,
    c_cap: Optional[str] = None,
    nnaas: Optional[Dict[int, str]] = None,
    nnaa_defs: Optional[Dict[str, dict]] = None,
) -> float:
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        q = _ref_henderson_hasselbalch(seq, mid, PKA_EMBOSS, n_cap, c_cap, nnaas, nnaa_defs)
        if q > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def test_ref_01_document_and_catalog_counts() -> None:
    assert REF_DOC_01.exists()
    assert len(PLOTTABLE_DESCRIPTOR_LABELS) == 71

    recs = get_reference_control_records()
    flat = recs[1].to_flat_dict()
    for key in PLOTTABLE_DESCRIPTOR_LABELS:
        assert key in flat, f"Missing plottable descriptor '{key}' in PeptideRecord.to_flat_dict()"


def test_henderson_hasselbalch_his_tumor_selectivity_caps_and_pi_first_principles(
    monomer_dict: Dict[str, dict],
) -> None:
    nnaa_defs = monomer_dict["non_natural_monomers"]
    seq_his = "GFLKHWKHLGKGLGKALKAFKK"

    for ph in (7.4, 7.0, 6.4):
        got = calculate_net_charge(seq_his, ph=ph, pka_scale=PKA_LEHNINGER)
        exp = _ref_henderson_hasselbalch(seq_his, ph, PKA_LEHNINGER)
        assert got == pytest.approx(exp, abs=1e-12)

    d_his = compute_descriptors(seq_his, monomer_dict=monomer_dict)
    assert d_his.delta_charge_tumor_blood == pytest.approx(d_his.net_charge_ph6_4 - d_his.net_charge_ph7_4, abs=1e-12)
    assert d_his.delta_charge_tumor_blood > 0.45  # 2 His protonate significantly at pH 6.4 vs 7.4

    # Poly-His shows strong tumor-acidic charge gain
    d_poly_h = compute_descriptors("HHHHHH", monomer_dict=monomer_dict)
    assert d_poly_h.delta_charge_tumor_blood > 1.4

    # Terminal cap neutralization: Ac- removes N-term +1, -NH2 removes C-term -1
    q_uncapped = calculate_net_charge("GFLK", ph=7.4, pka_scale=PKA_LEHNINGER)
    q_ac = calculate_net_charge("GFLK", ph=7.4, pka_scale=PKA_LEHNINGER, n_term_mod="Ac")
    q_nh2 = calculate_net_charge("GFLK", ph=7.4, pka_scale=PKA_LEHNINGER, c_term_mod="NH2")
    q_both = calculate_net_charge("GFLK", ph=7.4, pka_scale=PKA_LEHNINGER, n_term_mod="Ac", c_term_mod="NH2")
    n_term_pos = 1.0 / (1.0 + 10.0 ** (7.4 - PKA_LEHNINGER["N_term"]))
    c_term_neg = 1.0 / (1.0 + 10.0 ** (PKA_LEHNINGER["C_term"] - 7.4))
    assert q_uncapped - q_ac == pytest.approx(n_term_pos, abs=1e-12)
    assert q_nh2 - q_uncapped == pytest.approx(c_term_neg, abs=1e-12)
    assert q_both == pytest.approx(1.0 / (1.0 + 10.0 ** (7.4 - PKA_LEHNINGER["K"])), abs=1e-12)

    # 60-step bisection pI verification (EMBOSS) including NNAAs and caps
    pi_seq = "Ac-GFL[Dap]E[Orn]H-NH2"
    rec = parse_batch_input(f"PiTest: {pi_seq}", monomer_dict=monomer_dict)[0]
    exp_pi = _ref_bisection_pi(
        rec.canonical_sequence,
        n_cap=rec.chem_info.n_term_mod,
        c_cap=rec.chem_info.c_term_mod,
        nnaas=rec.chem_info.non_natural_positions,
        nnaa_defs=nnaa_defs,
    )
    direct_pi = calculate_isoelectric_point(
        rec.canonical_sequence,
        pka_scale=PKA_EMBOSS,
        n_term_mod=rec.chem_info.n_term_mod,
        c_term_mod=rec.chem_info.c_term_mod,
        non_natural_positions=rec.chem_info.non_natural_positions,
        monomer_dict=monomer_dict,
    )
    assert rec.descriptors.pi == pytest.approx(exp_pi, abs=1e-12)
    assert direct_pi == pytest.approx(exp_pi, abs=1e-12)
    q_at_pi = calculate_net_charge(
        rec.canonical_sequence,
        ph=rec.descriptors.pi,
        pka_scale=PKA_EMBOSS,
        n_term_mod=rec.chem_info.n_term_mod,
        c_term_mod=rec.chem_info.c_term_mod,
        non_natural_positions=rec.chem_info.non_natural_positions,
        monomer_dict=monomer_dict,
    )
    assert abs(q_at_pi) < 1e-10


def test_eisenberg_helical_vector_and_phases_first_principles(monomer_dict: Dict[str, dict]) -> None:
    seq = "GFLKAIKHVGKAVGKAALKAVKK"
    hel = compute_helical_vector(seq, angle_step_deg=100.0, window_size=11, monomer_dict=monomer_dict)

    h_vals = [EISENBERG_SCALE[aa] for aa in seq]
    angles_rad = [math.radians((i * 100.0) % 360.0) for i in range(len(seq))]
    mx_g = sum(h * math.cos(r) for h, r in zip(h_vals, angles_rad, strict=True)) / len(seq)
    my_g = sum(h * math.sin(r) for h, r in zip(h_vals, angles_rad, strict=True)) / len(seq)
    mu_g = math.hypot(mx_g, my_g)

    win_mags = [
        math.hypot(
            sum(h_vals[k] * math.cos(angles_rad[k]) for k in range(s, s + 11)) / 11.0,
            sum(h_vals[k] * math.sin(angles_rad[k]) for k in range(s, s + 11)) / 11.0,
        )
        for s in range(len(seq) - 11 + 1)
    ]
    exp_mu_h = max(win_mags)
    exp_phi_apolar = math.degrees(math.atan2(my_g, mx_g)) % 360.0
    exp_phi_polar = (exp_phi_apolar + 180.0) % 360.0

    assert hel.mu_h_global == pytest.approx(mu_g, abs=1e-12)
    assert hel.mu_h == pytest.approx(exp_mu_h, abs=1e-12)
    assert hel.phi_apolar_deg == pytest.approx(exp_phi_apolar, abs=1e-12)
    assert hel.phi_polar_deg == pytest.approx(exp_phi_polar, abs=1e-12)
    assert hel.mu_x == pytest.approx(exp_mu_h * math.cos(math.radians(exp_phi_apolar)), abs=1e-12)
    assert hel.mu_y == pytest.approx(exp_mu_h * math.sin(math.radians(exp_phi_apolar)), abs=1e-12)
    assert hel.mu_h_window_size == 11

    # Check spiral radius formula for L > 18 (index 19 -> i=18, layer=1)
    pt19 = hel.wheel_points[18]
    assert math.hypot(pt19.x, pt19.y) == pytest.approx(1.22, abs=1e-12)
    for pt in hel.wheel_points:
        assert 0.0 <= pt.delta_phi_polar_deg <= 180.0
        assert 0.0 <= pt.delta_phi_apolar_deg <= 180.0
        assert pt.delta_phi_polar_deg + pt.delta_phi_apolar_deg == pytest.approx(180.0, abs=1e-9)

    # Short peptide (< 11 aa): mu_h equals mu_h_global and mu_h_window_size == 0
    short_hel = compute_helical_vector("KLAKLAKKL", angle_step_deg=100.0, window_size=11)
    assert short_hel.mu_h_window_size == 0
    assert short_hel.mu_h == pytest.approx(short_hel.mu_h_global, abs=1e-12)


def test_gravy_akai_boman_instability_and_cavaco_first_principles(monomer_dict: Dict[str, dict]) -> None:
    seq = "GFLKHWKHLGKGLGKALKAFKK"
    d = compute_descriptors(seq, monomer_dict=monomer_dict)
    n = len(seq)

    exp_gravy = sum(KYTE_DOOLITTLE_SCALE[aa] for aa in seq) / n
    exp_ai = (100.0 * seq.count("A") / n) + 2.9 * (100.0 * seq.count("V") / n) + 3.9 * (
        100.0 * (seq.count("I") + seq.count("L")) / n
    )
    exp_boman = sum(BOMAN_SCALE[aa] for aa in seq) / n
    exp_diwv = (10.0 / n) * sum(
        _DIWV_MATRIX_RAW[seq[i]][_DIWV_ROWS.index(seq[i + 1])] for i in range(n - 1)
    )

    assert d.gravy == pytest.approx(exp_gravy, abs=1e-12)
    assert d.aliphatic_index == pytest.approx(exp_ai, abs=1e-12)
    assert d.boman_index == pytest.approx(exp_boman, abs=1e-12)
    assert calculate_instability_index(seq) == pytest.approx(exp_diwv, abs=1e-6)
    assert d.instability_index == pytest.approx(exp_diwv, abs=1e-6)

    # Cavaco analytical serum half-life
    np_pct = 100.0 * sum(1 for aa in seq if aa in CAVACO_NON_POLAR_RESIDUES) / n
    w_flag = 1.0 if "W" in seq else 0.0
    y_flag = 1.0 if seq.count("Y") >= 2 else 0.0
    ip_flag = 1.0 if d.pi > 10.0 else 0.0
    exp_t_half = math.exp(2.226 + 0.053 * np_pct - 1.515 * w_flag + 1.290 * y_flag - 1.052 * ip_flag)
    got_t_half, got_np_pct = calculate_cavaco_half_life(seq, d.pi)
    assert got_np_pct == pytest.approx(np_pct, abs=1e-12)
    assert got_t_half == pytest.approx(exp_t_half, abs=1e-10)
    assert d.half_life_min == pytest.approx(exp_t_half, abs=1e-10)


def test_developability_aggrescan_hotspot_protease_and_spps_probes() -> None:
    # 1. IIIIII AGGRESCAN hotspot
    mean_a3v, max_a4v, hotspots = analyze_aggregation_aggrescan("IIIIII")
    assert mean_a3v == pytest.approx(AGGRESCAN_A3V["I"], abs=1e-3)
    assert max_a4v == pytest.approx(1.822, abs=1e-3)
    assert max_a4v > -0.02
    assert hotspots == ["1-6:IIIIII (a4v=1.82)"]
    dev_iii = compute_developability("IIIIII", net_charge_ph7_4=0.0, hydrophobic_ratio=1.0)
    assert dev_iii.developability_pass is False
    assert any("AGGRESCAN" in flag for flag in dev_iii.summary_flags)

    # 2. [dK] / [dR] + Ac- cap trypsin & SPPS protection
    seq_tryp = "QFLKRLK"
    bare_prot = analyze_proteolytic_cleavage(seq_tryp)
    assert bare_prot["trypsin_sites"] == 2  # K4->R5 and R5->L6 (K7 is C-term)
    mod_prot = analyze_proteolytic_cleavage(seq_tryp, non_natural_positions={4: "dK", 5: "dR"})
    assert mod_prot["trypsin_sites"] == 0
    assert mod_prot["proteolysis_protection_pct"] > bare_prot["proteolysis_protection_pct"]

    # Pure trypsin substrate (with non-elastase G/K/R) achieves 100% protection when K/R replaced by [dK]/[dR]
    pure_tryp = analyze_proteolytic_cleavage("GGKRK", non_natural_positions={3: "dK", 4: "dR"})
    assert pure_tryp["trypsin_sites"] == 0
    assert pure_tryp["proteolysis_protection_pct"] == pytest.approx(100.0, abs=0.1)

    # Keil rule: KP / RP immune to trypsin
    assert analyze_proteolytic_cleavage("GFLKPAARPK")["trypsin_sites"] == 0

    # Ac- cap protects N-terminal Q against pyroglutamate cyclization penalty (-10 in SPPS)
    spps_free, flags_free = analyze_spps_difficulty("QFLKRLK", n_term_mod=None)
    spps_ac, flags_ac = analyze_spps_difficulty("QFLKRLK", n_term_mod="Ac")
    assert spps_free - spps_ac == pytest.approx(10.0, abs=1e-6)
    assert any("piroglutamato" in f for f in flags_free)
    assert not any("piroglutamato" in f for f in flags_ac)


def test_conformational_warnings_proline_gg_and_all_d_mirror_probe(
    monomer_dict: Dict[str, dict],
) -> None:
    # Internal P (3 <= pos <= n-2) vs terminal P (pos 2 or n-1)
    w_internal = detect_conformational_warnings("GFLKPKAVLK")
    w_terminal = detect_conformational_warnings("GPFLKAVLPK")
    assert any("Prolina interna" in w for w in w_internal)
    assert not any("Prolina interna" in w for w in w_terminal)

    # GG hinge warning (note: elif suppresses the >=22% Gly count warning when GG is present)
    w_gg = detect_conformational_warnings("GGGGGGGGGG")
    assert any("Doble Glicina" in w for w in w_gg)
    assert not any("Alta proporción de Gly" in w for w in w_gg)

    # All-D mirror peptide without Gly preserves mu_h, avoids diastereomer helix penalty, 100% protease protected
    seq_l = "KLAKLAKKLAKLAK"
    all_d_tokens = "".join(f"[d{aa}]" for aa in seq_l)
    rec_l = parse_batch_input(f"AllL: {seq_l}", monomer_dict=monomer_dict)[0]
    rec_d = parse_batch_input(f"AllD: {all_d_tokens}", monomer_dict=monomer_dict)[0]

    assert rec_d.helical.mu_h == pytest.approx(rec_l.helical.mu_h, abs=1e-6)
    assert rec_d.helical.mu_h_global == pytest.approx(rec_l.helical.mu_h_global, abs=1e-6)
    assert rec_d.helical.helix_propensity_pct == pytest.approx(rec_l.helical.helix_propensity_pct, abs=1e-6)
    assert rec_d.developability.proteolysis_protection_pct == pytest.approx(100.0, abs=0.1)
    assert any("todo-D" in w for w in rec_d.developability.conformational_warnings)

    # All-D peptide containing achiral Gly ('G') is recognized as todo-D mirror helix (no diastereomer penalty)
    rec_dg = parse_batch_input("AllDG: [dK][dL][dA]G[dK][dL][dA][dK][dL][dA]", monomer_dict=monomer_dict)[0]
    rec_lg = parse_batch_input("AllLG: KLAGKLAKLA", monomer_dict=monomer_dict)[0]
    assert any("todo-D" in w for w in rec_dg.developability.conformational_warnings)
    assert rec_dg.helical.helix_propensity_pct == pytest.approx(rec_lg.helical.helix_propensity_pct, abs=1e-6)


def test_plots_3d_idw_fallback_and_clustering_boundaries(monomer_dict: Dict[str, dict]) -> None:
    recs = get_reference_control_records(monomer_dict=monomer_dict)

    # Helical wheel colors and lock annotation
    recs[1].locked_positions = [4, 7]
    enrich_peptide_record(recs[1], monomer_dict=monomer_dict)
    fig_wheel = plot_helical_wheel(recs[1])
    assert CATEGORY_COLORS["hydrophobic"] == "#64748B"
    trace_texts = [t.text for t in fig_wheel.data if getattr(t, "text", None)]
    flat_labels = [lbl for sub in trace_texts for lbl in sub]
    assert any(lbl.startswith("🔒") for lbl in flat_labels)

    # 2D chemical space scatter
    fig_2d = plot_chemical_space_2d(recs, selected_ids=[recs[1].id])
    assert len(fig_2d.data) == 1

    # < 6 peptides 3D surface IDW interpolation renders finite 45x45 mesh without raising
    small_pool = recs[:3]
    fig_3d = plot_response_surface_3d(small_pool, grid_res=45)
    assert len(fig_3d.data) == 2
    z_grid = np.asarray(fig_3d.data[0].z, dtype=float)
    assert z_grid.shape == (45, 45)
    assert not np.isnan(z_grid).any()

    # Clustering boundary: < 2 peptides returns empty figure with informational title
    fig_clust_1 = plot_hierarchical_clustering(recs[:1])
    assert len(fig_clust_1.data) == 0
    assert "al menos 2 péptidos" in fig_clust_1.layout.title.text

    # Ward + non-euclidean metric safely falls back to average linkage
    fig_clust_ward = plot_hierarchical_clustering(recs[:4], method="ward", metric="cosine")
    assert len(fig_clust_ward.data) >= 2
    assert "Average" in fig_clust_ward.layout.title.text

    # Documented boundary discrepancy: UI (render_m1_clustering_fragment) blocks < 2 descriptors,
    # whereas plot_hierarchical_clustering() directly accepts 1 feature column and still plots.
    fig_clust_1col = plot_hierarchical_clustering(recs[:3], feature_cols=["mw"])
    assert len(fig_clust_1col.data) >= 2
