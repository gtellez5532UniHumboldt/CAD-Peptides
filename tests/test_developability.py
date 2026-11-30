"""
Pruebas del módulo de Desarrollabilidad Preclínica (tests/test_developability.py):
- Clivaje proteolítico y protección por D-aminoácidos, NNAAs y Prolina en P1'.
- Detección de hotspots agregantes AGGRESCAN.
- Solubilidad acuosa intrínseca y dificultad de síntesis SPPS.
- Alertas conformacionales de hélice alfa.
"""

from __future__ import annotations

from src.developability import (
    analyze_aggregation_aggrescan,
    analyze_proteolytic_cleavage,
    analyze_spps_difficulty,
    compute_developability,
    detect_conformational_warnings,
)


def test_proteolytic_cleavage_and_d_aa_nnaa_proline_protection():
    # K seguido de P NO es cortado por tripsina (regla de Keil)
    prot_kp = analyze_proteolytic_cleavage("GFLKPAALK")
    assert prot_kp["trypsin_sites"] == 0

    # Sin protección vs protegido con [dK] y [Orn]
    seq = "GFLKAIKHVGKAVGKAALKAVKK"
    unprot = analyze_proteolytic_cleavage(seq)
    assert unprot["trypsin_sites"] >= 5

    prot_mod = analyze_proteolytic_cleavage(
        seq, non_natural_positions={4: "dK", 7: "Orn", 11: "dK"}
    )
    assert prot_mod["trypsin_sites"] < unprot["trypsin_sites"]
    assert prot_mod["protected_sites"] >= 3
    assert prot_mod["proteolysis_protection_pct"] > 0.0


def test_aggrescan_detects_amyloid_hotspot_vs_soluble_peptide():
    mean_hot, max_hot, hotspots = analyze_aggregation_aggrescan("KKIIFFVVLLIIKK")
    mean_sol, max_sol, hotspots_sol = analyze_aggregation_aggrescan("KKDSQNKEDKKSQK")
    assert max_hot > 1.2
    assert len(hotspots) >= 1
    assert max_sol < -0.5
    assert len(hotspots_sol) == 0


def test_spps_difficulty_flags_problematic_motifs():
    score, flags = analyze_spps_difficulty(
        "QVVVVVVDGMAACPPIIIFWLAVIL",
        n_term_mod=None,
        non_natural_positions={5: "Aib", 6: "Aib"},
    )
    assert score >= 60.0
    joined = " | ".join(flags)
    assert "hidrofóbico" in joined
    assert "β-ramificado" in joined
    assert "aspartimida" in joined
    assert "Cys" in joined
    assert "Met" in joined
    assert "piroglutamato" in joined
    assert "PP" in joined
    assert "[Aib]" in joined


def test_conformational_warnings_proline_gg_and_diastereomer():
    w_pro = detect_conformational_warnings("GFLKVPKHVGKAVGKAALKAVKK")
    assert any("Prolina interna" in w for w in w_pro)

    w_gg = detect_conformational_warnings("GFLKAIKHVGGAVGKAALKAVKK")
    assert any("Doble Glicina" in w for w in w_gg)

    w_d = detect_conformational_warnings("GFLKAIKHVGKAVGKAALKAVKK", non_natural_positions={6: "dI"})
    assert any("Diastereómero" in w for w in w_d)

    all_d = {i + 1: f"d{aa}" for i, aa in enumerate("KLAKLAKKLAKLAK")}
    w_all_d = detect_conformational_warnings("KLAKLAKKLAKLAK", non_natural_positions=all_d)
    assert any("todo-D" in w for w in w_all_d)


def test_compute_developability_fails_extreme_poly_arg_or_insoluble_peptide():
    poly_r = compute_developability("R" * 20, net_charge_ph7_4=20.0, hydrophobic_ratio=0.0)
    assert poly_r.trypsin_sites == 19
    assert poly_r.developability_pass is False

    insol = compute_developability("IIIIFFFFVVVVLLLLIIII", net_charge_ph7_4=0.0, hydrophobic_ratio=1.0)
    assert insol.solubility_score < 0.30
    assert insol.developability_pass is False
