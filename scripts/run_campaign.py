"""
Interfaz CLI reproducible para campañas DBTL de `pepdesign-alpha` (scripts/run_campaign.py).

Subcomandos:
  - `run-round`: Ejecuta una ronda automática completa desde una secuencia semilla
    y exporta el paquete reproducible con snapshot congelado.
  - `ingest-wetlab`: Ingesta resultados experimentales CSV (con censura `>`/`<`),
    genera el Scorecard contra el snapshot y actualiza el `FamilyCalibrator` (LOOCV-gated).
  - `status`: Muestra estado, rondas, métricas y auditoría LOOCV de las campañas.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.active_learning import DEFAULT_WETLAB_DB_PATH
from src.autopilot_agent import (
    DEFAULT_CAMPAIGNS_ROOT,
    AutopilotConfig,
    ChemicalSpaceOptions,
    list_campaigns,
    load_campaign_round,
    run_autopilot_round,
)
from src.database_mod3 import PeptideVaultDB
from src.ml_predictors_mod2 import DEFAULT_MODEL_PATH, ConformalPLMPredictorSuite
from src.wetlab_calibration import ingest_campaign_wetlab_results


def _parse_locked_positions(raw: str) -> List[int]:
    if not raw or not raw.strip():
        return []
    out: List[int] = []
    for tok in raw.split(","):
        t = tok.strip()
        if t.isdigit():
            val = int(t)
            if val >= 1 and val not in out:
                out.append(val)
    return sorted(out)


def _cmd_run_round(args: argparse.Namespace) -> int:
    chem = ChemicalSpaceOptions(
        allow_canonical_l=True,
        allow_c_term_amidation=not args.no_amidation,
        allow_conditional_d_aa=not args.no_d_aa,
        d_aa_trigger_mode="always" if args.d_aa_always else "conditional_bottleneck",
        allow_n_term_acetylation=bool(args.allow_acetylation),
        allow_nnaas=bool(args.allow_nnaa),
    )

    vault: Optional[PeptideVaultDB] = None
    if not args.no_vault:
        v_path = Path(args.vault_path) if args.vault_path else None
        vault = PeptideVaultDB(db_path=v_path) if v_path else PeptideVaultDB()
        vault.initialize_schema()

    suite = None
    if not args.no_conformal and DEFAULT_MODEL_PATH.exists():
        try:
            loaded = ConformalPLMPredictorSuite.load(DEFAULT_MODEL_PATH)
            if getattr(loaded, "is_fitted", False):
                suite = loaded
        except Exception as exc:
            print(f"[WARN] No se pudo cargar suite Conformal PLM: {exc}", file=sys.stderr)

    cfg = AutopilotConfig(
        seed_raw_sequence=args.seed,
        seed_name=args.name,
        campaign_id=args.campaign_id or "",
        round_num=int(args.round),
        locked_positions=_parse_locked_positions(args.lock),
        targeting_mode=args.mode,
        batch_size=max(1, min(10, int(args.batch_size))),
        max_mutations=max(1, min(5, int(args.max_mutations))),
        chemical_space=chem,
        enable_truncation=not args.no_truncation,
        enable_published_models=not args.no_published_models,
        enable_3d_validation=not args.no_3d,
        structure_3d_backend=args.backend_3d,
        campaigns_root=Path(args.campaigns_root),
        random_seed=int(args.random_seed),
    )

    res = run_autopilot_round(
        config=cfg,
        vault_db=vault,
        conformal_suite=suite,
        progress_callback=lambda msg, frac: print(f"[{int(frac * 100):3d}%] {msg}"),
    )

    print("\n=== Ronda DBTL Completada ===")
    print(f"Campaña:        {res.campaign_id} | Ronda {res.round_num}")
    print(f"Carpeta salida: {res.round_dir}")
    print(f"Calibrador:     {'Activo (R2+)' if res.calibrator_used else 'No aplicado (Base)'}")
    print(f"Lote ({len(res.batch_members)} péptidos):")
    for m in res.batch_members:
        f = m.record.functional
        mut_txt = ", ".join(m.mutations_from_seed) if m.mutations_from_seed else "-"
        print(
            f"  #{m.batch_rank:02d} [{m.role:<17}] {m.record.name:<22} "
            f"MIC~{f.estimated_mic_um:5.1f}uM | HC50~{f.hc50_um:5.1f}uM | "
            f"IC50_ACP~{f.estimated_ic50_um:5.1f}uM | Mut: {mut_txt}"
        )
    if res.warnings:
        print("\nAdvertencias:")
        for w in res.warnings:
            print(f"  - {w}")
    return 0


def _cmd_ingest_wetlab(args: argparse.Namespace) -> int:
    csv_p = Path(args.csv)
    if not csv_p.exists():
        print(f"[ERROR] No existe el archivo experimental: {csv_p}", file=sys.stderr)
        return 1
    if csv_p.suffix.lower() == ".xlsx":
        from src.active_learning import excel_bytes_to_csv_text

        csv_text = excel_bytes_to_csv_text(csv_p.read_bytes())
    else:
        csv_text = csv_p.read_text(encoding="utf-8", errors="replace")

    campaigns_root = Path(args.campaigns_root)
    c_dir = campaigns_root / args.campaign_id
    if not c_dir.exists():
        print(f"[ERROR] No existe la campaña: {c_dir}", file=sys.stderr)
        return 1

    v_path = Path(args.vault_path) if args.vault_path else None
    vault = PeptideVaultDB(db_path=v_path) if v_path else PeptideVaultDB()
    vault.initialize_schema()

    out = ingest_campaign_wetlab_results(
        campaign_dir=c_dir,
        round_num=int(args.round),
        csv_text=csv_text,
        vault=vault,
        assay_log_path=Path(args.assay_log_path),
        retrain_global_suite=bool(args.retrain_global),
    )
    sc = out["scorecard"]
    print("\n=== Validación & Calibración Wet-Lab ===")
    print(f"Campaña: {out['campaign_id']} | Ronda {out['round_num']}")
    print(f"Péptidos emparejados: {sc.n_matched_peptides}/{sc.n_snapshot_peptides}")
    print(f"AMP Metrics:      {json.dumps(sc.amp_metrics, ensure_ascii=False)}")
    print(f"Safety Metrics:   {json.dumps(sc.safety_metrics, ensure_ascii=False)}")
    print(f"ACP (Paralelo):   {json.dumps(sc.acp_metrics, ensure_ascii=False)}")
    print(f"Calibración LOOCV: {json.dumps(out['calibration_summary'], ensure_ascii=False)}")
    print(f"Calibrador guardado en: {out['calibrator_path']}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    campaigns_root = Path(args.campaigns_root)
    if args.campaign_id:
        c_dir = campaigns_root / args.campaign_id
        if not c_dir.exists():
            print(f"[ERROR] No existe la campaña: {c_dir}", file=sys.stderr)
            return 1
        camps = [c for c in list_campaigns(campaigns_root) if c["campaign_id"] == args.campaign_id]
        if not camps:
            print(f"No hay rondas registradas en {c_dir}")
            return 0
        info = camps[0]
        print(f"Campaña: {info['campaign_id']} | Semilla: {info['seed_name']} | Modo: {info['targeting_mode']}")
        print(f"Rondas: {info['rounds']} | Validadas: {info['validated_rounds']} | Calibrador: {info['has_calibrator']}")
        for rn in info["rounds"]:
            r_data = load_campaign_round(c_dir, rn)
            val = r_data.get("validation")
            if val:
                print(
                    f"  Ronda {rn}: {val['n_matched_peptides']}/{val['n_snapshot_peptides']} emparejados | "
                    f"AMP={val['amp_metrics']} | Safety={val['safety_metrics']}"
                )
            else:
                print(f"  Ronda {rn}: pendiente de validación wet-lab ({len(r_data['snapshot'])} candidatos)")
        if r_data.get("calibration_audit"):
            print("Última auditoría LOOCV:")
            print(json.dumps(r_data["calibration_audit"][-1], indent=2, ensure_ascii=False))
        return 0

    all_c = list_campaigns(campaigns_root)
    if not all_c:
        print(f"No hay campañas registradas en {campaigns_root}")
        return 0
    for c in all_c:
        print(
            f"- {c['campaign_id']} | seed={c['seed_name']} | mode={c['targeting_mode']} | "
            f"rondas={c['rounds']} | validadas={c['validated_rounds']} | calibrador={c['has_calibrator']}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CLI de Autopilot DBTL y Calibración Wet-Lab (pepdesign-alpha)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run-round", help="Ejecuta una ronda automática completa desde una semilla.")
    p_run.add_argument("--seed", required=True, help="Secuencia semilla (FASTA o modificada).")
    p_run.add_argument("--name", default="Seed_Peptide", help="Nombre de la semilla.")
    p_run.add_argument("--campaign-id", default="", help="ID de campaña (para continuar R2+, opcional en R1).")
    p_run.add_argument("--round", type=int, default=1, help="Número de ronda (1, 2, 3...).")
    p_run.add_argument(
        "--mode",
        choices=("AMP_FOCUSED", "MIXED_DUAL", "ACP_FOCUSED"),
        default="AMP_FOCUSED",
        help="Modo objetivo (siempre congela AMP+ACP en snapshot).",
    )
    p_run.add_argument("--batch-size", type=int, default=8, help="Tamaño del lote experimental (6-10).")
    p_run.add_argument("--max-mutations", type=int, default=5, help="Máximo de mutaciones respecto a la semilla (1-5).")
    p_run.add_argument("--lock", default="", help="Posiciones bloqueadas 1-based separadas por coma (ej. 1,2,10).")
    p_run.add_argument("--no-amidation", action="store_true", help="Deshabilitar amidación C-terminal (-NH2).")
    p_run.add_argument("--no-d-aa", action="store_true", help="Deshabilitar inserción de D-aminoácidos.")
    p_run.add_argument("--d-aa-always", action="store_true", help="Permitir D-aa siempre (no solo condicional).")
    p_run.add_argument("--allow-acetylation", action="store_true", help="Permitir acetilación N-terminal (Ac-).")
    p_run.add_argument("--allow-nnaa", action="store_true", help="Permitir aminoácidos no naturales (Orn/Aib/Dab/Nle).")
    p_run.add_argument("--no-truncation", action="store_true", help="Desactivar escáner de truncamiento (>24 aa).")
    p_run.add_argument("--no-published-models", action="store_true", help="Omitir modelos sidecar publicados.")
    p_run.add_argument("--no-conformal", action="store_true", help="Omitir suite PLM Conformal global.")
    p_run.add_argument("--no-3d", action="store_true", help="Omitir validación 3D Top-N.")
    p_run.add_argument(
        "--backend-3d",
        choices=("esmfold_local", "auto", "idealized"),
        default="esmfold_local",
        help="Backend de plegamiento 3D.",
    )
    p_run.add_argument("--no-vault", action="store_true", help="Omitir consulta a PeptideVaultDB.")
    p_run.add_argument("--vault-path", default="", help="Ruta custom a PeptideVaultDB.")
    p_run.add_argument("--campaigns-root", default=str(DEFAULT_CAMPAIGNS_ROOT), help="Carpeta raíz de campañas.")
    p_run.add_argument("--random-seed", type=int, default=42, help="Semilla aleatoria reproducible.")
    p_run.set_defaults(func=_cmd_run_round)

    p_ing = sub.add_parser("ingest-wetlab", help="Ingesta CSV wet-lab, valida snapshot y calibra familia.")
    p_ing.add_argument("--campaign-id", required=True, help="ID de la campaña.")
    p_ing.add_argument("--round", type=int, required=True, help="Ronda evaluada.")
    p_ing.add_argument("--csv", required=True, help="Ruta al archivo CSV o Excel (.xlsx) experimental.")
    p_ing.add_argument("--retrain-global", action="store_true", help="Recalibrar también la suite PLM global.")
    p_ing.add_argument("--vault-path", default="", help="Ruta custom a PeptideVaultDB.")
    p_ing.add_argument("--assay-log-path", default=str(DEFAULT_WETLAB_DB_PATH), help="Ruta a wetlab_assays.duckdb.")
    p_ing.add_argument("--campaigns-root", default=str(DEFAULT_CAMPAIGNS_ROOT), help="Carpeta raíz de campañas.")
    p_ing.set_defaults(func=_cmd_ingest_wetlab)

    p_st = sub.add_parser("status", help="Consulta campañas, rondas validadas y auditoría LOOCV.")
    p_st.add_argument("--campaign-id", default="", help="ID de campaña (opcional).")
    p_st.add_argument("--campaigns-root", default=str(DEFAULT_CAMPAIGNS_ROOT), help="Carpeta raíz de campañas.")
    p_st.set_defaults(func=_cmd_status)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
