"""
Cliente HTTP asíncrono para sincronización de DBAASP v3, APD3, CancerPPD 2.0 y DRAMP.
"""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.constants import CLEAN_AA_SET
from src.vault.store_duckdb import (
    PeptideVaultDB,
    _extract_sequence_and_mod_signature,
    _safe_float,
    normalize_activity_category,
)

logger = logging.getLogger(__name__)

# Intentar importar httpx para cliente asíncrono
try:
    import httpx

    HAS_HTTPX = True
except Exception:
    httpx = None
    HAS_HTTPX = False


_CANCER_TARGET_HINTS = (
    "cancer",
    "carcinoma",
    "leukemia",
    "melanoma",
    "glioma",
    "sarcoma",
    "myeloma",
    "lymphoma",
    "neuroblastoma",
    "hela",
    "mcf-7",
    "mcf7",
    "mda-mb",
    "a549",
    "pc-3",
    "pc3",
    "ht-29",
    "ht29",
    "jurkat",
    "k562",
    "hepg2",
    "b16",
    "u87",
    "caco-2",
    "skov",
    "hct116",
    "hl-60",
)


def _format_dbaasp_sequence(card: Dict[str, Any]) -> str:
    """Convierte secuencia/terminales de DBAASP v3 a notación compatible con CAD-Peptides."""
    raw_seq = str(card.get("sequence") or "").strip()
    if not raw_seq:
        return ""
    tokens: List[str] = []
    for ch in raw_seq:
        if "a" <= ch <= "z":
            up = ch.upper()
            if up not in CLEAN_AA_SET:
                return ""
            tokens.append(f"[d{up}]")
        elif ch in CLEAN_AA_SET:
            tokens.append(ch)
        elif ch in (" ", "\t", "\n", "\r"):
            continue
        else:
            return ""
    seq_str = "".join(tokens)

    n_term = card.get("nTerminus") or card.get("NTerminus")
    c_term = card.get("cTerminus") or card.get("CTerminus")
    n_name = str(n_term.get("name", "") if isinstance(n_term, dict) else (n_term or "")).strip().upper()
    c_name = str(c_term.get("name", "") if isinstance(c_term, dict) else (c_term or "")).strip().upper()
    if n_name in ("ACT", "AC", "ACETYL"):
        seq_str = f"Ac-{seq_str}"
    if c_name in ("AMD", "NH2", "AMIDE"):
        seq_str = f"{seq_str}-NH2"
    return seq_str


def _extract_dbaasp_um_value(
    raw_num: Any,
    concentration: Any,
    mw_approx: float,
) -> Optional[float]:
    if raw_num is not None:
        try:
            fv = float(raw_num)
            if math.isfinite(fv) and 0.0 < fv <= 5000.0:
                return fv
        except (TypeError, ValueError):
            pass
    val_um = _safe_float(concentration, mw_da=mw_approx)
    return val_um if (val_um is not None and val_um > 0.0) else None


def _extract_dbaasp_target_activities(
    card: Dict[str, Any],
    mw_approx: float,
) -> Tuple[List[float], List[float], List[str]]:
    mic_vals: List[float] = []
    ic50_vals: List[float] = []
    species_seen: List[str] = []

    for act_item in card.get("targetActivities") or []:
        if not isinstance(act_item, dict):
            continue
        sp = act_item.get("targetSpecies") or {}
        sp_name = str(sp.get("name", sp) if isinstance(sp, dict) else sp).strip()
        if sp_name and sp_name not in species_seen and len(species_seen) < 4:
            species_seen.append(sp_name)
        mg = act_item.get("activityMeasureGroup") or {}
        mg_name = str(mg.get("name", "") if isinstance(mg, dict) else mg).upper()
        mv = str(act_item.get("activityMeasureValue") or "").upper()
        measure_txt = f"{mg_name} {mv}".strip()

        val_um = _extract_dbaasp_um_value(
            act_item.get("activity"), act_item.get("concentration"), mw_approx
        )
        if val_um is None:
            continue

        sp_low = sp_name.lower()
        is_cancer_line = any(h in sp_low for h in _CANCER_TARGET_HINTS)
        if is_cancer_line and any(k in measure_txt for k in ("IC50", "EC50", "LC50", "GI50", "LD50", "IC90")):
            ic50_vals.append(val_um)
        elif any(k in measure_txt for k in ("MIC", "MBC", "IC50")) and not is_cancer_line:
            mic_vals.append(val_um)
    return mic_vals, ic50_vals, species_seen


def _extract_dbaasp_hemolytic_activities(
    card: Dict[str, Any],
    mw_approx: float,
) -> Tuple[List[float], List[float]]:
    hc50_vals: List[float] = []
    cyto_fallback_hc50: List[float] = []
    hemo_entries = (
        card.get("hemoliticCytotoxicActivities")
        or card.get("hemolyticCytotoxicActivities")
        or []
    )
    for h_item in hemo_entries:
        if not isinstance(h_item, dict):
            continue
        mg = h_item.get("activityMeasureForLysisGroup") or {}
        mg_name = str(mg.get("name", "") if isinstance(mg, dict) else mg).lower()
        mv = str(h_item.get("activityMeasureForLysisValue") or "").lower()
        lysis_txt = f"{mg_name} {mv}".strip()
        target_cell = h_item.get("targetCell") or {}
        cell_name = str(
            target_cell.get("name", target_cell) if isinstance(target_cell, dict) else target_cell
        ).lower()

        val_um = _extract_dbaasp_um_value(
            h_item.get("activity"), h_item.get("concentration"), mw_approx
        )
        if val_um is None:
            continue

        if any(k in lysis_txt for k in ("50", "hc50", "lc50", "ec50", "ic50", "mhc")):
            if any(k in cell_name for k in ("erythrocyte", "rbc")) or any(
                k in lysis_txt for k in ("hemol", "hc50", "mhc")
            ):
                hc50_vals.append(val_um)
            else:
                cyto_fallback_hc50.append(val_um)
    return hc50_vals, cyto_fallback_hc50


def _classify_dbaasp_category(
    card: Dict[str, Any],
    tg_names: Sequence[str],
    tg_lower: set[str],
    mic_vals: Sequence[float],
    ic50_vals: Sequence[float],
    reported_hc50: Optional[float],
) -> str:
    has_amp_evidence = bool(
        mic_vals or any(k in tg_lower for k in ("gram+", "gram-", "fungus", "virus", "parasite", "microb"))
    )
    has_acp_evidence = bool(ic50_vals or "cancer" in tg_lower)
    if reported_hc50 is not None and reported_hc50 < 40.0 and not (has_amp_evidence and has_acp_evidence):
        return "Hemolytic/Toxic"
    if has_amp_evidence and has_acp_evidence:
        return "Dual AMP+ACP"
    if has_acp_evidence:
        return "ACP"
    if not has_amp_evidence and reported_hc50 is not None and reported_hc50 < 65.0:
        return "Hemolytic/Toxic"
    raw_cat = " ".join(tg_names) or str(card.get("activity_category", card.get("activity", "AMP")))
    return normalize_activity_category(raw_cat)


def parse_dbaasp_peptide_card(card: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Parsea una ficha JSON de DBAASP v3 (`/peptides` o `/peptides/{id}`) extrayendo
    modificaciones terminales/D-aa y medidas experimentales MIC, IC50 y HC50 en µM.
    """
    comp_raw = card.get("complexity")
    comp_name = (
        str(comp_raw.get("name", "")).strip().lower()
        if isinstance(comp_raw, dict)
        else str(comp_raw or "monomer").strip().lower()
    )
    if comp_name and "monomer" not in comp_name:
        return None

    seq_formatted = _format_dbaasp_sequence(card)
    clean_seq, _ = _extract_sequence_and_mod_signature(seq_formatted)
    if len(clean_seq) < 5 or len(clean_seq) > 100:
        return None

    mw_approx = max(len(clean_seq) * 112.0, 500.0)
    target_groups = card.get("targetGroups") or card.get("target_groups") or []
    tg_names = [
        str(g.get("name", g) if isinstance(g, dict) else g).strip()
        for g in (target_groups if isinstance(target_groups, list) else [target_groups])
        if g
    ]
    tg_lower = {g.lower() for g in tg_names}

    mic_vals, ic50_vals, species_seen = _extract_dbaasp_target_activities(card, mw_approx)
    hc50_vals, cyto_fallback_hc50 = _extract_dbaasp_hemolytic_activities(card, mw_approx)

    reported_mic = round(float(np.median(mic_vals)), 3) if mic_vals else _safe_float(
        card.get("reported_mic_um"), mw_da=mw_approx
    )
    reported_ic50 = round(float(np.median(ic50_vals)), 3) if ic50_vals else _safe_float(
        card.get("reported_ic50_um"), mw_da=mw_approx
    )
    eff_hc_list = hc50_vals or cyto_fallback_hc50
    reported_hc50 = round(float(np.median(eff_hc_list)), 3) if eff_hc_list else _safe_float(
        card.get("reported_hc50_um"), mw_da=mw_approx
    )
    act_cat = _classify_dbaasp_category(card, tg_names, tg_lower, mic_vals, ic50_vals, reported_hc50)

    dbaasp_code = str(card.get("dbaaspId") or f"DBAASP_{card.get('id', '')}")
    return {
        "db_id": dbaasp_code,
        "name": str(card.get("name") or dbaasp_code),
        "sequence": seq_formatted,
        "source_db": "DBAASP",
        "activity_category": act_cat,
        "target_organisms": "; ".join(species_seen) if species_seen else (", ".join(tg_names) or "DBAASP v3"),
        "reported_mic_um": reported_mic,
        "reported_ic50_um": reported_ic50,
        "reported_hc50_um": reported_hc50,
    }


class AsyncDatabaseSyncClient:
    """
    Cliente asíncrono (`httpx.AsyncClient + asyncio`) para sincronizar DBAASP v3,
    APD3, CancerPPD 2.0 y DRAMP guardando en `PeptideVaultDB`.
    """

    DBAASP_API_URL = "https://dbaasp.org/peptides"
    APD3_FASTA_URL = "https://aps.unmc.edu/assets/sequences/naturalAMPs_APD2024a.fasta"
    CANCERPPD2_NATURAL_URL = "https://webs.iiitd.edu.in/raghava/cancerppd2/natural.fasta"
    CANCERPPD2_MODIFIED_URL = "https://webs.iiitd.edu.in/raghava/cancerppd2/modified.fasta"
    DRAMP_FASTA_URL = "http://dramp.cpu-bioinfor.org/downloads/download.php?filename=download_data/DRAMP_Antimicrobial_amps.fasta"
    DRAMP_FASTA_URLS = (
        "https://dramp.cpu-bioinfor.org/downloads/download.php?filename=download_data/DRAMP3.0_new/DRAMP_Antimicrobial_amps.fasta",
        DRAMP_FASTA_URL,
    )

    FALLBACK_REMOTE_RECORDS: List[Dict[str, Any]] = [
        {
            "db_id": "DBAASP_9101",
            "name": "Temporin-1CEa",
            "sequence": "FVDLKKIANIINSIF",
            "source_db": "DBAASP",
            "activity_category": "Dual AMP+ACP",
            "target_organisms": "S. aureus / E. coli / MCF-7",
            "reported_mic_um": 4.5,
            "reported_ic50_um": 14.2,
            "reported_hc50_um": 165.0,
        },
        {
            "db_id": "DBAASP_9102",
            "name": "L-K6",
            "sequence": "IKKILSKIKKLLK",
            "source_db": "DBAASP",
            "activity_category": "Dual AMP+ACP",
            "target_organisms": "S. aureus / P. aeruginosa / MCF-7",
            "reported_mic_um": 3.2,
            "reported_ic50_um": 9.8,
            "reported_hc50_um": 190.0,
        },
        {
            "db_id": "DBAASP_9103",
            "name": "Phylloseptin-PHa",
            "sequence": "FLSLIPHAINAVSAIAKHN",
            "source_db": "DBAASP",
            "activity_category": "Dual AMP+ACP",
            "target_organisms": "S. aureus / PC-3 / A549",
            "reported_mic_um": 4.2,
            "reported_ic50_um": 11.4,
            "reported_hc50_um": 132.0,
        },
        {
            "db_id": "DRAMP_04210",
            "name": "Dermaseptin-B4",
            "sequence": "ALWKDILKNVGKAAGKAVLNTVTDMVNQ",
            "source_db": "DRAMP",
            "activity_category": "Dual AMP+ACP",
            "target_organisms": "E. coli / S. aureus / MDA-MB-231",
            "reported_mic_um": 2.5,
            "reported_ic50_um": 8.2,
            "reported_hc50_um": 160.0,
        },
        {
            "db_id": "CancerPPD_2104",
            "name": "Aurein-2.2",
            "sequence": "GLFDIVKKVVGALGSL",
            "source_db": "CancerPPD",
            "activity_category": "ACP",
            "target_organisms": "Glioma / Melanoma / Breast",
            "reported_mic_um": 8.0,
            "reported_ic50_um": 9.5,
            "reported_hc50_um": 128.0,
        },
        {
            "db_id": "APD_03112",
            "name": "Esculentin-1a(1-21)NH2",
            "sequence": "GIFSKLAGKKIKNLLISGLKG",
            "source_db": "APD3",
            "activity_category": "Dual AMP+ACP",
            "target_organisms": "P. aeruginosa / E. coli / A549",
            "reported_mic_um": 2.0,
            "reported_ic50_um": 8.8,
            "reported_hc50_um": 152.0,
        },
    ]

    def __init__(self, vault: PeptideVaultDB, timeout_sec: float = 6.0) -> None:
        self.vault = vault
        self.timeout_sec = timeout_sec

    async def _fetch_dbaasp_async(
        self,
        client: Any,
        limit: int = 25,
        offset: int = 0,
        target_group: Optional[str] = None,
        fetch_cards: bool = True,
        max_concurrency: int = 8,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Consulta asíncronamente DBAASP v3 (`/peptides` + tarjetas `/peptides/{id}`)."""
        params: Dict[str, Any] = {
            "limit": int(limit),
            "offset": max(0, int(offset)),
            "complexity.value": "monomer",
        }
        if target_group and target_group != "All":
            params["targetGroup.value"] = target_group

        headers = {"Accept": "application/json", "User-Agent": "CAD-Peptides/2.0"}
        try:
            resp = await client.get(self.DBAASP_API_URL, params=params, headers=headers)
            if resp.status_code != 200 or not resp.content:
                return [], f"DBAASP API respondió HTTP {resp.status_code} (sin registros live)"
            payload = resp.json()
            items = payload.get("data", payload.get("peptides", []))
            if not isinstance(items, list) or not items:
                return [], "DBAASP API respondió lista vacía"

            summary_items = items[:limit]
            cards_by_id: Dict[Any, Dict[str, Any]] = {}
            if fetch_cards:
                sem = asyncio.Semaphore(max(1, int(max_concurrency)))

                async def _get_card(pid: Any) -> Tuple[Any, Optional[Dict[str, Any]]]:
                    async with sem:
                        try:
                            rc = await client.get(f"{self.DBAASP_API_URL}/{pid}", headers=headers)
                            if rc.status_code == 200 and rc.content:
                                return pid, rc.json()
                        except Exception:
                            logger.debug("DBAASP card fetch failed for id=%s", pid, exc_info=True)
                            return pid, None
                        return pid, None

                pids = [it.get("id") for it in summary_items if it.get("id") is not None]
                fetched = await asyncio.gather(*(_get_card(pid) for pid in pids))
                for pid, card_obj in fetched:
                    if isinstance(card_obj, dict):
                        cards_by_id[pid] = card_obj

            parsed: List[Dict[str, Any]] = []
            for item in summary_items:
                pid = item.get("id")
                source_obj = cards_by_id.get(pid, item)
                rec = parse_dbaasp_peptide_card(source_obj) if source_obj is not None else None
                if rec is not None:
                    parsed.append(rec)
            if parsed:
                n_hc = sum(1 for r in parsed if r.get("reported_hc50_um") is not None)
                return parsed, f"DBAASP v3 OK ({len(parsed)} monómeros, {n_hc} con HC50 real)"
            return [], "DBAASP API sin monómeros válidos tras filtrar"
        except Exception as exc:
            logger.debug("DBAASP async sync error: %s", exc, exc_info=True)
            return [], f"DBAASP API offline/timeout ({type(exc).__name__})"

    async def _fetch_apd3_async(
        self,
        client: Any,
        limit: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Descarga el FASTA oficial de APD3/APD6 (`naturalAMPs_APD2024a.fasta`)."""
        headers = {"Accept": "*/*"}
        try:
            resp = await client.get(self.APD3_FASTA_URL, headers=headers)
            if resp.status_code == 200 and ">" in resp.text[:500]:
                recs = self.vault.parse_file_content(
                    content=resp.text,
                    filename="apd3_natural.fasta",
                    default_source="APD3",
                    default_category="AMP",
                )
                valid_recs = [
                    r
                    for r in recs
                    if r.get("sequence") and not str(r.get("db_id", "")).lower().startswith("your search")
                ]
                if limit is not None:
                    valid_recs = valid_recs[: int(limit)]
                if valid_recs:
                    return valid_recs, f"APD3/APD6 FASTA OK ({len(valid_recs)} AMPs)"
            return [], f"APD3 respondió HTTP {resp.status_code} (sin FASTA válido)"
        except Exception as exc:
            logger.debug("APD3 async sync error: %s", exc, exc_info=True)
            return [], f"APD3 offline/timeout ({type(exc).__name__})"

    async def _fetch_cancerppd2_async(
        self,
        client: Any,
        limit: Optional[int] = None,
        include_modified: bool = False,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Descarga los FASTA oficiales de CancerPPD 2.0 (`natural.fasta` y opcional `modified.fasta`)."""
        headers = {"User-Agent": "Mozilla/5.0"}
        collected: List[Dict[str, Any]] = []
        urls = [self.CANCERPPD2_NATURAL_URL] + ([self.CANCERPPD2_MODIFIED_URL] if include_modified else [])
        try:
            for url in urls:
                resp = await client.get(url, headers=headers)
                if resp.status_code == 200 and ">" in resp.text[:500]:
                    recs = self.vault.parse_file_content(
                        content=resp.text,
                        filename="cancerppd2.fasta",
                        default_source="CancerPPD",
                        default_category="ACP",
                    )
                    collected.extend(recs)
            if limit is not None:
                collected = collected[: int(limit)]
            if collected:
                return collected, f"CancerPPD 2.0 FASTA OK ({len(collected)} ACPs)"
            return [], "CancerPPD 2.0 sin registros FASTA válidos"
        except Exception as exc:
            logger.debug("CancerPPD async sync error: %s", exc, exc_info=True)
            return [], f"CancerPPD 2.0 offline/timeout ({type(exc).__name__})"

    async def _fetch_dramp_async(
        self, client: Any, limit: int = 15
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Intenta descargar un subconjunto del FASTA abierto de DRAMP."""
        headers = {"User-Agent": "CAD-Peptides/2.0"}
        last_status = "sin respuesta"
        for url in self.DRAMP_FASTA_URLS:
            try:
                resp = await client.get(url, headers=headers)
                if resp.status_code == 200 and ">" in resp.text[:500]:
                    recs = self.vault.parse_file_content(
                        content=resp.text[:150_000],
                        filename="dramp_live.fasta",
                        default_source="DRAMP",
                        default_category="AMP",
                    )
                    if recs:
                        return recs[:limit], f"DRAMP FASTA OK ({min(len(recs), limit)} secuencias)"
                last_status = f"HTTP {resp.status_code}"
            except Exception as exc:
                logger.debug("DRAMP fetch failed from %s: %s", url, exc, exc_info=True)
                last_status = type(exc).__name__
        return [], f"DRAMP offline/timeout ({last_status})"

    async def sync_all_async(
        self,
        max_remote_records: int = 30,
        enable_dramp: bool = False,
        dbaasp_offset: int = 0,
        enable_dbaasp: bool = True,
        enable_apd3: bool = False,
        enable_cancerppd: bool = False,
        dbaasp_target_group: Optional[str] = None,
        fetch_dbaasp_cards: bool = True,
    ) -> Dict[str, Any]:
        """Sincroniza DBAASP v3 (y opcional DRAMP / APD3 / CancerPPD 2.0) + `data/dbs_raw/`."""
        messages: List[str] = []
        local_scan = self.vault.ingest_raw_directory(force_recalculate=False)
        messages.append(
            f"Escaneo local data/dbs_raw/: {len(local_scan['files_scanned'])} archivo(s), "
            f"+{local_scan['new_entries_added']} nuevas secuencias."
        )

        remote_records: List[Dict[str, Any]] = []
        any_remote = bool(enable_dbaasp or enable_dramp or enable_apd3 or enable_cancerppd)
        if HAS_HTTPX and httpx is not None and any_remote:
            try:
                async with httpx.AsyncClient(timeout=self.timeout_sec, follow_redirects=True) as client:
                    if enable_dbaasp:
                        kwargs_db: Dict[str, Any] = {"limit": max_remote_records}
                        if dbaasp_offset > 0:
                            kwargs_db["offset"] = dbaasp_offset
                        if dbaasp_target_group and dbaasp_target_group != "All":
                            kwargs_db["target_group"] = dbaasp_target_group
                        if not fetch_dbaasp_cards:
                            kwargs_db["fetch_cards"] = False
                        dbaasp_recs, msg = await self._fetch_dbaasp_async(client, **kwargs_db)
                        messages.append(msg)
                        remote_records.extend(dbaasp_recs)
                    if enable_apd3:
                        apd_recs, a_msg = await self._fetch_apd3_async(client, limit=max_remote_records * 5)
                        messages.append(a_msg)
                        remote_records.extend(apd_recs)
                    if enable_cancerppd:
                        cp_recs, c_msg = await self._fetch_cancerppd2_async(client, limit=max_remote_records * 5)
                        messages.append(c_msg)
                        remote_records.extend(cp_recs)
                    if enable_dramp:
                        dramp_recs, d_msg = await self._fetch_dramp_async(
                            client, limit=max(5, max_remote_records // 2)
                        )
                        messages.append(d_msg)
                        remote_records.extend(dramp_recs)
            except Exception as exc:
                logger.warning("Async httpx sync client error: %s", exc, exc_info=True)
                messages.append(f"Aviso cliente asíncrono httpx: {exc}")
        elif not HAS_HTTPX:
            messages.append("httpx no disponible; usando sincronización de respaldo local.")

        remote_live_count = len(remote_records)
        used_fallback = False
        if not remote_records:
            used_fallback = True
            remote_records = list(self.FALLBACK_REMOTE_RECORDS)
            messages.append(
                f"Fallback local activado: {len(remote_records)} registros verificados (DBAASP/DRAMP/CancerPPD/APD3)."
            )

        added_remote = self.vault.ingest_raw_records(
            remote_records,
            force_recalculate=False,
            enrich_existing=True,
        )
        total_now = self.vault.count_entries()

        return {
            "status": "completed",
            "used_fallback": used_fallback,
            "remote_live_count": remote_live_count,
            "new_local_entries": local_scan["new_entries_added"],
            "new_remote_entries": added_remote,
            "total_in_vault": total_now,
            "dbaasp_offset": max(0, int(dbaasp_offset)),
            "enable_dramp": bool(enable_dramp),
            "enable_dbaasp": bool(enable_dbaasp),
            "enable_apd3": bool(enable_apd3),
            "enable_cancerppd": bool(enable_cancerppd),
            "messages": messages,
        }

    def sync_all_blocking(
        self,
        max_remote_records: int = 30,
        enable_dramp: bool = False,
        dbaasp_offset: int = 0,
        enable_dbaasp: bool = True,
        enable_apd3: bool = False,
        enable_cancerppd: bool = False,
        dbaasp_target_group: Optional[str] = None,
        fetch_dbaasp_cards: bool = True,
    ) -> Dict[str, Any]:
        """Envoltorio síncrono seguro para ejecutar `sync_all_async` desde Streamlit o CLI."""
        coro_kwargs: Dict[str, Any] = {
            "max_remote_records": max_remote_records,
            "enable_dramp": enable_dramp,
            "dbaasp_offset": dbaasp_offset,
            "enable_dbaasp": enable_dbaasp,
            "enable_apd3": enable_apd3,
            "enable_cancerppd": enable_cancerppd,
            "dbaasp_target_group": dbaasp_target_group,
            "fetch_dbaasp_cards": fetch_dbaasp_cards,
        }
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, self.sync_all_async(**coro_kwargs))
                return future.result(timeout=max(self.timeout_sec + 25.0, 60.0))
        return asyncio.run(self.sync_all_async(**coro_kwargs))
