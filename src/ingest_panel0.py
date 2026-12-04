"""
Panel 0: Ingesta, Traductor de Modificaciones y Ajuste de Longitud (src/ingest_panel0.py).

Implementa:
- Carga del diccionario configurable en data/monomers/custom_monomers.json con pathlib.Path.
- Ingesta individual o por lotes en formatos FASTA, Sintaxis Modificada (Ac-, -NH2, [Orn], [dK], etc.),
  BILN, HELM o SMILES.
- Cálculo de descriptores atómicos (CalcCrippenDescriptors, CalcTPSA, CalcExactMolWt, CalcFractionCSP3)
  usando RDKit / pyPept sobre el grafo atómico real cuando están disponibles, con respaldo analítico
  aditivo documentado (degradación elegante).
- Escáner de truncamiento racional por ventana deslizante (20-23 aa para poro transmembrana y
  12-18 aa para modelo de alfombra) basado en acoplamiento hidrofóbico de membrana.
- Generador rápido de biblioteca semilla (máximo 5 mutaciones respecto a la secuencia base).
- Controles internos de calibración y verificación del sistema (C0 negativo y C1–C4 viables).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src.descriptors_mod1 import (
    AA_RESIDUE_MASS,
    STANDARD_AAS,
    WATER_MASS,
    compute_descriptors,
    compute_helical_vector,
    enrich_peptide_record,
)
from src.models import (
    ChemicalModInfo,
    FunctionalPrediction,
    PeptideRecord,
    TruncationCandidate,
)

# Degradación elegante para RDKit y pyPept
try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors

    HAS_RDKIT = True
except ImportError:
    Chem = None  # type: ignore
    Descriptors = None  # type: ignore
    rdMolDescriptors = None  # type: ignore
    HAS_RDKIT = False

try:
    import pyPept  # type: ignore

    HAS_PYPEPT = True
except ImportError:
    pyPept = None
    HAS_PYPEPT = False


PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_MONOMER_PATH: Path = PROJECT_ROOT / "data" / "monomers" / "custom_monomers.json"

# SMILES de residuos alfa-aminoacídicos canónicos para ensamblaje peptídico lineal N -> C
CANONICAL_AA_RESIDUE_SMILES: Dict[str, str] = {
    "G": "NCC(=O)",
    "A": "N[C@@H](C)C(=O)",
    "V": "N[C@@H](C(C)C)C(=O)",
    "L": "N[C@@H](CC(C)C)C(=O)",
    "I": "N[C@@H]([C@H](C)CC)C(=O)",
    "F": "N[C@@H](Cc1ccccc1)C(=O)",
    "W": "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)",
    "Y": "N[C@@H](Cc1ccc(O)cc1)C(=O)",
    "S": "N[C@@H](CO)C(=O)",
    "T": "N[C@@H]([C@H](O)C)C(=O)",
    "C": "N[C@@H](CS)C(=O)",
    "M": "N[C@@H](CCSC)C(=O)",
    "P": "N1[C@@H](CCC1)C(=O)",
    "N": "N[C@@H](CC(=O)N)C(=O)",
    "Q": "N[C@@H](CCC(=O)N)C(=O)",
    "D": "N[C@@H](CC(=O)O)C(=O)",
    "E": "N[C@@H](CCC(=O)O)C(=O)",
    "K": "N[C@@H](CCCCN)C(=O)",
    "R": "N[C@@H](CCCNC(=N)N)C(=O)",
    "H": "N[C@@H](Cc1c[nH]cn1)C(=O)",
}

# Contribuciones empíricas Wildman-Crippen (LogP, MR) y TPSA por residuo (fallback cuando RDKit no está instalado)
_EMPIRICAL_CRIPPEN_TPSA: Dict[str, Tuple[float, float, float, float]] = {
    # aa: (LogP_contrib, MR_contrib, TPSA_contrib, sp3_frac)
    "G": (-0.65, 12.8, 29.1, 0.50),
    "A": (-0.30, 17.4, 29.1, 0.67),
    "V": (0.48, 26.6, 29.1, 0.80),
    "L": (0.87, 31.2, 29.1, 0.83),
    "I": (0.87, 31.2, 29.1, 0.83),
    "F": (1.18, 42.2, 29.1, 0.22),
    "W": (1.35, 53.6, 44.9, 0.18),
    "Y": (0.89, 43.9, 49.3, 0.22),
    "S": (-0.95, 19.0, 49.3, 0.67),
    "T": (-0.56, 23.6, 49.3, 0.75),
    "C": (0.12, 25.1, 29.1, 0.67),
    "M": (0.42, 34.1, 29.1, 0.80),
    "P": (0.15, 24.5, 20.3, 0.80),
    "N": (-1.28, 25.2, 72.2, 0.50),
    "Q": (-0.98, 29.8, 72.2, 0.60),
    "D": (-1.15, 23.4, 66.4, 0.50),
    "E": (-0.82, 28.0, 66.4, 0.60),
    "K": (-0.92, 34.6, 55.1, 0.83),
    "R": (-1.45, 41.2, 91.0, 0.67),
    "H": (-0.65, 34.8, 57.8, 0.33),
}


# SMILES de residuos no naturales en bloque lineal N -> C para ensamblaje peptídico real con RDKit
NON_NATURAL_RESIDUE_SMILES: Dict[str, str] = {
    "Orn": "N[C@@H](CCCN)C(=O)",
    "Dab": "N[C@@H](CCN)C(=O)",
    "Dap": "N[C@@H](CN)C(=O)",
    "Aib": "NC(C)(C)C(=O)",
    "Nle": "N[C@@H](CCCC)C(=O)",
    "Nva": "N[C@@H](CCC)C(=O)",
    "Cha": "N[C@@H](CC1CCCCC1)C(=O)",
    "Cit": "N[C@@H](CCCNC(=O)N)C(=O)",
    "Hyp": "N1[C@@H](C[C@H](O)C1)C(=O)",
}


def _invert_d_enantiomer_smiles(canonical_aa: str) -> str:
    """Genera el bloque SMILES de un D-aminoácido invirtiendo el centro quiral alfa."""
    base = CANONICAL_AA_RESIDUE_SMILES.get(canonical_aa, "NCC(=O)")
    if canonical_aa == "G":
        return base
    # Solo invertir la primera aparición (carbono alfa) manteniendo quiralidad de cadena lateral (I/T)
    if "[C@@H]" in base:
        return base.replace("[C@@H]", "[C@H]", 1)
    if "[C@H]" in base:
        return base.replace("[C@H]", "[C@@H]", 1)
    return base


def compute_modification_signature(
    n_term_mod: Optional[str] = None,
    c_term_mod: Optional[str] = None,
    non_natural_positions: Optional[Dict[int, str]] = None,
) -> str:
    """Construye una firma canónica determinista para modificaciones terminales y NNAAs."""
    parts: List[str] = []
    if n_term_mod:
        parts.append(f"N:{n_term_mod}")
    if non_natural_positions:
        for pos in sorted(non_natural_positions):
            parts.append(f"{pos}:{non_natural_positions[pos]}")
    if c_term_mod:
        parts.append(f"C:{c_term_mod}")
    return "|".join(parts) if parts else "CANONICAL"


def format_modified_sequence(
    canonical_sequence: str,
    n_term_mod: Optional[str] = None,
    c_term_mod: Optional[str] = None,
    non_natural_positions: Optional[Dict[int, str]] = None,
) -> str:
    """Formatea una secuencia en sintaxis abreviada preservando extremos y NNAAs/D-aa."""
    nnaas = non_natural_positions or {}
    tokens = [
        f"[{nnaas[i + 1]}]" if (i + 1) in nnaas else aa
        for i, aa in enumerate(canonical_sequence)
    ]
    body = "".join(tokens)
    if n_term_mod:
        body = f"{n_term_mod}-{body}"
    if c_term_mod:
        body = f"{body}-{c_term_mod}"
    return body


def load_monomer_dictionary(custom_path: Optional[Path] = None) -> Dict[str, dict]:
    """Carga el diccionario de modificaciones y monómeros no naturales usando pathlib.Path."""
    path = Path(custom_path) if custom_path else DEFAULT_MONOMER_PATH
    if not path.exists():
        return {"terminal_modifications": {"n_term": {}, "c_term": {}}, "non_natural_monomers": {}}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def build_peptide_smiles(
    canonical_sequence: str,
    n_term_mod: Optional[str] = None,
    c_term_mod: Optional[str] = None,
    non_natural_positions: Optional[Dict[int, str]] = None,
    monomer_dict: Optional[Dict[str, dict]] = None,
) -> str:
    """Construye una cadena SMILES lineal real del péptido (extremos + NNAAs + D-aminoácidos)."""
    if not canonical_sequence:
        return ""
    m_dict = monomer_dict or load_monomer_dictionary()
    n_defs = m_dict.get("terminal_modifications", {}).get("n_term", {})
    c_defs = m_dict.get("terminal_modifications", {}).get("c_term", {})
    nnaas = non_natural_positions or {}

    prefix = n_defs.get(n_term_mod, {}).get("smiles_prefix", "") if n_term_mod else ""
    suffix = c_defs.get(c_term_mod, {}).get("smiles_suffix", "O") if c_term_mod else "O"

    blocks: List[str] = []
    for idx_0, aa in enumerate(canonical_sequence):
        pos_1 = idx_0 + 1
        mod_code = nnaas.get(pos_1)
        if mod_code:
            if mod_code in NON_NATURAL_RESIDUE_SMILES:
                blocks.append(NON_NATURAL_RESIDUE_SMILES[mod_code])
            elif mod_code.startswith("d") and len(mod_code) == 2 and mod_code[1].upper() in STANDARD_AAS:
                blocks.append(_invert_d_enantiomer_smiles(mod_code[1].upper()))
            else:
                blocks.append(CANONICAL_AA_RESIDUE_SMILES.get(aa, "NCC(=O)"))
        else:
            blocks.append(CANONICAL_AA_RESIDUE_SMILES.get(aa, "NCC(=O)"))

    return f"{prefix}{''.join(blocks)}{suffix}"


def compute_atomic_descriptors(
    chem_info: ChemicalModInfo,
    canonical_sequence: str,
    monomer_dict: Optional[Dict[str, dict]] = None,
) -> ChemicalModInfo:
    """
    Calcula descriptores atómicos sobre el grafo molecular (RDKit CalcCrippenDescriptors,
    CalcTPSA, CalcExactMolWt, CalcFractionCSP3) o aplica el estimador aditivo por monómero
    cuando RDKit no está instalado.
    """
    m_dict = monomer_dict or load_monomer_dictionary()
    if not chem_info.smiles:
        chem_info.smiles = build_peptide_smiles(
            canonical_sequence,
            n_term_mod=chem_info.n_term_mod,
            c_term_mod=chem_info.c_term_mod,
            non_natural_positions=chem_info.non_natural_positions,
            monomer_dict=m_dict,
        )

    if HAS_RDKIT and Chem is not None and chem_info.smiles:
        try:
            mol = Chem.MolFromSmiles(chem_info.smiles)
            if mol is not None:
                chem_info.rdkit_available = True
                chem_info.exact_mw_atomic = float(Descriptors.ExactMolWt(mol))
                logp, mr = rdMolDescriptors.CalcCrippenDescriptors(mol)
                chem_info.crippen_logp = float(logp)
                chem_info.crippen_mr = float(mr)
                chem_info.tpsa = float(rdMolDescriptors.CalcTPSA(mol))
                chem_info.fraction_csp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
                return chem_info
        except Exception:
            pass

    # Respaldo analítico aditivo por monómero (degradación elegante sin colapsar la UI)
    chem_info.rdkit_available = False
    length = max(len(canonical_sequence), 1)
    logp_sum, mr_sum, tpsa_sum, csp3_sum = 0.0, 0.0, 26.0, 0.0
    mw_val = sum(AA_RESIDUE_MASS.get(aa, 110.0) for aa in canonical_sequence) + WATER_MASS

    for aa in canonical_sequence:
        lp, mr, tp, sp3 = _EMPIRICAL_CRIPPEN_TPSA.get(aa, (0.0, 25.0, 29.1, 0.5))
        logp_sum += lp
        mr_sum += mr
        tpsa_sum += tp
        csp3_sum += sp3

    term_defs = m_dict.get("terminal_modifications", {})
    nnaa_defs = m_dict.get("non_natural_monomers", {})

    if chem_info.n_term_mod in term_defs.get("n_term", {}):
        mw_val += float(term_defs["n_term"][chem_info.n_term_mod].get("delta_mw", 0.0))
        n_logp_map = {"Ac": 0.45, "For": 0.15, "Myr": 5.20}
        logp_sum += n_logp_map.get(chem_info.n_term_mod, 0.30)
    if chem_info.c_term_mod in term_defs.get("c_term", {}):
        mw_val += float(term_defs["c_term"][chem_info.c_term_mod].get("delta_mw", 0.0))
        c_logp_map = {"NH2": 0.25, "OMe": 0.55}
        logp_sum += c_logp_map.get(chem_info.c_term_mod, 0.25)
        tpsa_sum += 5.8 if chem_info.c_term_mod == "NH2" else -11.0
    for _, mod_code in chem_info.non_natural_positions.items():
        if mod_code in nnaa_defs:
            mw_val += float(nnaa_defs[mod_code].get("delta_mw_vs_canonical", 0.0))
            can_ref = nnaa_defs[mod_code].get("canonical_aa", "A")
            delta_h = float(nnaa_defs[mod_code].get("eisenberg_hydrophobicity", 0.0))
            # Ajuste aproximado de LogP proporcional a cambio en cadena lateral
            if mod_code in {"Orn", "Dab", "Dap"}:
                logp_sum += -0.35 * ({"Orn": 1, "Dab": 2, "Dap": 3}[mod_code])
            elif mod_code == "Cha":
                logp_sum += 0.55
            elif mod_code == "Aib":
                logp_sum += 0.35
            elif mod_code == "Hyp":
                logp_sum -= 0.75
                tpsa_sum += 20.2
            elif mod_code == "Cit":
                tpsa_sum += 12.0
            _ = (can_ref, delta_h)

    chem_info.exact_mw_atomic = float(mw_val)
    chem_info.crippen_logp = float(logp_sum)
    chem_info.crippen_mr = float(mr_sum)
    chem_info.tpsa = float(tpsa_sum)
    chem_info.fraction_csp3 = float(csp3_sum / length)
    return chem_info


def parse_modified_sequence_string(
    raw_seq: str,
    input_format: str = "AUTO",
    monomer_dict: Optional[Dict[str, dict]] = None,
) -> Tuple[str, ChemicalModInfo]:
    """
    Traduce una cadena peptídica en formato FASTA, Sintaxis Abreviada Modificada
    (ej. 'Ac-GFLK[Orn]IKHVGKAVGKAALKAVKK-NH2'), BILN ('ac-G-F-L-K-Orn-...-nh2'),
    HELM ('PEPTIDE1{...}$$$$') o SMILES hacia su esqueleto alfa-aminoacídico canónico
    y su objeto ChemicalModInfo.
    """
    m_dict = monomer_dict or load_monomer_dictionary()
    n_defs = m_dict.get("terminal_modifications", {}).get("n_term", {})
    c_defs = m_dict.get("terminal_modifications", {}).get("c_term", {})
    nnaa_defs = m_dict.get("non_natural_monomers", {})

    text = raw_seq.strip()
    fmt = input_format.upper()

    if fmt == "AUTO":
        has_term_cap = bool(
            re.match(r"^\[?(Ac|For|Myr)\]?\s*-", text, flags=re.IGNORECASE)
            or re.search(r"-\s*\[?(NH2|OMe|am|amide)\]?$", text, flags=re.IGNORECASE)
        )
        has_smiles_syntax = any(sym in text for sym in ("=", "(", ")", "#", "@"))
        if text.upper().startswith("PEPTIDE") and "{" in text:
            fmt = "HELM"
        elif has_smiles_syntax and not has_term_cap and not ("[" in text and "]" in text and "-" in text):
            fmt = "SMILES"
        elif text.count("-") >= 3 and "[" not in text:
            fmt = "BILN"
        elif "[" in text or "-" in text:
            fmt = "MOD_INLINE"
        else:
            fmt = "FASTA"

    chem_info = ChemicalModInfo(raw_input=text, input_format=fmt)

    # Caso especial: SMILES directo — NUNCA fabricar una secuencia canónica ficticia
    if fmt == "SMILES":
        chem_info.smiles = text
        chem_info.is_smiles_only = True
        chem_info.modification_signature = f"SMILES:{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}"
        if HAS_RDKIT and Chem is not None:
            mol = Chem.MolFromSmiles(text)
            if mol is None:
                raise ValueError(f"SMILES inválido o no parseable por RDKit: '{text[:80]}'")
            chem_info.rdkit_available = True
            chem_info.exact_mw_atomic = float(Descriptors.ExactMolWt(mol))
            logp, mr = rdMolDescriptors.CalcCrippenDescriptors(mol)
            chem_info.crippen_logp = float(logp)
            chem_info.crippen_mr = float(mr)
            chem_info.tpsa = float(rdMolDescriptors.CalcTPSA(mol))
            chem_info.fraction_csp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
        else:
            # Sin RDKit no se pueden inferir descriptores atómicos fiables desde un SMILES arbitrario
            chem_info.rdkit_available = False
            chem_info.exact_mw_atomic = 0.0
        chem_info.residue_tokens = []
        chem_info.biln = ""
        return "", chem_info

    # Extraer interior si es HELM: PEPTIDE1{[Ac].G.F.L.[Orn].[NH2]}$$$$
    working = text
    if fmt == "HELM":
        match = re.search(r"\{([^}]+)\}", working)
        if match:
            helm_body = match.group(1)
            working = helm_body.replace(".", "-")

    # Detectar modificaciones N-terminales (Ac-, For-, Myr-) y C-terminales (-NH2, -OMe, -am)
    for n_key in n_defs:
        if re.match(rf"^\[?{re.escape(n_key)}\]?\s*-", working, flags=re.IGNORECASE):
            chem_info.n_term_mod = n_key
            working = re.sub(rf"^\[?{re.escape(n_key)}\]?\s*-\s*", "", working, flags=re.IGNORECASE)
            break

    if re.search(r"-\s*\[?(NH2|am|amide)\]?$", working, flags=re.IGNORECASE):
        chem_info.c_term_mod = "NH2"
        working = re.sub(r"\s*-\s*\[?(NH2|am|amide)\]?$", "", working, flags=re.IGNORECASE)
    else:
        for c_key in c_defs:
            if re.search(rf"-\s*\[?{re.escape(c_key)}\]?$", working, flags=re.IGNORECASE):
                chem_info.c_term_mod = c_key
                working = re.sub(rf"\s*-\s*\[?{re.escape(c_key)}\]?$", "", working, flags=re.IGNORECASE)
                break

    # Tokenizar residuos (separados por guiones en BILN/HELM o con corchetes [Orn]/[dK] en MOD_INLINE)
    raw_tokens: List[str] = []
    if fmt in {"BILN", "HELM"} or (working.count("-") >= 2 and "[" not in working):
        parts = [p.strip("[] ") for p in working.split("-") if p.strip("[] ")]
        raw_tokens = parts
    else:
        # Escaneo posicional reconociendo bloques [Token] o letras individuales
        pattern = re.compile(r"\[([^\]]+)\]|([A-Za-z])")
        for m in pattern.finditer(working):
            bracket_tok, letter_tok = m.group(1), m.group(2)
            if bracket_tok:
                raw_tokens.append(bracket_tok.strip())
            elif letter_tok:
                raw_tokens.append(letter_tok.upper())

    canonical_chars: List[str] = []
    display_tokens: List[str] = []
    for tok in raw_tokens:
        # Buscar coincidencia exacta o case-insensitive en non_natural_monomers
        matched_nnaa = None
        for k_nnaa in nnaa_defs:
            if k_nnaa.lower() == tok.lower():
                matched_nnaa = k_nnaa
                break

        if matched_nnaa is not None:
            pos_1 = len(canonical_chars) + 1
            can_aa = nnaa_defs[matched_nnaa].get("canonical_aa", "A")
            canonical_chars.append(can_aa)
            display_tokens.append(f"[{matched_nnaa}]")
            chem_info.non_natural_positions[pos_1] = matched_nnaa
        elif len(tok) == 2 and tok[0].lower() == "d" and tok[1].upper() in STANDARD_AAS:
            pos_1 = len(canonical_chars) + 1
            can_aa = tok[1].upper()
            d_key = f"d{can_aa}"
            canonical_chars.append(can_aa)
            display_tokens.append(f"[{d_key}]")
            chem_info.non_natural_positions[pos_1] = d_key
        elif tok.upper() in STANDARD_AAS:
            canonical_chars.append(tok.upper())
            display_tokens.append(tok.upper())

    canonical_seq = "".join(canonical_chars)
    chem_info.residue_tokens = display_tokens
    chem_info.modification_signature = compute_modification_signature(
        chem_info.n_term_mod, chem_info.c_term_mod, chem_info.non_natural_positions
    )
    biln_parts = ([chem_info.n_term_mod.lower()] if chem_info.n_term_mod else []) + [
        t.strip("[]") for t in display_tokens
    ] + ([chem_info.c_term_mod.lower()] if chem_info.c_term_mod else [])
    chem_info.biln = "-".join(biln_parts)

    compute_atomic_descriptors(chem_info, canonical_seq, monomer_dict=m_dict)
    return canonical_seq, chem_info


def parse_batch_input(
    raw_text: str,
    input_format: str = "AUTO",
    generation: int = 0,
    origin_module: str = "Panel0_Ingest",
    monomer_dict: Optional[Dict[str, dict]] = None,
    errors_out: Optional[List[str]] = None,
) -> List[PeptideRecord]:
    """
    Procesa texto con una o múltiples secuencias (FASTA multi-entrada o lista de líneas
    con formato 'Nombre: Secuencia' o secuencia directa) y devuelve objetos PeptideRecord
    enriquecidos con todos los descriptores del Módulo 1.
    """
    m_dict = monomer_dict or load_monomer_dictionary()
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return []

    entries: List[Tuple[str, str]] = []
    if any(ln.startswith(">") for ln in lines):
        curr_name = "Peptide_1"
        curr_chunks: List[str] = []
        idx = 1
        for ln in lines:
            if ln.startswith(">"):
                if curr_chunks:
                    entries.append((curr_name, "".join(curr_chunks)))
                    curr_chunks = []
                header = ln[1:].strip()
                curr_name = header.split()[0] if header else f"Peptide_{idx}"
                idx += 1
            else:
                curr_chunks.append(ln)
        if curr_chunks:
            entries.append((curr_name, "".join(curr_chunks)))
    else:
        for i, ln in enumerate(lines, start=1):
            if ":" in ln and not ln.upper().startswith("PEPTIDE"):
                name_part, seq_part = ln.split(":", 1)
                entries.append((name_part.strip(), seq_part.strip()))
            elif "\t" in ln or "," in ln:
                sep = "\t" if "\t" in ln else ","
                parts = [p.strip() for p in ln.split(sep) if p.strip()]
                if len(parts) >= 2:
                    entries.append((parts[0], parts[1]))
                else:
                    entries.append((f"Pep_{i}", parts[0]))
            else:
                entries.append((f"Pep_{i}", ln))

    records: List[PeptideRecord] = []
    for name, raw_seq in entries:
        try:
            canonical_seq, chem_info = parse_modified_sequence_string(
                raw_seq, input_format=input_format, monomer_dict=m_dict
            )
        except ValueError as exc:
            if errors_out is not None:
                errors_out.append(f"{name}: {exc}")
            continue
        if not canonical_seq and not chem_info.is_smiles_only:
            if errors_out is not None:
                errors_out.append(f"{name}: secuencia vacía o sin monómeros reconocidos ('{raw_seq[:30]}').")
            continue
        rec = PeptideRecord(
            id=f"pep_{uuid.uuid4().hex[:8]}",
            name=name,
            raw_sequence=raw_seq.strip(),
            canonical_sequence=canonical_seq,
            parent_id=None,
            generation=generation,
            origin_module=origin_module,
            locked_positions=[],
            chem_info=chem_info,
        )
        if canonical_seq:
            enrich_peptide_record(rec, monomer_dict=m_dict)
        elif chem_info.is_smiles_only:
            rec.descriptors.mw = round(chem_info.exact_mw_atomic, 2)
            rec.notes = "Entrada solo-SMILES (descriptores atómicos RDKit; geometría helicoidal 1D/2D no aplicable)."
        records.append(rec)

    return records


def record_chemical_key(rec: PeptideRecord) -> Tuple[str, str]:
    """Clave canónica deduplicable independiente de notación (FASTA / MOD_INLINE / BILN / SMILES)."""
    if rec.chem_info.is_smiles_only:
        return ("SMILES", rec.chem_info.modification_signature or rec.raw_sequence.strip())
    can_seq = (rec.canonical_sequence or "").strip().upper()
    mod_sig = (rec.chem_info.modification_signature or "CANONICAL").strip()
    return (can_seq, mod_sig)


def deduplicate_records_by_chemistry(
    existing_pool: Sequence[PeptideRecord],
    incoming: Sequence[PeptideRecord],
) -> Tuple[List[PeptideRecord], int]:
    """Filtra registros entrantes que ya existen químicamente en `existing_pool`."""
    seen = {record_chemical_key(r) for r in existing_pool}
    unique_new: List[PeptideRecord] = []
    skipped = 0
    for rec in incoming:
        key = record_chemical_key(rec)
        if key in seen:
            skipped += 1
            continue
        seen.add(key)
        unique_new.append(rec)
    return unique_new, skipped


def sliding_window_truncation(
    record: PeptideRecord,
    mechanism_mode: str = "transmembrane_pore",
    custom_min_len: Optional[int] = None,
    custom_max_len: Optional[int] = None,
    anchor_motifs: Optional[Sequence[str]] = None,
    monomer_dict: Optional[Dict[str, dict]] = None,
) -> List[TruncationCandidate]:
    """
    Escáner de truncamiento racional por ventana deslizante basado en acoplamiento
    hidrofóbico de membrana (hydrophobic matching):
      - 'transmembrane_pore': 20 a 23 aa (óptimo para inserción transmembrana / poro toroidal
        o barril-duela evitando el desajuste hidrofóbico positivo de cadenas largas >= 27 aa).
      - 'carpet_surface': 12 a 18 aa (modelo de alfombra / actividad en superficie).
    Preserva modificaciones no naturales (NNAAs/D-aa) y extremos si la ventana los incluye.
    """
    m_dict = monomer_dict or load_monomer_dictionary()
    seq = record.canonical_sequence
    total_len = len(seq)
    parent_nnaas = record.chem_info.non_natural_positions or {}
    norm_anchors = [m.strip().upper() for m in (anchor_motifs or []) if m and m.strip()]

    if mechanism_mode == "carpet_surface":
        min_l = custom_min_len or 12
        max_l = custom_max_len or 18
        ideal_len = 15.0
    else:
        min_l = custom_min_len or 20
        max_l = custom_max_len or 23
        ideal_len = 22.5

    if total_len < min_l:
        return []

    candidates: List[TruncationCandidate] = []
    for win_len in range(min_l, min(max_l, total_len) + 1):
        for start_0 in range(0, total_len - win_len + 1):
            end_0 = start_0 + win_len
            sub_seq = seq[start_0:end_0]

            # Mapear modificaciones no naturales presentes en esta ventana [start_0+1 .. end_0]
            sub_nnaas: Dict[int, str] = {
                (pos - start_0): mod
                for pos, mod in parent_nnaas.items()
                if (start_0 + 1) <= pos <= end_0
            }
            sub_n_term = record.chem_info.n_term_mod if start_0 == 0 else None
            sub_c_term = record.chem_info.c_term_mod if end_0 == total_len else None
            raw_sub = format_modified_sequence(
                sub_seq, n_term_mod=sub_n_term, c_term_mod=sub_c_term, non_natural_positions=sub_nnaas
            )

            desc = compute_descriptors(
                sub_seq,
                n_term_mod=sub_n_term,
                c_term_mod=sub_c_term,
                non_natural_positions=sub_nnaas,
                monomer_dict=m_dict,
            )
            hel = compute_helical_vector(
                sub_seq,
                angle_step_deg=100.0,
                non_natural_positions=sub_nnaas,
                monomer_dict=m_dict,
            )

            # Evaluar anclajes biofísicos generales (aromáticos N-term y básicos C-term + motivos opcionales del usuario)
            n_flank = sub_seq[:4]
            c_flank = sub_seq[-4:]
            anchor_score = 0.0
            if norm_anchors and any(sub_seq.startswith(m) or m in n_flank for m in norm_anchors):
                anchor_score += 0.30
            if any(aa in n_flank for aa in ("F", "W", "Y")):
                anchor_score += 0.30
            if sum(1 for aa in c_flank if aa in ("K", "R")) >= 2:
                anchor_score += 0.40
            anchor_score = min(1.0, anchor_score)

            # Puntaje compuesto de acoplamiento hidrofóbico de membrana
            len_match = max(0.0, 1.0 - abs(win_len - ideal_len) / 6.0)
            matching_score = (
                0.35 * min(hel.mu_h / 0.80, 1.2)
                + 0.25 * (hel.helix_propensity_pct / 100.0)
                + 0.20 * min(max(desc.net_charge_ph7_4, 0.0) / 7.5, 1.2)
                + 0.10 * len_match
                + 0.10 * anchor_score
            )

            rationale = (
                f"Recorte [{start_0 + 1}..{end_0}] ({win_len} aa): "
                f"μH={hel.mu_h:.2f}, Carga(7.4)={desc.net_charge_ph7_4:+.2f}, "
                f"Hélice={hel.helix_propensity_pct:.1f}%, Anclaje={anchor_score:.2f}"
            )
            candidates.append(
                TruncationCandidate(
                    subsequence=sub_seq,
                    raw_subsequence=raw_sub,
                    start_pos=start_0 + 1,
                    end_pos=end_0,
                    length=win_len,
                    mechanism_mode=mechanism_mode,
                    mu_h=round(hel.mu_h, 3),
                    net_charge_ph7_4=round(desc.net_charge_ph7_4, 2),
                    hydrophobic_ratio=round(desc.hydrophobic_ratio, 2),
                    aliphatic_index=round(desc.aliphatic_index, 2),
                    boman_index=round(desc.boman_index, 2),
                    helix_propensity_pct=round(hel.helix_propensity_pct, 1),
                    flanking_anchor_score=round(anchor_score, 2),
                    membrane_matching_score=round(float(matching_score), 3),
                    rationale=rationale,
                )
            )

    candidates.sort(key=lambda c: c.membrane_matching_score, reverse=True)
    return candidates


def generate_seed_library(
    base_record: PeptideRecord,
    max_mutations: int = 5,
    n_variants: int = 12,
    locked_positions: Optional[Sequence[int]] = None,
    allowed_aas: Sequence[str] = ("K", "R", "A", "L", "V", "I", "F", "W", "H", "G", "S"),
    random_seed: int = 42,
    monomer_dict: Optional[Dict[str, dict]] = None,
) -> List[PeptideRecord]:
    """
    Generador rápido de biblioteca semilla (Panel 0) respetando estrictamente un máximo
    de 5 mutaciones respecto a la secuencia base, las posiciones bloqueadas manualmente
    y las modificaciones químicas (extremos y NNAAs en posiciones no mutadas).
    """
    m_dict = monomer_dict or load_monomer_dictionary()
    max_mut_clamped = max(1, min(int(max_mutations), 5))
    seq_list = list(base_record.canonical_sequence)
    length = len(seq_list)
    base_nnaas = dict(base_record.chem_info.non_natural_positions or {})
    n_term_mod = base_record.chem_info.n_term_mod
    c_term_mod = base_record.chem_info.c_term_mod

    locked = set(locked_positions if locked_positions is not None else base_record.locked_positions)
    mutable_indices = [i for i in range(length) if (i + 1) not in locked]
    if not mutable_indices:
        return []

    rng = random.Random(random_seed)
    seen_raws = {base_record.raw_sequence}
    variants: List[PeptideRecord] = []

    attempts = 0
    while len(variants) < n_variants and attempts < n_variants * 15:
        attempts += 1
        k_mut = rng.randint(1, min(max_mut_clamped, len(mutable_indices)))
        chosen_positions = rng.sample(mutable_indices, k=k_mut)
        mut_chars = list(seq_list)
        mut_nnaas = dict(base_nnaas)
        mut_labels: List[str] = []

        for idx_0 in sorted(chosen_positions):
            orig_aa = mut_chars[idx_0]
            choices = [aa for aa in allowed_aas if aa != orig_aa]
            if not choices:
                continue
            new_aa = rng.choice(choices)
            mut_chars[idx_0] = new_aa
            mut_nnaas.pop(idx_0 + 1, None)
            mut_labels.append(f"{orig_aa}{idx_0 + 1}{new_aa}")

        new_seq = "".join(mut_chars)
        new_raw = format_modified_sequence(
            new_seq, n_term_mod=n_term_mod, c_term_mod=c_term_mod, non_natural_positions=mut_nnaas
        )
        if new_raw in seen_raws or not mut_labels:
            continue
        seen_raws.add(new_raw)

        fmt_in = "MOD_INLINE" if (n_term_mod or c_term_mod or mut_nnaas) else "FASTA"
        _, chem_info = parse_modified_sequence_string(new_raw, input_format=fmt_in, monomer_dict=m_dict)
        var_rec = PeptideRecord(
            id=f"seed_{uuid.uuid4().hex[:8]}",
            name=f"{base_record.name}_S{len(variants) + 1} ({','.join(mut_labels)})",
            raw_sequence=new_raw,
            canonical_sequence=new_seq,
            parent_id=base_record.id,
            generation=base_record.generation + 1,
            origin_module="Panel0_SeedLibrary",
            locked_positions=list(sorted(locked)),
            chem_info=chem_info,
            notes=f"{len(mut_labels)} mutaciones desde {base_record.name}: {', '.join(mut_labels)}",
        )
        enrich_peptide_record(var_rec, monomer_dict=m_dict)
        variants.append(var_rec)

    return variants


def get_reference_control_records(
    monomer_dict: Optional[Dict[str, dict]] = None,
) -> List[PeptideRecord]:
    """
    Devuelve los controles internos de calibración y verificación del sistema:
      - C0 (Control Negativo, 27 aa): control de exclusión (ACP < 2.5, HC50 < 120 µM -> Excluido).
      - C1 (23 aa): control positivo de referencia 1 (viable).
      - C2 (23 aa): control positivo de referencia 2 (viable).
      - C3 (23 aa): control positivo de referencia 3 (viable).
      - C4 (22 aa): control positivo de referencia 4 (viable, alta HC50).
    """
    m_dict = monomer_dict or load_monomer_dictionary()

    controls_spec = [
        {
            "id": "ctrl_c0",
            "name": "C0 (Control Negativo)",
            "seq": "GFLDIVKGVGKVALGAVSKLFGGKAAK",
            "parent_id": None,
            "generation": 0,
            "acp_score": 1.85,
            "hc50_um": 85.4,
            "tox_prob": 0.38,
            "hemo_prob": 0.46,
            "amp_prob": 0.82,
            "passes": False,
            "notes": "Control negativo interno (27 aa). Excluido por Score ACP (1.85 < 2.5) y HC50 (85.4 < 120 µM).",
        },
        {
            "id": "ctrl_c1",
            "name": "C1",
            "seq": "GFLKAIKHVGKAVGKAALKAVKK",
            "parent_id": "ctrl_c0",
            "generation": 1,
            "acp_score": 2.72,
            "hc50_um": 142.5,
            "tox_prob": 0.18,
            "hemo_prob": 0.31,
            "amp_prob": 0.95,
            "passes": True,
            "notes": "Control interno C1 (23 aa). Alta alifaticidad (110.43), carga +7.09, μH 0.76.",
        },
        {
            "id": "ctrl_c2",
            "name": "C2",
            "seq": "GFLKVPKHVGKAVGKAALKAVKK",
            "parent_id": "ctrl_c0",
            "generation": 1,
            "acp_score": 2.68,
            "hc50_um": 158.0,
            "tox_prob": 0.16,
            "hemo_prob": 0.28,
            "amp_prob": 0.93,
            "passes": True,
            "notes": "Control interno C2 (23 aa). Índice alifático 101.74, Boman 0.19, μH 0.76.",
        },
        {
            "id": "ctrl_c3",
            "name": "C3",
            "seq": "GFLKSIKHVGKAVGKAALKAVKK",
            "parent_id": "ctrl_c0",
            "generation": 1,
            "acp_score": 2.75,
            "hc50_um": 164.2,
            "tox_prob": 0.15,
            "hemo_prob": 0.26,
            "amp_prob": 0.94,
            "passes": True,
            "notes": "Control interno C3 (23 aa). Índice alifático 106.09, Boman 0.30, μH 0.76.",
        },
        {
            "id": "ctrl_c4",
            "name": "C4",
            "seq": "GFLKHWKHLGKGLGKALKAFKK",
            "parent_id": "ctrl_c0",
            "generation": 1,
            "acp_score": 2.86,
            "hc50_um": 315.8,
            "tox_prob": 0.11,
            "hemo_prob": 0.14,
            "amp_prob": 0.97,
            "passes": True,
            "notes": "Control interno C4 (22 aa). Menor lipofilicidad (HR 0.36, AI 80.00), Carga +7.18, HC50 = 315.8 µM.",
        },
    ]

    records: List[PeptideRecord] = []
    for item in controls_spec:
        can_seq, chem_info = parse_modified_sequence_string(
            item["seq"], input_format="FASTA", monomer_dict=m_dict
        )
        tox_hemo = float(item["tox_prob"] + item["hemo_prob"])
        si_val = float(item["hc50_um"] / max(5.0, 38.0 - 10.5 * item["acp_score"]))
        d_acp = min(1.0, max(0.01, (item["acp_score"] - 1.5) / 1.5))
        d_hc50 = min(1.0, max(0.01, (item["hc50_um"] - 60.0) / 220.0))
        d_safe = min(1.0, max(0.01, (1.2 - tox_hemo) / 1.0))
        desirability = float((d_acp * d_hc50 * d_safe) ** (1.0 / 3.0))

        rec = PeptideRecord(
            id=item["id"],
            name=item["name"],
            raw_sequence=item["seq"],
            canonical_sequence=can_seq,
            parent_id=item["parent_id"],
            generation=item["generation"],
            origin_module="System_Controls",
            locked_positions=[],
            chem_info=chem_info,
            functional=FunctionalPrediction(
                acp_score=float(item["acp_score"]),
                amp_probability=float(item["amp_prob"]),
                toxicity_prob=float(item["tox_prob"]),
                hemolysis_prob=float(item["hemo_prob"]),
                tox_hemo_sum=tox_hemo,
                hc50_um=float(item["hc50_um"]),
                selectivity_index=si_val,
                desirability_score=desirability,
                passes_exclusion_filters=bool(item["passes"]),
                is_experimental_ref=True,
            ),
            notes=item["notes"],
        )
        enrich_peptide_record(rec, monomer_dict=m_dict, preserve_experimental_functional=True)
        records.append(rec)

    return records


def record_chemical_key(rec: PeptideRecord) -> Tuple[str, str]:
    """Clave canónica deduplicable independiente de notación (FASTA / MOD_INLINE / BILN / SMILES)."""
    if rec.chem_info.is_smiles_only:
        return ("SMILES", rec.chem_info.modification_signature or rec.raw_sequence.strip())
    can_seq = (rec.canonical_sequence or "").strip().upper()
    mod_sig = (rec.chem_info.modification_signature or "CANONICAL").strip()
    return (can_seq, mod_sig)


def deduplicate_records_by_chemistry(
    existing_pool: Sequence[PeptideRecord],
    incoming: Sequence[PeptideRecord],
) -> Tuple[List[PeptideRecord], int]:
    """Filtra registros entrantes que ya existen químicamente en `existing_pool`."""
    seen = {record_chemical_key(r) for r in existing_pool}
    unique_new: List[PeptideRecord] = []
    skipped = 0
    for rec in incoming:
        key = record_chemical_key(rec)
        if key in seen:
            skipped += 1
            continue
        seen.add(key)
        unique_new.append(rec)
    return unique_new, skipped


def verify_system_controls(
    monomer_dict: Optional[Dict[str, dict]] = None,
) -> Dict[str, object]:
    """
    Audita en tiempo real la integridad numérica y de filtrado de los controles
    internos del sistema (C0 negativo y C1–C4 viables) sin exponer secuencias crudas.
    """
    from src.functional_mod2 import apply_viability_filters_to_pool
    from src.models import FilterConfig

    records = get_reference_control_records(monomer_dict=monomer_dict)
    default_cfg = FilterConfig(
        min_acp_score=2.5,
        min_amp_prob=0.75,
        max_tox_hemo_sum=0.7,
        min_hc50_um=120.0,
        targeting_mode="MIXED_DUAL",
    )
    apply_viability_filters_to_pool(records, filter_cfg=default_cfg)

    expected = {
        "C0 (Control Negativo)": {"len": 27, "passes": False},
        "C1": {"len": 23, "mw": 2362.98, "q70": 7.09, "pi": 11.58, "boman": 0.08, "hr": 0.52, "ai": 110.43, "passes": True},
        "C2": {"len": 23, "mw": 2374.99, "q70": 7.09, "pi": 11.58, "boman": 0.19, "hr": 0.48, "ai": 101.74, "passes": True},
        "C3": {"len": 23, "mw": 2378.98, "q70": 7.09, "pi": 11.58, "boman": 0.30, "hr": 0.48, "ai": 106.09, "passes": True},
        "C4": {"len": 22, "mw": 2493.09, "q70": 7.18, "pi": 11.58, "boman": 0.58, "hr": 0.36, "ai": 80.00, "passes": True},
    }

    rows: List[Dict[str, object]] = []
    passed_count = 0
    for rec in records:
        exp = expected.get(rec.name, {})
        d = rec.descriptors
        h = rec.helical
        f = rec.functional

        ok = (
            d.length == exp.get("len")
            and bool(f.passes_exclusion_filters) is bool(exp.get("passes"))
        )
        if exp.get("passes"):
            ok = ok and (
                abs(d.mw - exp["mw"]) <= 0.5
                and abs(d.net_charge_ph7_0 - exp["q70"]) <= 0.05
                and abs(d.pi - exp["pi"]) <= 0.05
                and abs(d.boman_index - exp["boman"]) <= 0.05
                and (0.60 <= h.mu_h <= 0.80)
                and abs(d.hydrophobic_ratio - exp["hr"]) <= 0.01
                and abs(d.aliphatic_index - exp["ai"]) <= 0.15
                and f.hc50_um > 120.0
            )
        else:
            ok = ok and (f.acp_score < 2.5 and f.hc50_um < 120.0)

        if ok:
            passed_count += 1
        rows.append(
            {
                "Control": rec.name,
                "Rol": "Positivo (Viable)" if exp.get("passes") else "Negativo (Excluido)",
                "Long (aa)": d.length,
                "MW (Da)": round(d.mw, 2),
                "Carga 7.4": round(d.net_charge_ph7_4, 2),
                "pI": round(d.pi, 2),
                "μH": round(h.mu_h, 2),
                "Alifático": round(d.aliphatic_index, 2),
                "HC50 (µM)": round(f.hc50_um, 1),
                "Filtro M2": "VIABLE" if f.passes_exclusion_filters else "EXCLUIDO",
                "Verificación": "OK" if ok else "ERROR",
            }
        )

    return {
        "all_ok": passed_count == len(records) and len(records) == 5,
        "passed_count": passed_count,
        "total_count": len(records),
        "rows": rows,
    }
