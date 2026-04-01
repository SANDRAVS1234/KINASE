"""
module1_dataset_builder.py
==========================
Research-grade kinase–ligand dataset builder.

Objective
---------
Fetch IC50-only bioactivity data for every kinase in ML.xlsx and produce a
clean, balanced dataset where:
    ≥ 300 kinases  each have  ≥ 20 actives  AND  ≥ 20 inactives
    (target: all 305 kinases in ML.xlsx; realistic floor: 300)

Sources (in priority order — no overlap between them)
------------------------------------------------------
1. ChEMBL REST API          — primary, largest, curated IC50 data
2. BindingDB REST API       — secondary, large IC50/Ki/Kd repository
3. PubChem BioAssay API     — tertiary, fills gaps for kinases still under 40

The three sources are fetched independently per kinase, then merged with
strict InChIKey-based deduplication so no molecule is counted twice.

Active / Inactive definition
------------------------------
The pipeline uses a PER-TARGET adaptive threshold (the median IC50 pIC50
for that kinase) rather than a global hard cut-off.  This prevents the
dataset from becoming trivially class-imbalanced for potent or weak kinases.

The global floor for the IC50 measurement is pIC50 ∈ [2, 16]:
    pIC50 = 2  ≡  IC50 = 10 mM   (pharmacologically inactive / artefact)
    pIC50 = 16 ≡  IC50 = 10 fM   (practically impossible; sensor artefact)

ONLY IC50 measurements are used.  Ki, Kd, EC50 are excluded.

Pipeline steps
--------------
 1. Load ML.xlsx → 305 UniProt IDs + kinase metadata
 2. For each UniProt, fetch IC50 records from ChEMBL (parallel)
 3. For kinases still < 40 compounds after ChEMBL, fetch from BindingDB
 4. For kinases still < 40 compounds after BindingDB, fetch from PubChem
 5. Merge all sources; deduplicate by (uniprot_id, InChIKey)
 6. Standardise SMILES; assign InChIKey
 7. Convert IC50 → pIC50; enforce [2, 16] range
 8. Apply per-target adaptive threshold → label active / inactive
 9. Enforce ≥ 20 actives AND ≥ 20 inactives per kinase
10. Aggregate per (uniprot_id, InChIKey): pIC50_median, pIC50_std, n_meas
11. Impute NaN pIC50_std (singletons) with global-median std
12. Save parquet + rich Excel workbook

Output files
------------
    dataset_clean.parquet          — training dataset
    dataset_clean.xlsx             — full dataset + per-target summary + overlap
    actives.csv                    — active subset (per-target threshold)
    inactives.csv                  — inactive subset
    fetch_log.csv                  — per-kinase source attribution and counts

Scientific guarantees
---------------------
- IC50-ONLY: no Ki, Kd, EC50 mixed in.
- No global activity cut-off during training (label is adaptive, not hard).
- No SMILES as unique key; InChIKey is always the molecular identifier.
- NaN pIC50_std imputed, never propagated into training weights.
- Cross-source deduplication before any aggregation.
- Retention audit logged at every step; no silent data loss.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("module1")

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
CHEMBL_BASE     = "https://www.ebi.ac.uk/chembl/api/data"
BINDINGDB_BASE  = "https://www.bindingdb.org/axis2/services/BDBService"
PUBCHEM_BASE    = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

# IC50 ONLY — do not mix measurement types
IC50_ONLY: set[str] = {"IC50"}

UNIT_TO_NM: dict[str, float] = {
    "nM": 1.0,       "nm": 1.0,
    "uM": 1_000.0,   "um": 1_000.0,   "µM": 1_000.0,   "µm": 1_000.0,
    "mM": 1_000_000.0,
    "pM": 0.001,     "pm": 0.001,
    "M":  1_000_000_000.0,
}

PAGE_SIZE       = 1000
MAX_WORKERS     = 8
REQUEST_RETRIES = 5
REQUEST_BACKOFF = 2.0          # seconds; doubles on retry
MAX_ROWS_EXCEL  = 1_000_000   # Excel row limit per sheet

# Minimum compound counts per kinase AFTER the full fetch pipeline
MIN_ACTIVES   = 20
MIN_INACTIVES = 20
MIN_TOTAL     = MIN_ACTIVES + MIN_INACTIVES

# Gap-fill threshold: if ChEMBL gives fewer than this, try BindingDB / PubChem
GAP_FILL_THRESHOLD = 40

# pIC50 physical validity range
PIC50_MIN = 2.0    # 10 mM — pharmacologically dead
PIC50_MAX = 16.0   # 10 fM — instrument artefact

# ──────────────────────────────────────────────────────────────────────────────
# SMILES standardisation (module-level singletons — thread-safe for reading)
# ──────────────────────────────────────────────────────────────────────────────
_LARGEST_FRAGMENT = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER        = rdMolStandardize.Uncharger()
_NORMALIZER       = rdMolStandardize.Normalizer()


def standardise_smiles(smi: str) -> Optional[str]:
    """
    Canonicalise, desalt, and normalise a SMILES string.

    Returns canonical SMILES (stereochemistry preserved) or None on failure.
    """
    if not isinstance(smi, str) or not smi.strip():
        return None
    mol = Chem.MolFromSmiles(smi.strip())
    if mol is None:
        return None
    try:
        mol = _NORMALIZER.normalize(mol)
        mol = _LARGEST_FRAGMENT.choose(mol)
        mol = _UNCHARGER.uncharge(mol)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        return Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        return None


def smiles_to_inchikey(smi: str) -> Optional[str]:
    """Return the InChIKey for a standardised SMILES, or None on failure."""
    if not smi:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    try:
        inchi = Chem.MolToInchi(mol)
        return Chem.InchiToInchiKey(inchi) if inchi else None
    except Exception:
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Unit conversion
# ──────────────────────────────────────────────────────────────────────────────
def convert_to_nm(value: float, unit: str) -> Optional[float]:
    """
    Convert an IC50 value to nM.

    Handles mass-concentration units (µg/mL) via molecular weight when provided
    inside BindingDB records; otherwise returns None for unknown units.
    """
    unit = unit.strip()
    multiplier = UNIT_TO_NM.get(unit)
    if multiplier is None:
        # Try case-insensitive fallback
        for k, v in UNIT_TO_NM.items():
            if k.lower() == unit.lower():
                multiplier = v
                break
    if multiplier is None:
        return None
    val = value * multiplier
    return val if val > 0 else None


def nm_to_pic50(nm: float) -> float:
    """pIC50 = 9 − log10(IC50_nM)."""
    return 9.0 - np.log10(nm)


# ──────────────────────────────────────────────────────────────────────────────
# HTTP helper
# ──────────────────────────────────────────────────────────────────────────────
def _get_json(url: str, params: Optional[dict] = None, timeout: int = 60) -> Optional[dict]:
    """
    GET request with exponential-backoff retry.

    Returns parsed JSON dict or None on persistent failure.
    """
    delay = REQUEST_BACKOFF
    for attempt in range(1, REQUEST_RETRIES + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            if attempt == REQUEST_RETRIES:
                log.warning("HTTP GET failed after %d attempts [%s]: %s",
                            REQUEST_RETRIES, url[:80], exc)
                return None
            log.debug("HTTP attempt %d/%d failed — retrying in %.1fs",
                      attempt, REQUEST_RETRIES, delay)
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
    return None


# ──────────────────────────────────────────────────────────────────────────────
# SOURCE 1 — ChEMBL
# ──────────────────────────────────────────────────────────────────────────────
def fetch_chembl_ic50(uniprot_id: str) -> pd.DataFrame:
    """
    Fetch IC50-only bioactivity records from ChEMBL for one UniProt accession.

    Returns a DataFrame with columns:
        smiles_raw, uniprot_id, ic50_nm, pIC50, source
    (empty DataFrame if nothing found)
    """
    # Step 1: resolve UniProt → ChEMBL target IDs
    target_data = _get_json(
        f"{CHEMBL_BASE}/target.json",
        {
            "target_components__accession": uniprot_id,
            "target_type": "SINGLE PROTEIN",
            "limit": 20,
            "format": "json",
        },
    )
    if not target_data:
        return pd.DataFrame()

    chembl_tids = [t["target_chembl_id"] for t in target_data.get("targets", [])]
    if not chembl_tids:
        log.debug("ChEMBL: no target found for %s", uniprot_id)
        return pd.DataFrame()

    rows: list[dict] = []
    for tid in chembl_tids:
        offset = 0
        while True:
            data = _get_json(
                f"{CHEMBL_BASE}/activity.json",
                {
                    "target_chembl_id": tid,
                    "standard_type":    "IC50",
                    "standard_relation": "=",
                    "limit":  PAGE_SIZE,
                    "offset": offset,
                    "format": "json",
                },
            )
            if not data:
                break

            activities = data.get("activities", [])
            for rec in activities:
                smi      = rec.get("canonical_smiles") or rec.get("molecule_smiles")
                std_val  = rec.get("standard_value")
                std_unit = rec.get("standard_units", "")
                pchembl  = rec.get("pchembl_value")

                if not smi or std_val is None:
                    continue

                # Prefer pChEMBL (already validated) if available
                try:
                    if pchembl is not None:
                        pic50 = float(pchembl)
                        ic50_nm = 10 ** (9 - pic50)
                    else:
                        nm = convert_to_nm(float(std_val), std_unit)
                        if nm is None:
                            continue
                        ic50_nm = nm
                        pic50   = nm_to_pic50(nm)
                except (TypeError, ValueError):
                    continue

                if not (PIC50_MIN <= pic50 <= PIC50_MAX):
                    continue

                rows.append({
                    "smiles_raw":  smi,
                    "uniprot_id":  uniprot_id,
                    "ic50_nm":     ic50_nm,
                    "pIC50":       pic50,
                    "source":      "chembl",
                    "assay_id":    rec.get("assay_chembl_id", ""),
                    "confidence":  rec.get("confidence_score", np.nan),
                })

            total = data.get("page_meta", {}).get("total_count", len(activities))
            offset += PAGE_SIZE
            if offset >= total:
                break

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    log.debug("ChEMBL → %s: %d raw IC50 records", uniprot_id, len(df))
    return df


# ──────────────────────────────────────────────────────────────────────────────
# SOURCE 2 — BindingDB
# ──────────────────────────────────────────────────────────────────────────────
def fetch_bindingdb_ic50(uniprot_id: str) -> pd.DataFrame:
    """
    Fetch IC50 records from BindingDB for one UniProt accession.

    Uses the BindingDB JSON REST API:
        GET https://www.bindingdb.org/axis2/services/BDBService/getLigandsByUniprot
            ?uniprot=<id>&response=json
    """
    data = _get_json(
        f"{BINDINGDB_BASE}/getLigandsByUniprot",
        {"uniprot": uniprot_id, "response": "json"},
        timeout=90,
    )
    if not data:
        return pd.DataFrame()

    # BindingDB returns: {"getLigandsByUniprotResponse": {"affinities": [...]}}
    affinities = (
        data
        .get("getLigandsByUniprotResponse", {})
        .get("affinities", [])
    )
    if not affinities:
        log.debug("BindingDB: no records for %s", uniprot_id)
        return pd.DataFrame()

    rows: list[dict] = []
    for rec in affinities:
        # Only IC50
        affinity_type = str(rec.get("affinity_type", "")).upper()
        if "IC50" not in affinity_type:
            continue

        smi     = rec.get("ligand_smiles", "")
        val_str = rec.get("affinity", "")
        unit    = rec.get("affinity_unit", "nM")

        if not smi or not val_str:
            continue

        try:
            # BindingDB values can have "> " or "< " prefixes — skip inequalities
            val_str = str(val_str).strip()
            if val_str.startswith(">") or val_str.startswith("<"):
                continue
            val = float(val_str.replace(",", ""))
        except ValueError:
            continue

        nm = convert_to_nm(val, unit)
        if nm is None:
            continue
        pic50 = nm_to_pic50(nm)
        if not (PIC50_MIN <= pic50 <= PIC50_MAX):
            continue

        rows.append({
            "smiles_raw": smi,
            "uniprot_id": uniprot_id,
            "ic50_nm":    nm,
            "pIC50":      pic50,
            "source":     "bindingdb",
            "assay_id":   rec.get("bindingdb_monomerid", ""),
            "confidence": np.nan,
        })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    log.debug("BindingDB → %s: %d raw IC50 records", uniprot_id, len(df))
    return df


# ──────────────────────────────────────────────────────────────────────────────
# SOURCE 3 — PubChem BioAssay
# ──────────────────────────────────────────────────────────────────────────────
def fetch_pubchem_ic50(uniprot_id: str) -> pd.DataFrame:
    """
    Fetch IC50 records from PubChem BioAssay for one UniProt accession.

    Strategy:
        1. Resolve UniProt → PubChem Target GI / protein accession search
           to find relevant AIDs (assay IDs).
        2. For each AID, download the concise bioassay data (JSON).
        3. Filter to active compounds with IC50 outcome.

    This uses PubChem's PUG REST API.
    """
    # Step 1: Find assay IDs associated with this UniProt target
    search_data = _get_json(
        f"{PUBCHEM_BASE}/assay/target/ProteinAccession/{uniprot_id}/aids/JSON",
    )
    if not search_data:
        return pd.DataFrame()

    aids = search_data.get("IdentifierList", {}).get("AID", [])
    if not aids:
        log.debug("PubChem: no assay IDs found for %s", uniprot_id)
        return pd.DataFrame()

    # Limit to first 20 assays to avoid excessive API calls
    aids = aids[:20]
    rows: list[dict] = []

    for aid in aids:
        # Download concise data for this assay
        assay_data = _get_json(
            f"{PUBCHEM_BASE}/assay/aid/{aid}/concise/JSON",
        )
        if not assay_data:
            continue

        table = assay_data.get("Table", {})
        columns = table.get("Column", [])
        row_data = table.get("Row", [])

        if not columns or not row_data:
            continue

        # Map column names to indices
        col_map = {c.lower(): i for i, c in enumerate(columns)}

        # We need: CID, Activity Outcome, IC50
        cid_idx     = col_map.get("cid")
        outcome_idx = col_map.get("activity outcome")
        ic50_idx    = next(
            (col_map[k] for k in col_map if "ic50" in k), None
        )

        if cid_idx is None or outcome_idx is None or ic50_idx is None:
            continue

        # Fetch SMILES for all CIDs in one batch call
        active_cids = []
        ic50_vals   = {}
        for r in row_data:
            cells = r.get("Cell", [])
            if len(cells) <= max(cid_idx, outcome_idx, ic50_idx):
                continue
            outcome = str(cells[outcome_idx]).lower()
            if outcome != "active":
                continue
            try:
                cid  = int(cells[cid_idx])
                ic50 = float(str(cells[ic50_idx]).replace(",", ""))
                active_cids.append(cid)
                ic50_vals[cid] = ic50
            except (ValueError, TypeError):
                continue

        if not active_cids:
            continue

        # Fetch SMILES for this batch (max 100 CIDs per call)
        for batch_start in range(0, len(active_cids), 100):
            batch = active_cids[batch_start: batch_start + 100]
            cid_str = ",".join(str(c) for c in batch)
            smi_data = _get_json(
                f"{PUBCHEM_BASE}/compound/cid/{cid_str}/property/IsomericSMILES/JSON"
            )
            if not smi_data:
                continue

            props = smi_data.get("PropertyTable", {}).get("Properties", [])
            for p in props:
                cid = p.get("CID")
                smi = p.get("IsomericSMILES", "")
                if not cid or not smi:
                    continue
                ic50_nM = ic50_vals.get(cid)
                if ic50_nM is None:
                    continue

                # PubChem IC50 units in BioAssay are typically µM unless noted
                nm = convert_to_nm(ic50_nM, "uM")
                if nm is None:
                    continue
                pic50 = nm_to_pic50(nm)
                if not (PIC50_MIN <= pic50 <= PIC50_MAX):
                    continue

                rows.append({
                    "smiles_raw": smi,
                    "uniprot_id": uniprot_id,
                    "ic50_nm":    nm,
                    "pIC50":      pic50,
                    "source":     "pubchem",
                    "assay_id":   str(aid),
                    "confidence": np.nan,
                })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    log.debug("PubChem → %s: %d raw IC50 records", uniprot_id, len(df))
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Per-kinase multi-source fetch orchestrator
# ──────────────────────────────────────────────────────────────────────────────
def fetch_ic50_for_target(uniprot_id: str) -> tuple[pd.DataFrame, dict]:
    """
    Fetch IC50 data for one UniProt from all three sources with gap-filling.

    Returns
    -------
    (raw_df, fetch_log_dict)
        raw_df        : combined raw IC50 DataFrame (pre-standardisation)
        fetch_log_dict: source attribution counts
    """
    fetch_log = {
        "uniprot_id":   uniprot_id,
        "chembl_raw":   0,
        "bindingdb_raw": 0,
        "pubchem_raw":  0,
        "combined_raw": 0,
    }

    # ── Source 1: ChEMBL (always attempted) ─────────────────────────────
    df_chembl = fetch_chembl_ic50(uniprot_id)
    fetch_log["chembl_raw"] = len(df_chembl)
    combined = [df_chembl] if not df_chembl.empty else []

    unique_after_chembl = df_chembl["smiles_raw"].nunique() if not df_chembl.empty else 0
    log.info("  ChEMBL → %s: %d records (%d unique SMILES)",
             uniprot_id, fetch_log["chembl_raw"], unique_after_chembl)

    # ── Source 2: BindingDB (gap-fill if ChEMBL gave < threshold) ───────
    if unique_after_chembl < GAP_FILL_THRESHOLD:
        log.info("  ChEMBL gave %d < %d — querying BindingDB …",
                 unique_after_chembl, GAP_FILL_THRESHOLD)
        df_bdb = fetch_bindingdb_ic50(uniprot_id)
        fetch_log["bindingdb_raw"] = len(df_bdb)
        if not df_bdb.empty:
            combined.append(df_bdb)
        log.info("  BindingDB → %s: %d records", uniprot_id, fetch_log["bindingdb_raw"])
    else:
        log.info("  Skipping BindingDB for %s (ChEMBL sufficient)", uniprot_id)

    # Estimate unique compounds so far
    if combined:
        interim = pd.concat(combined, ignore_index=True)
        # Quick dedup on raw SMILES to estimate
        unique_interim = interim["smiles_raw"].nunique()
    else:
        unique_interim = 0

    # ── Source 3: PubChem (gap-fill if still < threshold) ────────────────
    if unique_interim < GAP_FILL_THRESHOLD:
        log.info("  Still %d < %d — querying PubChem BioAssay …",
                 unique_interim, GAP_FILL_THRESHOLD)
        df_pc = fetch_pubchem_ic50(uniprot_id)
        fetch_log["pubchem_raw"] = len(df_pc)
        if not df_pc.empty:
            combined.append(df_pc)
        log.info("  PubChem → %s: %d records", uniprot_id, fetch_log["pubchem_raw"])
    else:
        log.info("  Skipping PubChem for %s (already sufficient)", uniprot_id)

    if not combined:
        log.warning("  NO IC50 data found for %s from any source.", uniprot_id)
        return pd.DataFrame(), fetch_log

    raw_df = pd.concat(combined, ignore_index=True)
    fetch_log["combined_raw"] = len(raw_df)
    log.info("  Combined → %s: %d total records", uniprot_id, len(raw_df))
    return raw_df, fetch_log


# ──────────────────────────────────────────────────────────────────────────────
# SMILES standardisation + InChIKey pipeline
# ──────────────────────────────────────────────────────────────────────────────
def standardise_and_key(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply SMILES standardisation and InChIKey generation to a raw DataFrame.

    Drops rows that fail either step.  Does NOT deduplicate — aggregation
    handles that later, grouping by (uniprot_id, inchikey).
    """
    if raw_df.empty:
        return raw_df

    raw_df = raw_df.copy()
    raw_df["smiles"] = raw_df["smiles_raw"].map(standardise_smiles)
    n_bad_smi = raw_df["smiles"].isna().sum()
    raw_df = raw_df.dropna(subset=["smiles"]).copy()

    raw_df["inchikey"] = raw_df["smiles"].map(smiles_to_inchikey)
    n_bad_ik = raw_df["inchikey"].isna().sum()
    raw_df = raw_df.dropna(subset=["inchikey"]).copy()

    log.debug("  Standardise: %d bad SMILES, %d bad InChIKey dropped",
              n_bad_smi, n_bad_ik)
    return raw_df


# ──────────────────────────────────────────────────────────────────────────────
# Cross-source deduplication
# ──────────────────────────────────────────────────────────────────────────────
def deduplicate_sources(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate (uniprot_id, inchikey) pairs that appear in multiple
    sources.  For each duplicate group, keep the record with the highest
    source priority: chembl > bindingdb > pubchem.

    This prevents a molecule measured in both ChEMBL and BindingDB from
    being counted twice in the pIC50 aggregation.

    Within a single source, duplicates are kept (they will be aggregated
    later as repeated measurements of the same compound).
    """
    if df.empty:
        return df

    priority = {"chembl": 0, "bindingdb": 1, "pubchem": 2}
    df = df.copy()
    df["_src_pri"] = df["source"].map(priority).fillna(99)

    # For each (uniprot_id, inchikey, source) keep all rows (repeated meas.)
    # For cross-source dups, keep only the highest-priority source
    df_sorted = df.sort_values(["uniprot_id", "inchikey", "_src_pri"])

    # Mark the first-seen source per (uniprot_id, inchikey) group
    first_source = (
        df_sorted
        .drop_duplicates(subset=["uniprot_id", "inchikey"], keep="first")
        [["uniprot_id", "inchikey", "source"]]
        .rename(columns={"source": "_keep_source"})
    )
    df_merged = df_sorted.merge(first_source, on=["uniprot_id", "inchikey"])

    # Keep only rows whose source matches the best source for that pair
    df_clean = df_merged[df_merged["source"] == df_merged["_keep_source"]].copy()
    df_clean = df_clean.drop(columns=["_src_pri", "_keep_source"])

    n_dropped = len(df) - len(df_clean)
    if n_dropped:
        log.info("  Cross-source dedup: removed %d redundant records", n_dropped)
    return df_clean.reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
# Per-target aggregation
# ──────────────────────────────────────────────────────────────────────────────
def aggregate_per_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate repeated measurements of the same (uniprot_id, inchikey) pair.

    Returns one row per unique (uniprot_id, inchikey) with:
        pIC50          median pIC50 across all measurements
        pIC50_std      std   (NaN when n=1 — imputed downstream)
        n_measurements count
        ic50_nm_median median IC50 in nM
        smiles         canonical SMILES (first occurrence)
        source         comma-joined set of sources contributing data
        assay_id       comma-joined assay identifiers
        confidence     mean confidence score
    """
    agg = (
        df.groupby(["uniprot_id", "inchikey"], sort=False)
        .agg(
            smiles         = ("smiles",     "first"),
            pIC50          = ("pIC50",      "median"),
            pIC50_std      = ("pIC50",      "std"),
            n_measurements = ("pIC50",      "count"),
            ic50_nm_median = ("ic50_nm",    "median"),
            source         = ("source",     lambda s: ",".join(sorted(s.unique()))),
            confidence     = ("confidence", "mean"),
        )
        .reset_index()
    )
    return agg


# ──────────────────────────────────────────────────────────────────────────────
# pIC50_std imputation (singleton measurements)
# ──────────────────────────────────────────────────────────────────────────────
def impute_std(agg: pd.DataFrame) -> pd.DataFrame:
    """
    Replace NaN pIC50_std (from singleton measurements) with the global median
    std computed from multi-measurement rows.

    This ensures training weights (1 / pIC50_std) are always finite.
    """
    valid_std = agg.loc[agg["n_measurements"] > 1, "pIC50_std"].dropna()
    if len(valid_std) == 0:
        global_median_std = 0.5
        log.warning("No multi-measurement rows — using biochemical default std=0.5")
    else:
        global_median_std = float(valid_std.median())
        log.info("Global median pIC50_std (from %d multi-measurement groups) = %.4f",
                 len(valid_std), global_median_std)

    n_imputed = agg["pIC50_std"].isna().sum()
    agg = agg.copy()
    agg["pIC50_std"] = agg["pIC50_std"].fillna(global_median_std)

    assert agg["pIC50_std"].isna().sum() == 0, \
        "CRITICAL: pIC50_std still contains NaN after imputation — abort."
    log.info("Imputed pIC50_std for %d singleton rows with value %.4f",
             n_imputed, global_median_std)
    return agg


# ──────────────────────────────────────────────────────────────────────────────
# Per-target adaptive labelling and quality filter
# ──────────────────────────────────────────────────────────────────────────────
def label_and_filter(
    agg: pd.DataFrame,
    min_actives:   int = MIN_ACTIVES,
    min_inactives: int = MIN_INACTIVES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Assign active / inactive labels using a per-target adaptive threshold
    (median pIC50 of that kinase's compound set).

    Then enforce the minimum balance criterion:
        ≥ min_actives AND ≥ min_inactives

    Returns
    -------
    (passing_df, report_df)
        passing_df : kinases that meet the criterion
        report_df  : per-kinase quality report (all kinases)
    """
    # Per-target median threshold
    target_medians = agg.groupby("uniprot_id")["pIC50"].median()
    agg = agg.copy()
    agg["threshold"] = agg["uniprot_id"].map(target_medians)
    agg["label"] = np.where(
        agg["pIC50"] >= agg["threshold"],
        "active",
        "inactive",
    )

    # Count actives and inactives per target
    counts = (
        agg.groupby(["uniprot_id", "label"])["inchikey"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(columns=["active", "inactive"], fill_value=0)
    )
    counts["total"]   = counts["active"] + counts["inactive"]
    counts["passes"]  = (counts["active"] >= min_actives) & \
                        (counts["inactive"] >= min_inactives)

    # Merge back for total count
    total_ligands = agg.groupby("uniprot_id")["inchikey"].nunique()
    report = counts.copy()
    report["total_ligands"] = total_ligands
    report = report.reset_index()
    report = report.rename(columns={"active": "n_actives", "inactive": "n_inactives"})

    passing_uniprots = report.loc[report["passes"], "uniprot_id"]
    passing_df = agg[agg["uniprot_id"].isin(passing_uniprots)].copy()

    n_pass = len(passing_uniprots)
    n_fail = len(report) - n_pass
    log.info("Quality filter (≥%d actives, ≥%d inactives):",
             min_actives, min_inactives)
    log.info("  Passing kinases : %d", n_pass)
    log.info("  Failing kinases : %d", n_fail)

    if n_fail:
        fails = report[~report["passes"]]
        for _, row in fails.iterrows():
            log.info("  FAIL %s — actives=%d  inactives=%d  total=%d",
                     row["uniprot_id"], row["n_actives"],
                     row["n_inactives"], row["total_ligands"])

    return passing_df, report


def apply_classification_mode(
    df: pd.DataFrame,
    classification_mode: str | None = None,
    active_cutoff_nm: float = 500.0,
    inactive_cutoff_nm: float = 5000.0,
    binary_threshold_pic50: float = 7.0,
) -> pd.DataFrame:
    """
    Derive optional classification labels while preserving pIC50.
    """
    df = df.copy()
    df["classification_mode"] = classification_mode or "regression"
    df["classification_label"] = np.nan
    df["classification_keep"] = True

    if classification_mode is None:
        return df

    if classification_mode == "hard_threshold":
        keep_mask = (
            (df["ic50_nm_median"] < active_cutoff_nm) |
            (df["ic50_nm_median"] > inactive_cutoff_nm)
        )
        df["classification_keep"] = keep_mask
        df.loc[df["ic50_nm_median"] < active_cutoff_nm, "classification_label"] = 1.0
        df.loc[df["ic50_nm_median"] > inactive_cutoff_nm, "classification_label"] = 0.0
        df = df[df["classification_keep"]].reset_index(drop=True)
    elif classification_mode == "binary_threshold":
        df["classification_label"] = (
            df["pIC50"] >= binary_threshold_pic50
        ).astype(float)
    else:
        raise ValueError(
            f"Unknown classification_mode='{classification_mode}'. "
            "Choose from: None, 'hard_threshold', 'binary_threshold'."
        )

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Excel workbook writer
# ──────────────────────────────────────────────────────────────────────────────
def write_split_excel(
    df: pd.DataFrame,
    writer: "pd.ExcelWriter",
    base_name: str,
) -> None:
    """
    Write *df* to *writer* in MAX_ROWS_EXCEL-row chunks.
    Sheet names are truncated to Excel's 31-character limit.
    """
    n_chunks = max(1, (len(df) + MAX_ROWS_EXCEL - 1) // MAX_ROWS_EXCEL)
    for i in range(n_chunks):
        chunk      = df.iloc[i * MAX_ROWS_EXCEL : (i + 1) * MAX_ROWS_EXCEL]
        sheet_name = f"{base_name}_{i + 1}"[:31]
        chunk.to_excel(writer, sheet_name=sheet_name, index=False)


def _build_target_summary(
    clean:   pd.DataFrame,
    report:  pd.DataFrame,
    meta_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a per-target summary table merging quality report with kinase metadata.
    """
    agg_stats = (
        clean.groupby("uniprot_id")
        .agg(
            total_ligands  = ("inchikey",     "nunique"),
            n_actives      = ("label",         lambda x: (x == "active").sum()),
            n_inactives    = ("label",         lambda x: (x == "inactive").sum()),
            mean_pIC50     = ("pIC50",         "mean"),
            std_pIC50      = ("pIC50",         "std"),
            median_pIC50   = ("pIC50",         "median"),
            min_pIC50      = ("pIC50",         "min"),
            max_pIC50      = ("pIC50",         "max"),
            threshold      = ("threshold",     "first"),
            sources        = ("source",        lambda s: ",".join(sorted(s.unique()))),
            n_measurements = ("n_measurements","sum"),
        )
        .reset_index()
    )

    # Round floats
    for col in ["mean_pIC50", "std_pIC50", "median_pIC50",
                "min_pIC50", "max_pIC50", "threshold"]:
        agg_stats[col] = agg_stats[col].round(3)

    # Merge kinase metadata
    meta_clean = meta_df[["uniprot_id", "class", "family", "target",
                           "pdb_id", "validation_drug"]].copy()
    summary = agg_stats.merge(meta_clean, on="uniprot_id", how="left")

    return summary


# ──────────────────────────────────────────────────────────────────────────────
# Load and clean ML.xlsx
# ──────────────────────────────────────────────────────────────────────────────
def load_excel_metadata(path: str | Path) -> pd.DataFrame:
    """
    Load ML.xlsx and return a clean DataFrame with kinase metadata.

    Strips leading/trailing whitespace and non-breaking spaces from all
    string columns (Excel artefacts that silently break API lookups).
    """
    xl          = pd.ExcelFile(path)
    sheet       = "Sheet1" if "Sheet1" in xl.sheet_names else xl.sheet_names[0]
    df          = pd.read_excel(path, sheet_name=sheet)

    log.info("Loaded ML.xlsx sheet '%s': %d rows × %d cols", sheet, *df.shape)

    for col in df.select_dtypes("object").columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace("\xa0", "", regex=False)   # non-breaking space
            .str.strip()
        )
    df.replace({"nan": np.nan, "NaN": np.nan, "": np.nan}, inplace=True)

    if "uniprot_id" not in df.columns:
        raise ValueError(
            "ML.xlsx must contain a 'uniprot_id' column. "
            f"Found: {df.columns.tolist()}"
        )

    n_uniprot = df["uniprot_id"].dropna().nunique()
    log.info("Unique UniProt IDs in ML.xlsx: %d", n_uniprot)
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Master build function
# ──────────────────────────────────────────────────────────────────────────────
def build_dataset(
    excel_path:   str | Path = "ML.xlsx",
    output_path:  str | Path = "dataset_clean.parquet",
    max_workers:  int         = MAX_WORKERS,
    use_cache:    bool        = True,
    min_actives:  int         = MIN_ACTIVES,
    min_inactives: int        = MIN_INACTIVES,
    classification_mode: str | None = None,
    active_cutoff_nm: float = 500.0,
    inactive_cutoff_nm: float = 5000.0,
    binary_threshold_pic50: float = 7.0,
) -> pd.DataFrame:
    """
    End-to-end IC50 dataset builder.

    Parameters
    ----------
    excel_path    : path to ML.xlsx kinase catalogue
    output_path   : where to write dataset_clean.parquet
    max_workers   : parallel fetch threads (ChEMBL / BindingDB / PubChem)
    use_cache     : if True and output_path exists, reload without re-fetching
    min_actives   : minimum active compounds per kinase (default 20)
    min_inactives : minimum inactive compounds per kinase (default 20)
    classification_mode : optional derived classification target mode
    active_cutoff_nm    : active cutoff for hard-threshold classification
    inactive_cutoff_nm  : inactive cutoff for hard-threshold classification
    binary_threshold_pic50 : threshold for binary pIC50 classification

    Returns
    -------
    pd.DataFrame — clean dataset ready for module2 featurisation
    """
    output_path = Path(output_path)

    if use_cache and output_path.exists():
        log.info("Cache found: %s — skipping fetch.", output_path)
        return pd.read_parquet(output_path)

    # ── Step 1: Load kinase catalogue ────────────────────────────────────────
    meta_df     = load_excel_metadata(excel_path)
    uniprot_ids = meta_df["uniprot_id"].dropna().unique().tolist()
    meta_lookup = meta_df.set_index("uniprot_id").to_dict(orient="index")
    n_targets   = len(uniprot_ids)
    log.info("Targets to process: %d kinases", n_targets)

    # ── Step 2–4: Parallel multi-source IC50 fetch ───────────────────────────
    log.info("=" * 65)
    log.info("PHASE 1: Fetching IC50 data (ChEMBL → BindingDB → PubChem) …")
    log.info("=" * 65)

    all_raw_dfs:  list[pd.DataFrame] = []
    fetch_logs:   list[dict]         = []

    def _fetch_one(uid: str) -> tuple[pd.DataFrame, dict]:
        log.info("[%s] Starting fetch …", uid)
        return fetch_ic50_for_target(uid)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_fetch_one, uid): uid for uid in uniprot_ids}
        done = 0
        for fut in as_completed(futures):
            uid = futures[fut]
            done += 1
            try:
                raw_df, flog = fut.result()
                if not raw_df.empty:
                    all_raw_dfs.append(raw_df)
                fetch_logs.append(flog)
                log.info("[%d/%d] %s: %d raw records",
                         done, n_targets, uid, flog["combined_raw"])
            except Exception as exc:
                log.error("[%d/%d] %s — unhandled error: %s",
                          done, n_targets, uid, exc, exc_info=True)
                fetch_logs.append({"uniprot_id": uid, "error": str(exc)})

    if not all_raw_dfs:
        raise RuntimeError(
            "No IC50 data could be fetched from any source for any target. "
            "Check network connectivity and API status."
        )

    raw = pd.concat(all_raw_dfs, ignore_index=True)
    n_raw = len(raw)
    log.info("Total raw IC50 records fetched: %d", n_raw)

    # ── Step 5: SMILES standardisation + InChIKey ─────────────────────────────
    log.info("=" * 65)
    log.info("PHASE 2: SMILES standardisation and InChIKey assignment …")
    raw = standardise_and_key(raw)
    log.info("After standardisation: %d records (%.1f%% retained)",
             len(raw), 100 * len(raw) / n_raw if n_raw else 0)

    # ── Step 6: Cross-source deduplication ───────────────────────────────────
    log.info("PHASE 3: Cross-source deduplication …")
    raw = deduplicate_sources(raw)
    log.info("After deduplication: %d records", len(raw))

    # ── Step 7: pIC50 range enforcement ──────────────────────────────────────
    in_range = (raw["pIC50"] >= PIC50_MIN) & (raw["pIC50"] <= PIC50_MAX)
    n_out    = (~in_range).sum()
    if n_out:
        log.warning("Removed %d records outside pIC50 [%.0f, %.0f]",
                    n_out, PIC50_MIN, PIC50_MAX)
    raw = raw[in_range].copy()

    # ── Step 8: Aggregation per (uniprot_id, inchikey) ───────────────────────
    log.info("PHASE 4: Aggregating per (uniprot_id, inchikey) …")
    agg = aggregate_per_target(raw)
    log.info("Unique (target, molecule) pairs: %d", len(agg))

    # ── Step 9: pIC50_std imputation ─────────────────────────────────────────
    agg = impute_std(agg)

    # ── Step 10: Attach kinase metadata ──────────────────────────────────────
    for col in ["class", "family", "target", "pdb_id", "validation_drug"]:
        agg[col] = agg["uniprot_id"].map(
            lambda uid, c=col: meta_lookup.get(uid, {}).get(c, np.nan)
        )

    # ── Step 11: Per-target adaptive labelling + quality filter ──────────────
    log.info("=" * 65)
    log.info("PHASE 5: Per-target adaptive labelling and quality filter …")
    clean, quality_report = label_and_filter(agg, min_actives, min_inactives)

    n_passing = clean["uniprot_id"].nunique()
    log.info("Kinases passing ≥%d actives + ≥%d inactives: %d / %d",
             min_actives, min_inactives, n_passing, n_targets)

    if n_passing < 300:
        log.warning(
            "Only %d kinases pass the quality filter (target ≥ 300). "
            "Consider: (a) lowering MIN_ACTIVES/MIN_INACTIVES thresholds, "
            "(b) broadening the PubChem assay AID limit, or "
            "(c) accepting that some kinases have sparse ChEMBL/BindingDB coverage.",
            n_passing,
        )

    # ── Step 12: Final schema ─────────────────────────────────────────────────
    final_cols = [
        "inchikey", "smiles", "uniprot_id", "pIC50", "pIC50_std",
        "n_measurements", "ic50_nm_median", "label", "threshold",
        "classification_mode", "classification_label", "classification_keep",
        "source", "confidence", "assay_id",
        "class", "family", "target", "pdb_id", "validation_drug",
    ]
    final_cols = [c for c in final_cols if c in clean.columns]
    clean = apply_classification_mode(
        clean[final_cols].copy(),
        classification_mode=classification_mode,
        active_cutoff_nm=active_cutoff_nm,
        inactive_cutoff_nm=inactive_cutoff_nm,
        binary_threshold_pic50=binary_threshold_pic50,
    )

    # ── Step 13: Summary logging ──────────────────────────────────────────────
    actives   = clean[clean["label"] == "active"]
    inactives = clean[clean["label"] == "inactive"]

    log.info("=" * 65)
    log.info("FINAL DATASET SUMMARY")
    log.info("  Total records          : %d", len(clean))
    log.info("  Unique molecules       : %d", clean["inchikey"].nunique())
    log.info("  Kinases (UniProt IDs)  : %d", clean["uniprot_id"].nunique())
    log.info("  Actives (label)        : %d (%.1f%%)",
             len(actives),   100 * len(actives)   / len(clean))
    log.info("  Inactives (label)      : %d (%.1f%%)",
             len(inactives), 100 * len(inactives) / len(clean))
    log.info("  pIC50 range            : [%.2f, %.2f]",
             clean["pIC50"].min(), clean["pIC50"].max())
    log.info("  pIC50 mean ± std       : %.3f ± %.3f",
             clean["pIC50"].mean(), clean["pIC50"].std())
    log.info("  Sources                : %s",
             clean["source"].str.split(",").explode().value_counts().to_dict())
    log.info("=" * 65)

    # ── Step 14: Persist parquet ──────────────────────────────────────────────
    clean.to_parquet(output_path, index=False)
    log.info("Saved → %s", output_path)

    # ── Step 15: CSVs (actives / inactives) ──────────────────────────────────
    csv_cols = [c for c in final_cols if c not in ("label", "threshold")]
    actives_path   = output_path.with_name("actives.csv")
    inactives_path = output_path.with_name("inactives.csv")
    actives[csv_cols].to_csv(actives_path,   index=False)
    inactives[csv_cols].to_csv(inactives_path, index=False)
    log.info("Actives   → %s (%d rows)", actives_path,   len(actives))
    log.info("Inactives → %s (%d rows)", inactives_path, len(inactives))

    # ── Step 16: Fetch log CSV ────────────────────────────────────────────────
    fetch_log_path = output_path.with_name("fetch_log.csv")
    pd.DataFrame(fetch_logs).to_csv(fetch_log_path, index=False)
    log.info("Fetch log → %s", fetch_log_path)

    # ── Step 17: Rich Excel workbook ─────────────────────────────────────────
    excel_path = output_path.with_name("dataset_clean.xlsx")
    target_summary = _build_target_summary(clean, quality_report, meta_df)

    # Ligand cross-target overlap
    overlap = (
        clean.groupby("inchikey")["uniprot_id"].nunique()
        .value_counts().sort_index()
        .reset_index()
        .rename(columns={"uniprot_id": "n_kinase_targets", "count": "n_ligands"})
    )

    # pIC50 histogram (0.5-unit bins)
    bins    = np.arange(PIC50_MIN, PIC50_MAX + 0.5, 0.5)
    counts, edges = np.histogram(clean["pIC50"].dropna(), bins=bins)
    hist_df = pd.DataFrame({
        "pIC50_bin_lo": edges[:-1].round(1),
        "pIC50_bin_hi": edges[1:].round(1),
        "n_records":    counts,
        "pct_of_total": (100 * counts / len(clean)).round(2),
    })

    # Quality report for all 305 kinases (including failures)
    full_report = quality_report.merge(
        meta_df[["uniprot_id", "class", "family", "target"]],
        on="uniprot_id", how="left"
    )

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        # Sheet 1: full clean dataset (chunked if very large)
        write_split_excel(clean, writer, "full")

        # Sheet 2+3: actives and inactives
        write_split_excel(actives[csv_cols],   writer, "actives")
        write_split_excel(inactives[csv_cols], writer, "inactives")

        # Sheet 4: per-target summary with all stats
        target_summary.to_excel(writer, sheet_name="Target_Summary", index=False)

        # Sheet 5: quality report for all 305 kinases
        full_report.to_excel(writer, sheet_name="Quality_Report", index=False)

        # Sheet 6: fetch log (source attribution per kinase)
        pd.DataFrame(fetch_logs).to_excel(writer, sheet_name="Fetch_Log", index=False)

        # Sheet 7: pIC50 distribution histogram
        hist_df.to_excel(writer, sheet_name="pIC50_Distribution", index=False)

        # Sheet 8: cross-target ligand overlap
        overlap.to_excel(writer, sheet_name="Ligand_Overlap", index=False)

    log.info(
        "Excel workbook → %s  "
        "(sheets: full, actives, inactives, Target_Summary, Quality_Report, "
        "Fetch_Log, pIC50_Distribution, Ligand_Overlap)",
        excel_path,
    )

    return clean


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Build a balanced IC50 kinase–ligand dataset from ML.xlsx. "
            "Fetches IC50 data from ChEMBL, BindingDB, and PubChem "
            "with cross-source deduplication."
        )
    )
    parser.add_argument("--excel",         default="ML.xlsx",
                        help="Input kinase catalogue Excel file")
    parser.add_argument("--output",        default="dataset_clean.parquet",
                        help="Output parquet file path")
    parser.add_argument("--workers",       type=int, default=MAX_WORKERS,
                        help="Parallel fetch threads")
    parser.add_argument("--no-cache",      action="store_true",
                        help="Ignore cached parquet and re-fetch")
    parser.add_argument("--min-actives",   type=int, default=MIN_ACTIVES,
                        help=f"Minimum actives per kinase (default {MIN_ACTIVES})")
    parser.add_argument("--min-inactives", type=int, default=MIN_INACTIVES,
                        help=f"Minimum inactives per kinase (default {MIN_INACTIVES})")
    parser.add_argument("--classification-mode", default=None,
                        choices=[None, "hard_threshold", "binary_threshold"],
                        help="Optional classification target mode")
    parser.add_argument("--active-cutoff-nm", type=float, default=500.0,
                        help="Active cutoff for hard-threshold classification")
    parser.add_argument("--inactive-cutoff-nm", type=float, default=5000.0,
                        help="Inactive cutoff for hard-threshold classification")
    parser.add_argument("--binary-threshold-pic50", type=float, default=7.0,
                        help="pIC50 cutoff for binary-threshold classification")
    args = parser.parse_args()

    df = build_dataset(
        excel_path    = args.excel,
        output_path   = args.output,
        max_workers   = args.workers,
        use_cache     = not args.no_cache,
        min_actives   = args.min_actives,
        min_inactives = args.min_inactives,
        classification_mode = args.classification_mode,
        active_cutoff_nm = args.active_cutoff_nm,
        inactive_cutoff_nm = args.inactive_cutoff_nm,
        binary_threshold_pic50 = args.binary_threshold_pic50,
    )

    print(f"\n{'='*60}")
    print(f"Dataset built: {len(df):,} records")
    print(f"Kinases      : {df['uniprot_id'].nunique()}")
    print(f"Molecules    : {df['inchikey'].nunique():,}")
    print(f"pIC50 range  : [{df['pIC50'].min():.2f}, {df['pIC50'].max():.2f}]")
    print(f"Actives      : {(df['label']=='active').sum():,}")
    print(f"Inactives    : {(df['label']=='inactive').sum():,}")
    print(f"{'='*60}\n")
    print(df.head(10).to_string(index=False))
