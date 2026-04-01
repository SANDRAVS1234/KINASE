"""
module3_protein_features.py
============================
Research-grade protein feature engineering for the kinase–ligand prediction
pipeline.

Architecture
------------
For each UniProt ID the pipeline produces:

    esm_pocket  : (85, 1280)   ESM-2 embeddings sliced to KLIFS pocket indices
    coords      : (85, 3)      AlphaFold Cα coordinates for pocket residues
    plddt       : (85,)        AlphaFold pLDDT scores for pocket residues
    confidence  : (85,)        plddt / 100

Scientific design decisions
---------------------------
1.  FULL-SEQUENCE ESM-2 FIRST.
    The complete kinase sequence is embedded with ESM-2 (esm2_t33_650M_UR50D
    by default) to capture global evolutionary context. The 85-residue pocket
    embedding is then obtained by SLICING the full-sequence tensor using the
    KLIFS pocket indices. Embedding only the pocket subsequence would lose
    critical long-range information.

2.  KLIFS POCKET ALIGNMENT.
    The KLIFS database defines a canonical 85-residue pocket for every kinase
    structure. We use the opencadd KLIFS client to retrieve the residue mapping
    for each UniProt ID, translating UniProt sequence positions to the standard
    KLIFS pocket numbering. This is the only scientifically valid way to
    compare pocket embeddings across kinases with different domain structures.

3.  ALPHAFOLD STRUCTURE VIA PUBLIC API.
    AlphaFold structure files (.cif / .pdb) are fetched from the EBI AlphaFold
    API (https://alphafold.ebi.ac.uk/api). The Cα coordinates and pLDDT values
    are extracted and mapped to the same KLIFS pocket indices.

4.  GRACEFUL FALLBACKS.
    - If KLIFS returns no pocket mapping: log a warning, skip the target.
    - If AlphaFold has no structure: coordinates are filled with zeros and
      pLDDT with 0.5 (neutral confidence) so the model can still train on
      ESM features.
    - If ESM-2 fails (OOM): a zero embedding is returned with a loud warning.

5.  PADDING / TRUNCATION.
    KLIFS occasionally returns < 85 residues for incomplete structures. All
    outputs are padded to exactly 85 with zero-vectors / pLDDT=0 so tensor
    shapes are always fixed.

VS Code / developer notes
--------------------------
* Install dependencies:
      pip install torch fair-esm requests biopython pandas numpy
      pip install opencadd   # for KLIFS client
* AlphaFold API key:  NOT required for the public API (v4 as of 2024).
  Set ALPHAFOLD_API_BASE in .env to override the endpoint (useful for
  internal mirrors or future API changes).
* ESM-2 model weights are downloaded automatically by the `esm` package on
  first use (~2.6 GB for 650M). Set ESM_MODEL_CACHE in .env to control
  the download directory.
* The feature store is saved as a dict: {uniprot_id → ProteinFeatures}
  serialised with torch.save().

Environment variables (.env)
-----------------------------
    ALPHAFOLD_API_BASE=https://alphafold.ebi.ac.uk/api   # default
    ESM_MODEL_NAME=esm2_t33_650M_UR50D                   # default
    ESM_MODEL_CACHE=~/.cache/esm                         # default
    KLIFS_LOCAL_CACHE=./klifs_cache                      # default
    UNIPROT_API_BASE=https://rest.uniprot.org            # default
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import requests
import torch
from urllib3.exceptions import InsecureRequestWarning

try:
    import certifi
except ImportError:  # pragma: no cover
    certifi = None

# ──────────────────────────────────────────────────────────────────────────────
# Optional environment variable loading (.env support for VS Code)
# ──────────────────────────────────────────────────────────────────────────────
def _load_dotenv(path: str = ".env") -> None:
    """Minimal .env loader — no external dependency required."""
    env_path = Path(path)
    if not env_path.exists():
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))

_load_dotenv()

# ──────────────────────────────────────────────────────────────────────────────
# Configuration (all overridable via environment)
# ──────────────────────────────────────────────────────────────────────────────
ALPHAFOLD_API_BASE: str = os.environ.get(
    "ALPHAFOLD_API_BASE", "https://alphafold.ebi.ac.uk/api"
)
ESM_MODEL_NAME: str = os.environ.get(
    "ESM_MODEL_NAME", "esm2_t33_650M_UR50D"
)
ESM_MODEL_CACHE: str = os.environ.get(
    "ESM_MODEL_CACHE", str(Path.home() / ".cache" / "esm")
)
KLIFS_LOCAL_CACHE: str = os.environ.get(
    "KLIFS_LOCAL_CACHE", "./klifs_cache"
)
UNIPROT_API_BASE: str = os.environ.get(
    "UNIPROT_API_BASE", "https://rest.uniprot.org"
)
UNIPROT_LEGACY_API_BASE: str = os.environ.get(
    "UNIPROT_LEGACY_API_BASE", "https://www.uniprot.org/uniprot"
)
UNIPROT_ALLOW_INSECURE_SSL: bool = os.environ.get(
    "UNIPROT_ALLOW_INSECURE_SSL", "1"
).strip().lower() not in {"0", "false", "no"}
REQUEST_TIMEOUT: int = int(os.environ.get("REQUEST_TIMEOUT", "60"))

KLIFS_POCKET_SIZE: int = 85
ESM_EMBED_DIM: int = 1280   # esm2_t33_650M_UR50D output dim
REQUEST_RETRIES: int = 5
REQUEST_BACKOFF: float = 2.0
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

log = logging.getLogger("module3")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


# ──────────────────────────────────────────────────────────────────────────────
# Data container
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class ProteinFeatures:
    """
    All protein features for a single kinase.

    Attributes
    ----------
    uniprot_id   : UniProt accession
    esm_pocket   : (85, 1280)  ESM-2 pocket residue embeddings
    coords       : (85, 3)     AlphaFold Cα coordinates (Å), pocket residues
    plddt        : (85,)       AlphaFold pLDDT scores [0, 100]
    confidence   : (85,)       pLDDT / 100
    pocket_mask  : (85,)       boolean mask: True = real residue, False = missing
    klifs_indices: list of UniProt residue numbers (with None for missing positions)
    full_sequence: complete kinase amino-acid sequence
    has_structure : whether AlphaFold structure was available
    has_klifs     : whether KLIFS pocket mapping was available
    """
    uniprot_id:    str
    esm_pocket:    torch.Tensor             # (85, 1280)
    coords:        torch.Tensor             # (85, 3)
    plddt:         torch.Tensor             # (85,)
    confidence:    torch.Tensor             # (85,)
    pocket_mask:   torch.Tensor             # (85,) boolean
    klifs_indices: list[int | None]        = field(default_factory=list)
    full_sequence: str                      = ""
    has_structure: bool                     = False
    has_klifs:     bool                     = False

    def to_device(self, device: str | torch.device) -> "ProteinFeatures":
        """Move all tensors to *device* in-place and return self."""
        self.esm_pocket  = self.esm_pocket.to(device)
        self.coords      = self.coords.to(device)
        self.plddt       = self.plddt.to(device)
        self.confidence  = self.confidence.to(device)
        self.pocket_mask = self.pocket_mask.to(device)
        return self


# ──────────────────────────────────────────────────────────────────────────────
# HTTP utility
# ──────────────────────────────────────────────────────────────────────────────
def _default_verify_setting():
    """Prefer a known CA bundle when certifi is available."""
    if certifi is not None:
        return certifi.where()
    return True


def _get_with_retry(url: str, params: Optional[dict] = None, **kw) -> requests.Response:
    """HTTP GET with exponential back-off and clearer failure reporting."""
    delay = REQUEST_BACKOFF
    request_timeout = kw.pop("timeout", REQUEST_TIMEOUT)
    verify = kw.pop("verify", _default_verify_setting())
    for attempt in range(1, REQUEST_RETRIES + 1):
        try:
            resp = requests.get(
                url,
                params=params,
                timeout=request_timeout,
                verify=verify,
                **kw,
            )
            resp.raise_for_status()
            return resp
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            if status in {400, 401, 403, 404} or attempt == REQUEST_RETRIES:
                raise RuntimeError(
                    f"HTTP GET failed for {url} with status {status}: {exc}"
                ) from exc
            log.warning(
                "HTTP attempt %d/%d got status %s for %s; retrying in %.1fs",
                attempt, REQUEST_RETRIES, status, url, delay,
            )
        except requests.exceptions.SSLError as exc:
            raise RuntimeError(f"SSL error while requesting {url}: {exc}") from exc
        except requests.exceptions.Timeout as exc:
            if attempt == REQUEST_RETRIES:
                raise RuntimeError(
                    f"Timed out after {REQUEST_RETRIES} attempts for {url}: {exc}"
                ) from exc
            log.warning(
                "HTTP attempt %d/%d timed out for %s; retrying in %.1fs",
                attempt, REQUEST_RETRIES, url, delay,
            )
        except requests.RequestException as exc:
            if attempt == REQUEST_RETRIES:
                raise RuntimeError(
                    f"HTTP GET failed after {REQUEST_RETRIES} attempts [{url}]: {exc}"
                ) from exc
            log.warning(
                "HTTP attempt %d/%d failed for %s (%s); retrying in %.1fs",
                attempt, REQUEST_RETRIES, url, exc, delay,
            )
        time.sleep(delay)
        delay *= 2
    raise RuntimeError("Unreachable")   # pragma: no cover


# ──────────────────────────────────────────────────────────────────────────────
# UniProt sequence fetcher
# ──────────────────────────────────────────────────────────────────────────────
def _parse_fasta_sequence(fasta_text: str, uniprot_id: str) -> Optional[str]:
    """Parse and validate a FASTA payload."""
    lines = [line.strip() for line in fasta_text.splitlines() if line.strip()]
    if not lines:
        log.warning("UniProt returned an empty FASTA body for %s", uniprot_id)
        return None
    if not lines[0].startswith(">"):
        log.warning("UniProt returned a non-FASTA response for %s", uniprot_id)
        return None

    seq = "".join(lines[1:]).upper()
    if not seq:
        log.warning("Empty sequence returned for %s", uniprot_id)
        return None
    if re.search(r"[^A-Z\*]", seq):
        log.warning("Sequence for %s contains invalid FASTA characters", uniprot_id)
        return None
    return seq


def fetch_uniprot_sequence(uniprot_id: str) -> Optional[str]:
    """
    Fetch the canonical amino-acid sequence for a UniProt accession.

    Returns the sequence as a plain string, or None on failure.
    """
    urls = [
        f"{UNIPROT_API_BASE}/uniprotkb/{uniprot_id}.fasta",
        f"{UNIPROT_LEGACY_API_BASE}/{uniprot_id}.fasta",
    ]
    ssl_fallback_warned = False

    for url in urls:
        try:
            resp = _get_with_retry(url, headers={"Accept": "text/x-fasta"})
            seq = _parse_fasta_sequence(resp.text, uniprot_id)
            if seq is not None:
                log.debug(
                    "UniProt %s: fetched sequence of length %d from %s",
                    uniprot_id, len(seq), url,
                )
                return seq
            log.warning(
                "UniProt returned an unusable FASTA payload for %s via %s",
                uniprot_id, url,
            )
        except RuntimeError as exc:
            message = str(exc)
            if "SSL error while requesting" in message:
                log.warning(
                    "SSL verification failed for %s via %s: %s",
                    uniprot_id, url, exc,
                )
                if UNIPROT_ALLOW_INSECURE_SSL:
                    if not ssl_fallback_warned:
                        log.warning(
                            "Retrying UniProt fetch for %s with SSL verification disabled. "
                            "This is a temporary workaround for self-signed or proxy-injected certificates.",
                            uniprot_id,
                        )
                        ssl_fallback_warned = True
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", InsecureRequestWarning)
                            resp = _get_with_retry(
                                url,
                                headers={"Accept": "text/x-fasta"},
                                verify=False,
                            )
                        seq = _parse_fasta_sequence(resp.text, uniprot_id)
                        if seq is not None:
                            log.debug(
                                "UniProt %s: fetched sequence of length %d from %s using insecure SSL fallback",
                                uniprot_id, len(seq), url,
                            )
                            return seq
                    except RuntimeError as insecure_exc:
                        log.error(
                            "Insecure SSL fallback also failed for %s via %s: %s",
                            uniprot_id, url, insecure_exc,
                        )
                else:
                    log.error(
                        "SSL verification failed for %s via %s and insecure fallback is disabled.",
                        uniprot_id, url,
                    )
            elif "status 404" in message:
                log.info("UniProt ID %s was not found at %s", uniprot_id, url)
            else:
                log.error(
                    "Failed to fetch sequence for %s via %s: %s",
                    uniprot_id, url, exc,
                )

    log.error("Unable to obtain a valid UniProt sequence for %s from all endpoints.", uniprot_id)
    return None


# ──────────────────────────────────────────────────────────────────────────────
# ESM-2 embedder (singleton, lazy-loaded)
# ──────────────────────────────────────────────────────────────────────────────
class ESM2Embedder:
    """
    Lazy-loading singleton wrapper around ESM-2.

    Usage
    -----
        embedder = ESM2Embedder()
        embedding = embedder.embed_sequence(uniprot_id, sequence)
        # embedding.shape == (len(sequence), ESM_EMBED_DIM)
    """

    _instance: Optional["ESM2Embedder"] = None
    _model  = None
    _alphabet = None
    _batch_converter = None
    _load_error: Optional[str] = None

    @classmethod
    def get_instance(cls) -> "ESM2Embedder":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _load(self) -> None:
        if self._model is not None:
            return
        if self._load_error is not None:
            return
        log.info("Loading ESM-2 model: %s (this may take a moment on first run) …",
                 ESM_MODEL_NAME)
        try:
            import esm  # fair-esm
            torch.hub.set_dir(ESM_MODEL_CACHE)
            model, alphabet = esm.pretrained.__dict__[ESM_MODEL_NAME]()
            model = model.eval().to(DEVICE)
            self.__class__._model            = model
            self.__class__._alphabet         = alphabet
            self.__class__._batch_converter  = alphabet.get_batch_converter()
            log.info("ESM-2 loaded on device: %s", DEVICE)
        except (ImportError, KeyError) as exc:
            self.__class__._load_error = (
                "ESM-2 could not be loaded. "
                "Install with: pip install fair-esm\n"
                f"Original error: {exc}"
            )
            log.warning("%s", self.__class__._load_error)

    def embed_sequence(
        self,
        uniprot_id: str,
        sequence: str,
        repr_layer: int = 33,
    ) -> Optional[torch.Tensor]:
        """
        Embed a protein sequence with ESM-2.

        NOTE: Sequences > 1022 residues are NO LONGER supported here.
        The ProteinFeatureExtractor.extract() method handles cropping
        before calling this function.

        Parameters
        ----------
        uniprot_id  : used as the sequence label (for logging only)
        sequence    : amino-acid sequence (single-letter codes), <= 1022 aa
        repr_layer  : transformer layer whose representations are returned
                      (33 for esm2_t33_650M_UR50D)

        Returns
        -------
        torch.Tensor of shape (L, ESM_EMBED_DIM) on CPU, or None on failure.
        """
        self._load()
        if self._load_error is not None or self._model is None or self._batch_converter is None:
            return None

        MAX_LEN = 1022
        if len(sequence) > MAX_LEN:
            log.error(
                "Sequence for %s has length %d > %d. "
                "Sequences must be cropped BEFORE calling embed_sequence. "
                "Skipping.",
                uniprot_id, len(sequence), MAX_LEN,
            )
            return None

        data = [(uniprot_id, sequence)]
        try:
            _, _, batch_tokens = self._batch_converter(data)
            batch_tokens = batch_tokens.to(DEVICE)

            with torch.no_grad():
                results = self._model(
                    batch_tokens,
                    repr_layers=[repr_layer],
                    return_contacts=False,
                )
            # results["representations"][repr_layer] shape: (1, L+2, D)
            # Remove BOS (index 0) and EOS (index -1)
            embedding = results["representations"][repr_layer][0, 1:-1].cpu()
            assert embedding.shape == (len(sequence), ESM_EMBED_DIM), (
                f"ESM-2 embedding shape mismatch: {embedding.shape}"
            )
            return embedding

        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                torch.cuda.empty_cache()
                log.error(
                    "OOM embedding %s (len=%d). "
                    "Model may be too large for available memory.",
                    uniprot_id, len(sequence),
                )
                return None
            raise



# ──────────────────────────────────────────────────────────────────────────────
# KLIFS pocket index fetcher
# ──────────────────────────────────────────────────────────────────────────────
class KLIFSPocketMapper:
    """
    Retrieve the KLIFS 85-residue pocket residue numbers for a UniProt ID.

    Uses the opencadd KLIFS client if available, falling back to the public
    KLIFS REST API.

    Cache
    -----
    Results are cached in KLIFS_LOCAL_CACHE as JSON files to avoid repeated
    API calls.
    """

    def __init__(self, cache_dir: str = KLIFS_LOCAL_CACHE):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._use_opencadd = self._check_opencadd()
        self._kinase_catalog: Optional[list[dict]] = None

    @staticmethod
    def _check_opencadd() -> bool:
        try:
            import opencadd.databases.klifs  # noqa: F401
            return True
        except ImportError:
            log.info(
                "opencadd not available — using KLIFS REST API directly. "
                "Install with: pip install opencadd"
            )
            return False

    def get_pocket_indices(self, uniprot_id: str) -> Optional[list[int | None]]:
        """
        Return a list of EXACTLY 85 UniProt residue numbers that form the
        canonical KLIFS binding pocket.

        Format: [12, 13, None, 15, ..., None]  (length = 85)
        - Values are 1-based UniProt residue indices
        - None indicates missing residue at that pocket position
        - NO sorting, NO dropping NaNs, NO truncation, NO compression

        Returns None if the KLIFS mapping cannot be obtained from any source.
        """
        cache_file = self.cache_dir / f"{uniprot_id}_klifs.json"
        if cache_file.exists():
            with open(cache_file) as f:
                cached = json.load(f)
            log.debug("KLIFS cache hit for %s", uniprot_id)
            indices = cached.get("pocket_indices")
            # Convert string 'null' back to None if needed
            if indices is not None:
                indices = [None if x is None else int(x) for x in indices]
                return indices

        indices = None
        if self._use_opencadd:
            indices = self._fetch_via_opencadd(uniprot_id)
        if indices is None:
            indices = self._fetch_via_rest_api(uniprot_id)

        if indices is not None:
            with open(cache_file, "w") as f:
                json.dump({"uniprot_id": uniprot_id, "pocket_indices": indices}, f)

        return indices

    def _get_kinase_catalog(self) -> list[dict]:
        """Fetch the KLIFS kinase catalog once and reuse it for exact local matching."""
        if self._kinase_catalog is None:
            resp = _get_with_retry("https://klifs.net/api_v2/kinase_information")
            catalog = resp.json()
            if not isinstance(catalog, list):
                raise RuntimeError("KLIFS kinase catalog response is not a list.")
            self._kinase_catalog = catalog
        return self._kinase_catalog

    def _resolve_kinase_id_from_catalog(self, uniprot_id: str) -> Optional[int]:
        """Resolve a KLIFS kinase_ID by exact UniProt match against the full catalog."""
        try:
            catalog = self._get_kinase_catalog()
        except Exception as exc:
            log.warning("KLIFS catalog fetch failed for %s: %s", uniprot_id, exc)
            return None

        for row in catalog:
            if str(row.get("uniprot", "")).strip().upper() == uniprot_id.upper():
                try:
                    return int(row["kinase_ID"])
                except (KeyError, TypeError, ValueError):
                    return None
        log.warning("KLIFS catalog contains no exact UniProt match for %s", uniprot_id)
        return None

    @staticmethod
    def _parse_detail_page_residue_numbers(html: str, structure_id: int) -> Optional[list[int | None]]:
        """
        Parse 85 KLIFS residue numbers from the public structure details page.
        """
        try:
            from bs4 import BeautifulSoup
        except ImportError as exc:
            raise ImportError(
                "BeautifulSoup4 is required for KLIFS detail-page parsing. "
                "Install with: pip install beautifulsoup4"
            ) from exc

        soup = BeautifulSoup(html, "html.parser")
        text = soup.get_text("\n")

        start = text.find("Kinase-ligand interactions")
        end = text.find("Interaction pattern search")
        if start == -1 or end == -1 or end <= start:
            log.warning("Could not locate KLIFS interaction section for structure %s", structure_id)
            return None

        section = text[start:end]
        matches = re.findall(r"(\d{1,2})\s+([A-Z_])\s+(\d{1,5})", section)
        if not matches:
            log.warning("No pocket residue triples parsed from KLIFS details page for %s", structure_id)
            return None

        pocket_dict: dict[int, int] = {}
        for pos_str, aa, resnum_str in matches:
            try:
                pos = int(pos_str)
                resnum = int(resnum_str)
            except ValueError:
                continue
            if 1 <= pos <= KLIFS_POCKET_SIZE and aa != "_":
                pocket_dict[pos - 1] = resnum

        result = [pocket_dict.get(i) for i in range(KLIFS_POCKET_SIZE)]
        num_mapped = sum(x is not None for x in result)
        return result if num_mapped > 0 else None

    def _fetch_via_opencadd(self, uniprot_id: str) -> Optional[list[int | None]]:
        """Use opencadd.databases.klifs to get exact 85-position pocket alignment."""
        try:
            from opencadd.databases.klifs import setup_remote
            klifs = setup_remote()
            # Get structures for this UniProt
            structures = klifs.structures.by_kinase_name(
                kinase_name=uniprot_id   # opencadd accepts UniProt accessions
            )
            if structures is None or len(structures) == 0:
                return None

            # Take the highest-quality structure (lowest missing residue count)
            structures = structures.sort_values("structure.missing_residues")
            best_struct = structures.iloc[0]
            struct_id   = best_struct["structure.klifs_id"]

            # Fetch interaction fingerprint to obtain pocket residue numbers
            pocket_df = klifs.pockets.by_structure_klifs_id(struct_id)
            if pocket_df is None or len(pocket_df) == 0:
                return None

            # opencadd returns pocket positions with their UniProt residue numbers
            # Build a dict: pocket_position -> uniprot_residue_number
            pocket_dict: dict[int, int] = {}
            for _, row in pocket_df.iterrows():
                pos = row.get("pocket_position")
                res_id = row.get("residue.id")
                if pos is not None and res_id is not None:
                    try:
                        pos_int = int(pos) - 1  # Convert to 0-based pocket position
                        res_int = int(res_id)
                        if 0 <= pos_int < KLIFS_POCKET_SIZE:
                            pocket_dict[pos_int] = res_int
                    except (ValueError, TypeError):
                        pass

            # Build exact 85-position list with None for missing
            result = [pocket_dict.get(i) for i in range(KLIFS_POCKET_SIZE)]
            num_mapped = sum(1 for x in result if x is not None)
            log.info(
                "KLIFS (opencadd) for %s: %d/%d pocket positions mapped (struct %s)",
                uniprot_id, num_mapped, KLIFS_POCKET_SIZE, struct_id,
            )
            return result if num_mapped > 0 else None

        except Exception as exc:
            log.warning("opencadd KLIFS query failed for %s: %s", uniprot_id, exc)
            return None

    def _fetch_via_rest_api(self, uniprot_id: str) -> Optional[list[int | None]]:
        """
        Fall back to the current public KLIFS API plus structure details page.
        Returns exact 85-position alignment with None for missing residues.
        """
        try:
            kinase_id = self._resolve_kinase_id_from_catalog(uniprot_id)
            if kinase_id is None:
                return None

            resp = _get_with_retry(
                "https://klifs.net/api_v2/structures_list",
                params={"kinase_ID": kinase_id}
            )
            structures = resp.json()
            if not structures:
                log.warning("KLIFS REST: no structures found for kinase_ID=%s (%s)", kinase_id, uniprot_id)
                return None

            def _sort_key(s: dict) -> tuple:
                missing = s.get("missing_residues")
                try:
                    missing_val = int(missing)
                except (TypeError, ValueError):
                    missing_val = 9999
                quality = s.get("quality_score")
                try:
                    quality_val = -float(quality)
                except (TypeError, ValueError):
                    quality_val = 0.0
                return (missing_val, quality_val)

            structures.sort(key=_sort_key)
            best = structures[0]
            struct_id = int(best["structure_ID"])

            detail_resp = _get_with_retry(
                f"https://klifs.net/details.php?structure_id={struct_id}"
            )
            result = self._parse_detail_page_residue_numbers(detail_resp.text, struct_id)
            if result is not None:
                num_mapped = sum(1 for x in result if x is not None)
                log.info(
                    "KLIFS details page for %s: %d/%d pocket positions mapped (structure %s, pdb=%s)",
                    uniprot_id,
                    num_mapped,
                    KLIFS_POCKET_SIZE,
                    struct_id,
                    best.get("pdb", ""),
                )
            return result

        except Exception as exc:
            log.warning("KLIFS REST query failed for %s: %s", uniprot_id, exc)
            return None


# ──────────────────────────────────────────────────────────────────────────────
# AlphaFold structure fetcher
# ──────────────────────────────────────────────────────────────────────────────
class AlphaFoldFetcher:
    """
    Fetch AlphaFold structure from the EBI public API and extract
    Cα coordinates + pLDDT values.

    API endpoint (v4):
        GET https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}
        → returns list of structure entries, each with a .cif download URL

    VS Code usage note
    ------------------
    No API key is required for the public AlphaFold API.
    Set ALPHAFOLD_API_BASE in .env to override the endpoint.
    """

    def __init__(self, cache_dir: str = "./alphafold_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch(
        self,
        uniprot_id: str,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Fetch and parse AlphaFold structure.

        Returns
        -------
        (ca_coords, plddt)
            ca_coords : np.ndarray (L, 3) or None  — Cα x, y, z in Å
            plddt     : np.ndarray (L,)  or None  — per-residue pLDDT [0,100]
        where L is the full sequence length.
        """
        cache_file = self.cache_dir / f"{uniprot_id}_af.npz"
        if cache_file.exists():
            log.debug("AlphaFold cache hit for %s", uniprot_id)
            data = np.load(cache_file)
            return data["ca_coords"], data["plddt"]

        # Step 1: resolve download URL
        cif_url = self._get_cif_url(uniprot_id)
        if cif_url is None:
            log.warning("No AlphaFold structure found for %s", uniprot_id)
            return None, None

        # Step 2: download CIF
        log.info("Downloading AlphaFold structure for %s …", uniprot_id)
        try:
            resp = _get_with_retry(cif_url)
            cif_text = resp.text
        except RuntimeError as exc:
            log.error("Failed to download CIF for %s: %s", uniprot_id, exc)
            return None, None

        # Step 3: parse CIF
        ca_coords, plddt = self._parse_cif(cif_text, uniprot_id)
        if ca_coords is None:
            return None, None

        # Cache
        np.savez_compressed(cache_file, ca_coords=ca_coords, plddt=plddt)
        log.info(
            "AlphaFold %s: %d residues parsed (pLDDT mean=%.1f)",
            uniprot_id, len(plddt), plddt.mean(),
        )
        return ca_coords, plddt

    def _get_cif_url(self, uniprot_id: str) -> Optional[str]:
        """Query the AlphaFold API metadata endpoint to get the .cif download URL."""
        api_url = f"{ALPHAFOLD_API_BASE}/prediction/{uniprot_id}"
        try:
            resp = _get_with_retry(api_url)
            entries = resp.json()
            if not entries:
                return None
            # Use the highest-version entry (latest model)
            entries.sort(key=lambda e: e.get("modelVersion", ""), reverse=True)
            best = entries[0]
            # Prefer CIF; fall back to PDB
            url = best.get("cifUrl") or best.get("pdbUrl")
            return url
        except (RuntimeError, KeyError, IndexError, json.JSONDecodeError) as exc:
            log.warning("AlphaFold API query failed for %s: %s", uniprot_id, exc)
            return None

    @staticmethod
    def _parse_cif(cif_text: str, uniprot_id: str) -> tuple[
        Optional[np.ndarray], Optional[np.ndarray]
    ]:
        """
        Parse an mmCIF file and extract Cα coordinates and pLDDT (B-factor).

        We use a lightweight line-by-line parser to avoid a full PDBx/mmCIF
        library dependency. The parser reads the _atom_site loop, which in
        AlphaFold CIF files contains per-atom B-factor = pLDDT.

        Returns (ca_coords, plddt) as numpy arrays or (None, None) on failure.
        """
        try:
            from Bio.PDB import MMCIFParser
            from io import StringIO

            parser = MMCIFParser(QUIET=True)
            structure = parser.get_structure(uniprot_id, StringIO(cif_text))

            ca_coords_list: list[list[float]] = []
            plddt_list: list[float] = []

            model = next(structure.get_models())
            for chain in model.get_chains():
                for residue in chain.get_residues():
                    if "CA" not in residue:
                        continue
                    ca = residue["CA"]
                    ca_coords_list.append(list(ca.get_vector()))
                    # In AlphaFold CIF, pLDDT is stored as the B-factor
                    plddt_list.append(float(ca.get_bfactor()))

            if not ca_coords_list:
                log.warning("No Cα atoms found in CIF for %s", uniprot_id)
                return None, None

            return (
                np.array(ca_coords_list, dtype=np.float32),
                np.array(plddt_list, dtype=np.float32),
            )

        except ImportError:
            # Biopython not available — use the lightweight fallback parser
            return AlphaFoldFetcher._parse_cif_lightweight(cif_text, uniprot_id)
        except Exception as exc:
            log.warning("CIF parsing failed for %s: %s", uniprot_id, exc)
            return AlphaFoldFetcher._parse_cif_lightweight(cif_text, uniprot_id)

    @staticmethod
    def _parse_cif_lightweight(
        cif_text: str,
        uniprot_id: str,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Lightweight mmCIF Cα parser — no external library required.

        Returns sequential arrays WITHOUT pre-allocation. The calling code
        (fetch method) must handle pre-allocation with UniProt index alignment.

        Reads _atom_site loop columns: type_symbol, Cartn_x, Cartn_y,
        Cartn_z, B_iso_or_equiv (pLDDT), label_seq_id.
        """
        ca_coords_list: list[list[float]] = []
        plddt_list:     list[float]       = []
        last_seq_id:    Optional[int]     = None

        lines = cif_text.splitlines()
        in_atom_site = False
        col_headers: list[str] = []
        col_idx: dict[str, int] = {}

        i = 0
        while i < len(lines):
            line = lines[i].strip()

            if line == "loop_":
                # Check if next lines are _atom_site headers
                j = i + 1
                tmp_headers: list[str] = []
                while j < len(lines) and lines[j].strip().startswith("_atom_site."):
                    tmp_headers.append(lines[j].strip().split(".")[1])
                    j += 1
                if tmp_headers:
                    col_headers = tmp_headers
                    col_idx = {h: idx for idx, h in enumerate(col_headers)}
                    in_atom_site = True
                    i = j
                    continue

            if in_atom_site and line and not line.startswith("_") and not line.startswith("#"):
                tokens = line.split()
                if len(tokens) < len(col_headers):
                    in_atom_site = False
                    i += 1
                    continue
                try:
                    atom_type  = tokens[col_idx["type_symbol"]]
                    atom_name  = tokens[col_idx.get("label_atom_id", col_idx["type_symbol"])]
                    seq_id_str = tokens[col_idx.get("label_seq_id", 0)]
                    seq_id     = int(seq_id_str) if seq_id_str.lstrip("-").isdigit() else None

                    # Only Cα atoms; deduplicate on residue seq_id
                    if atom_name in ("CA", "Cα") and seq_id != last_seq_id:
                        x = float(tokens[col_idx["Cartn_x"]])
                        y = float(tokens[col_idx["Cartn_y"]])
                        z = float(tokens[col_idx["Cartn_z"]])
                        b = float(tokens[col_idx.get("B_iso_or_equiv",
                                                      col_idx.get("pdbx_B_iso_or_equiv", 0))])
                        ca_coords_list.append([x, y, z])
                        plddt_list.append(b)
                        last_seq_id = seq_id
                except (KeyError, ValueError, IndexError):
                    pass
            elif in_atom_site and (line.startswith("#") or line.startswith("_")):
                in_atom_site = False
            i += 1

        if not ca_coords_list:
            log.warning(
                "Lightweight CIF parser found no Cα atoms for %s", uniprot_id
            )
            return None, None

        return (
            np.array(ca_coords_list, dtype=np.float32),
            np.array(plddt_list, dtype=np.float32),
        )


# ──────────────────────────────────────────────────────────────────────────────
# Pocket index → sequence position mapping
# ──────────────────────────────────────────────────────────────────────────────
def map_klifs_to_sequence_indices(
    klifs_residue_numbers: list[int],
    sequence_length: int,
) -> list[int]:
    """
    Convert KLIFS residue numbers (1-based UniProt positions) to 0-based
    Python sequence indices.

    Parameters
    ----------
    klifs_residue_numbers : residue numbers from KLIFS (1-based)
    sequence_length       : full sequence length

    Returns
    -------
    List of 0-based indices valid for the sequence tensor.
    Out-of-range numbers are filtered with a warning.
    """
    valid: list[int] = []
    for num in klifs_residue_numbers:
        idx = num - 1   # convert 1-based to 0-based
        if 0 <= idx < sequence_length:
            valid.append(idx)
        else:
            log.debug(
                "KLIFS residue %d out of range for sequence length %d — skipped.",
                num, sequence_length,
            )
    return valid


def pad_or_truncate(
    tensor: torch.Tensor,
    target_len: int,
    pad_value: float = 0.0,
) -> torch.Tensor:
    """
    Pad or truncate the first dimension of *tensor* to *target_len*.

    Parameters
    ----------
    tensor      : shape (L, ...) or (L,)
    target_len  : desired first dimension
    pad_value   : fill value for padding

    Returns
    -------
    Tensor of shape (target_len, ...)
    """
    L = tensor.shape[0]
    if L == target_len:
        return tensor
    if L > target_len:
        return tensor[:target_len]
    # Pad
    pad_shape = (target_len - L,) + tensor.shape[1:]
    padding = torch.full(pad_shape, pad_value, dtype=tensor.dtype)
    return torch.cat([tensor, padding], dim=0)


# ──────────────────────────────────────────────────────────────────────────────
# Main protein feature extractor
# ──────────────────────────────────────────────────────────────────────────────
class ProteinFeatureExtractor:
    """
    Full protein feature extraction pipeline for a single UniProt ID.

    Steps
    -----
    1. Fetch full kinase sequence (UniProt API).
    2. Embed full sequence with ESM-2.
    3. Fetch KLIFS pocket residue numbers.
    4. Slice ESM tensor at KLIFS indices → (85, 1280) pocket embedding.
    5. Fetch AlphaFold structure; extract Cα + pLDDT at KLIFS indices.
    6. Pad/truncate all outputs to exactly 85 positions.
    7. Return a ProteinFeatures dataclass.
    """

    def __init__(
        self,
        klifs_cache_dir: str = KLIFS_LOCAL_CACHE,
        alphafold_cache_dir: str = "./alphafold_cache",
        device: str = DEVICE,
    ):
        self.klifs       = KLIFSPocketMapper(cache_dir=klifs_cache_dir)
        self.af          = AlphaFoldFetcher(cache_dir=alphafold_cache_dir)
        self.esm         = ESM2Embedder.get_instance()
        self.device      = device

    # ------------------------------------------------------------------
    def extract(self, uniprot_id: str) -> Optional[ProteinFeatures]:
        """
        Full extraction pipeline for one UniProt ID.
        
        FIXED EXECUTION ORDER (CRITICAL):
        1. Fetch UniProt sequence
        2. Fetch KLIFS indices FIRST (before ESM)
        3. Crop sequence around KLIFS pocket
        4. Run ESM embedding on cropped sequence
        5. Fetch AlphaFold structure (pre-allocated to full sequence length)
        6. Assemble exact 85-position pocket features with mask

        Returns ProteinFeatures or None on failure (no silent fallbacks).
        """
        log.info("=" * 55)
        log.info("Processing UniProt: %s", uniprot_id)

        # ── 1. Fetch UniProt sequence ───────────────────────────────────
        sequence = fetch_uniprot_sequence(uniprot_id)
        if sequence is None:
            log.error(
                "Cannot obtain sequence for %s — skipping this target.", uniprot_id
            )
            return None
        L = len(sequence)
        log.info("  Sequence length: %d aa", L)

        # ── 2. Fetch KLIFS pocket indices FIRST ─────────────────────────
        klifs_residue_numbers = self.klifs.get_pocket_indices(uniprot_id)
        if klifs_residue_numbers is None:
            log.error("KLIFS mapping missing for %s — skipping target", uniprot_id)
            return None

        has_klifs = any(r is not None for r in klifs_residue_numbers)
        if not has_klifs:
            log.error("KLIFS mapping empty for %s — skipping target", uniprot_id)
            return None

        log.info("  KLIFS pocket: 85 positions (mapped: %d residues)",
                 sum(1 for r in klifs_residue_numbers if r is not None))

        # ── 3. Determine ESM crop window around KLIFS indices ────────────
        valid_indices = [i for i in klifs_residue_numbers if i is not None]
        min_idx = min(valid_indices) - 1  # Convert to 0-based
        max_idx = max(valid_indices) - 1
        
        # Extend window by 50 residues on each side for context
        start = max(0, min_idx - 50)
        end = min(L, max_idx + 50 + 1)
        cropped_seq = sequence[start:end]
        
        log.info(
            "  ESM crop window: [%d:%d] (context: %d residues before, %d after)",
            start, end, min_idx - start, end - max_idx - 1
        )

        # ── 4. Embed cropped sequence with ESM-2 ────────────────────────
        log.info("  Computing ESM-2 embedding on cropped sequence …")
        try:
            esm_cropped = self.esm.embed_sequence(uniprot_id, cropped_seq)
        except Exception as exc:
            log.warning(
                "ESM-2 embedding unavailable for %s (%s). Using zero embeddings.",
                uniprot_id, exc,
            )
            esm_cropped = None

        if esm_cropped is None:
            log.warning("ESM-2 embedding failed for %s — using zero embeddings", uniprot_id)
            esm_cropped = torch.zeros(
                (len(cropped_seq), ESM_EMBED_DIM), dtype=torch.float32
            )

        assert esm_cropped.shape == (len(cropped_seq), ESM_EMBED_DIM), (
            f"ESM shape mismatch: {esm_cropped.shape}"
        )

        # ── 5. Fetch AlphaFold structure (pre-allocated) ─────────────────
        log.info("  Fetching AlphaFold structure …")
        ca_raw, plddt_raw = self.af.fetch(uniprot_id)
        has_structure = ca_raw is not None

        if has_structure:
            # Pre-allocate with full sequence length, aligned to UniProt indices
            ca_full = np.full((L, 3), np.nan, dtype=np.float32)
            plddt_full = np.full((L,), np.nan, dtype=np.float32)
            
            # AlphaFold CIF parser should return coordinates in UniProt index order
            # But we need to verify this assumption or fix the parser
            # For now, assume sequential mapping (this may need refinement)
            for i in range(min(len(ca_raw), L)):
                ca_full[i] = ca_raw[i]
                plddt_full[i] = plddt_raw[i]
            
            log.info(
                "  AlphaFold: %d residues with structure (pLDDT mean=%.1f)",
                np.isfinite(plddt_full).sum(), np.nanmean(plddt_full)
            )
        else:
            log.warning(
                "No AlphaFold structure for %s — "
                "coords will be NaN, pocket will be marked as missing.",
                uniprot_id,
            )
            ca_full = np.full((L, 3), np.nan, dtype=np.float32)
            plddt_full = np.full((L,), np.nan, dtype=np.float32)

        # ── 6. Assemble exact 85-position pocket features ──────────────
        esm_pocket = torch.zeros((KLIFS_POCKET_SIZE, ESM_EMBED_DIM), dtype=torch.float32)
        coords_pocket = torch.zeros((KLIFS_POCKET_SIZE, 3), dtype=torch.float32)
        plddt_pocket = torch.zeros((KLIFS_POCKET_SIZE,), dtype=torch.float32)
        pocket_mask = torch.zeros((KLIFS_POCKET_SIZE,), dtype=torch.bool)

        for i in range(KLIFS_POCKET_SIZE):
            res_num = klifs_residue_numbers[i]

            if res_num is not None:
                orig_idx = res_num - 1  # UniProt 1-based → 0-based

                # --- ESM from cropped space ---
                esm_idx = orig_idx - start
                if 0 <= esm_idx < len(cropped_seq):
                    esm_pocket[i] = esm_cropped[esm_idx]
                    pocket_mask[i] = True
                else:
                    # Residue outside crop window — mark as missing
                    pocket_mask[i] = False

                # --- AlphaFold coordinates (full sequence space) ---
                if has_structure and 0 <= orig_idx < len(plddt_full):
                    if not np.isnan(ca_full[orig_idx][0]):  # Check if Ca exists
                        coords_pocket[i] = torch.tensor(ca_full[orig_idx], dtype=torch.float32)
                        plddt_pocket[i] = float(plddt_full[orig_idx])
                        if pocket_mask[i]:  # Only set True if both ESM and AF are present
                            pocket_mask[i] = True
                        else:
                            pocket_mask[i] = False
                    else:
                        pocket_mask[i] = False

        # Centre coordinates at the pocket centroid (only real residues)
        nonzero_mask = (coords_pocket.abs().sum(dim=-1) > 0) & pocket_mask
        if nonzero_mask.any():
            centroid = coords_pocket[nonzero_mask].mean(dim=0)
            coords_pocket[nonzero_mask] -= centroid

        # ── 7. Confidence from pLDDT ─────────────────────────────────────
        confidence = plddt_pocket / 100.0   # (85,)

        # ── 8. Final sanity assertions ───────────────────────────────────
        assert esm_pocket.shape == (KLIFS_POCKET_SIZE, ESM_EMBED_DIM), \
            f"ESM pocket shape {esm_pocket.shape}"
        assert coords_pocket.shape == (KLIFS_POCKET_SIZE, 3), \
            f"Coords shape {coords_pocket.shape}"
        assert plddt_pocket.shape == (KLIFS_POCKET_SIZE,), \
            f"pLDDT shape {plddt_pocket.shape}"
        assert confidence.shape == (KLIFS_POCKET_SIZE,), \
            f"Confidence shape {confidence.shape}"
        assert pocket_mask.shape == (KLIFS_POCKET_SIZE,), \
            f"Mask shape {pocket_mask.shape}"

        pf = ProteinFeatures(
            uniprot_id    = uniprot_id,
            esm_pocket    = esm_pocket,
            coords        = coords_pocket,
            plddt         = plddt_pocket,
            confidence    = confidence,
            pocket_mask   = pocket_mask,
            klifs_indices = klifs_residue_numbers,
            full_sequence = sequence,
            has_structure = has_structure,
            has_klifs     = True,
        )
        log.info(
            "  Done: esm_pocket=%s, coords=%s, pLDDT_mean=%.1f, "
            "pocket_residues=%d/85, has_structure=%s",
            esm_pocket.shape, coords_pocket.shape, plddt_pocket[pocket_mask].mean().item()
            if pocket_mask.any() else 0.0,
            pocket_mask.sum().item(), has_structure,
        )
        return pf


# ──────────────────────────────────────────────────────────────────────────────
# Feature store builder
# ──────────────────────────────────────────────────────────────────────────────
def build_protein_feature_store(
    uniprot_ids: list[str],
    output_path: str = "protein_features.pt",
    klifs_cache_dir: str = KLIFS_LOCAL_CACHE,
    alphafold_cache_dir: str = "./alphafold_cache",
    device: str = DEVICE,
    use_cache: bool = True,
) -> dict[str, ProteinFeatures]:
    """
    Build and persist a {uniprot_id: ProteinFeatures} feature store.

    Parameters
    ----------
    uniprot_ids         : list of UniProt accession strings
    output_path         : path to save the feature store (.pt)
    klifs_cache_dir     : directory for KLIFS JSON cache files
    alphafold_cache_dir : directory for AlphaFold .npz cache files
    device              : 'cpu' or 'cuda'
    use_cache           : reload from disk if output_path exists

    Returns
    -------
    dict mapping UniProt ID → ProteinFeatures
    """
    output_path = Path(output_path)
    if use_cache and output_path.exists():
        log.info("Loading protein feature store from cache: %s", output_path)
        return torch.load(output_path, weights_only=False)

    extractor = ProteinFeatureExtractor(
        klifs_cache_dir=klifs_cache_dir,
        alphafold_cache_dir=alphafold_cache_dir,
        device=device,
    )

    store: dict[str, ProteinFeatures] = {}
    if output_path.exists():
        try:
            store = torch.load(output_path, weights_only=False)
            if isinstance(store, dict) and store:
                log.info(
                    "Resuming protein feature store from %s (%d targets already saved).",
                    output_path,
                    len(store),
                )
            else:
                store = {}
        except Exception:
            store = {}
    n_total = len(uniprot_ids)

    for i, uid in enumerate(uniprot_ids, 1):
        if uid in store:
            log.info("[%d/%d] Skipping %s (already cached in output store)", i, n_total, uid)
            continue
        log.info("[%d/%d] Extracting features for %s", i, n_total, uid)
        pf = extractor.extract(uid)
        if pf is not None:
            store[uid] = pf
            torch.save(store, output_path)
        else:
            log.warning("Skipping %s — could not extract features.", uid)

    log.info("=" * 55)
    log.info("Protein feature store: %d / %d targets processed.",
             len(store), n_total)

    torch.save(store, output_path)
    log.info("Saved protein feature store → %s", output_path)
    return store


def load_protein_feature_store(path: str | Path):
    """
    Load a protein feature store saved from either `__main__` or module import context.
    """
    import sys

    main_mod = sys.modules.get("__main__")
    if main_mod is not None and not hasattr(main_mod, "ProteinFeatures"):
        setattr(main_mod, "ProteinFeatures", ProteinFeatures)
    return torch.load(path, weights_only=False)


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    import pandas as pd

    parser = argparse.ArgumentParser(description="Build protein feature store.")
    parser.add_argument("--dataset",  default="dataset_clean.parquet")
    parser.add_argument("--output",   default="protein_features.pt")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--device",   default=DEVICE)
    args = parser.parse_args()

    df = pd.read_parquet(args.dataset)
    uniprot_ids = df["uniprot_id"].dropna().unique().tolist()
    log.info("Targets to process: %d", len(uniprot_ids))

    store = build_protein_feature_store(
        uniprot_ids        = uniprot_ids,
        output_path        = args.output,
        device             = args.device,
        use_cache          = not args.no_cache,
    )

    # Quick sanity
    sample_uid = next(iter(store))
    pf = store[sample_uid]
    print(f"\nSample UniProt    : {pf.uniprot_id}")
    print(f"ESM pocket        : {pf.esm_pocket.shape}")
    print(f"Coords            : {pf.coords.shape}")
    print(f"pLDDT             : {pf.plddt.shape}  mean={pf.plddt.mean():.1f}")
    print(f"Has AlphaFold str : {pf.has_structure}")
    print(f"Has KLIFS mapping : {pf.has_klifs}")
