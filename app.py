"""
app.py
======
Main entry point for the kinase–ligand IC50 prediction pipeline.

Pipeline stages
---------------
  Stage 1  — Dataset Builder      (module1_dataset_builder)
  Stage 5  — Model Definitions    (module5_models)
  Stage 5b — DataLoaders          (module5b_dataloaders)
  Stage 7  — Uncertainty QA       (module7_uncertainty)
  Stage 9  — Experiment Runner    (module9_experiments)
  Export   — Results Exporter     (results_exporter)

Usage examples
--------------
  # Run the full pipeline end-to-end
  python app.py --mode full

  # Only build / refresh the dataset
  python app.py --mode dataset

  # Train a single model config across multiple seeds
  python app.py --mode train --config full_model --seeds 42 52 62

  # Run all ablation experiments (honours a 36-hour budget)
  python app.py --mode experiments --seeds 42 52 62 --epochs 100

  # Uncertainty quantification on a trained ensemble
  python app.py --mode uncertainty --config full_model --seeds 42 52 62

  # Export results to a formatted Excel workbook
  python app.py --mode export

  # List all available model configuration IDs
  python app.py --list-configs

  # Fast debug run (2 epochs, 3 configs, no GPU required)
  python app.py --mode experiments --fast
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("app")

# ──────────────────────────────────────────────────────────────────────────────
# Default paths / hyper-parameters
# ──────────────────────────────────────────────────────────────────────────────
DEFAULT_EXCEL          = "ML.xlsx"
DEFAULT_DATASET        = "dataset_clean.parquet"
DEFAULT_PROT_STORE     = "protein_features.pt"
DEFAULT_LIG_STORE      = "ligand_features"
DEFAULT_CHECKPOINT_DIR = "./checkpoints"
DEFAULT_RESULTS_DIR    = "./results"
DEFAULT_OUTPUT_XLSX    = "pipeline_results.xlsx"
DEFAULT_SEEDS          = [42, 52, 62]
DEFAULT_EPOCHS         = 100
DEFAULT_BATCH_SIZE     = 32
DEFAULT_LR             = 3e-4
DEFAULT_THRESHOLD      = 7.0        # pIC50 active/inactive split for EF1%


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def _hms(seconds: float) -> str:
    h, r = divmod(int(seconds), 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}h {m:02d}m {s:02d}s"


def _banner(title: str) -> None:
    bar = "=" * 65
    log.info(bar)
    log.info("  %s", title)
    log.info(bar)


# ──────────────────────────────────────────────────────────────────────────────
# Stage 1 — Dataset builder
# ──────────────────────────────────────────────────────────────────────────────
def run_dataset(args: argparse.Namespace) -> None:
    """Build (or refresh) the kinase–ligand IC50 dataset."""
    _banner("STAGE 1 — Dataset Builder")

    from module1_dataset_builder import build_dataset

    t0 = time.time()
    df = build_dataset(
        excel_path             = args.excel,
        output_path            = args.dataset,
        max_workers            = args.workers,
        use_cache              = not args.no_cache,
        min_actives            = args.min_actives,
        min_inactives          = args.min_inactives,
        classification_mode    = args.classification_mode,
        active_cutoff_nm       = args.active_cutoff_nm,
        inactive_cutoff_nm     = args.inactive_cutoff_nm,
        binary_threshold_pic50 = args.binary_threshold_pic50,
    )

    elapsed = time.time() - t0
    log.info("Dataset built in %s", _hms(elapsed))
    log.info("  Records   : %d", len(df))
    log.info("  Kinases   : %d", df["uniprot_id"].nunique())
    log.info("  Molecules : %d", df["inchikey"].nunique())
    log.info("  Actives   : %d", (df["label"] == "active").sum())
    log.info("  Inactives : %d", (df["label"] == "inactive").sum())
    log.info("  pIC50     : [%.2f, %.2f]", df["pIC50"].min(), df["pIC50"].max())


# ──────────────────────────────────────────────────────────────────────────────
# Stage 5/5b — Validate models & dataloaders
# ──────────────────────────────────────────────────────────────────────────────
def run_validate_models(args: argparse.Namespace) -> None:
    """Instantiate every model configuration and run a forward-pass smoke test."""
    _banner("STAGE 5 — Model & DataLoader Validation")

    import torch
    from module5_models import (
        ALL_CONFIG_IDS,
        ATOM_FEAT_DIM,
        BOND_FEAT_DIM,
        PHYSCHEM_DIM,
        build_model,
    )

    configs = _resolve_configs(args)
    errors: list[tuple[str, str]] = []

    B, N = 2, 20
    total = B * N
    batch_vec = torch.cat([
        torch.full((N,), b, dtype=torch.long) for b in range(B)
    ])
    fake_batch = {
        "x":            torch.randn(total, ATOM_FEAT_DIM),
        "edge_index":   torch.randint(0, total, (2, total * 2)),
        "edge_attr":    torch.randn(total * 2, BOND_FEAT_DIM),
        "batch":        batch_vec,
        "physchem":     torch.randn(B, PHYSCHEM_DIM),
        "esm_pocket":   torch.randn(B, 85, 1280),
        "confidence":   torch.rand(B, 85),
        "protein_mask": torch.zeros(B, 85, dtype=torch.bool),
    }

    for cid in configs:
        try:
            model = build_model(cid)
            model.eval()
            with torch.no_grad():
                if cid == "generative_extension":
                    mu, lv, _ = model(fake_batch, return_cvae=True)
                elif model.cfg.task_type == "classification":
                    out = model(fake_batch)
                    assert out.shape == (B, 1)
                else:
                    mu, lv = model(fake_batch)
                    assert mu.shape == (B, 1)
            log.info("  ✓  %s", cid)
        except Exception as exc:
            errors.append((cid, str(exc)))
            log.error("  ✗  %s  →  %s", cid, exc)

    if errors:
        log.error("%d / %d configs FAILED", len(errors), len(configs))
        for cid, err in errors:
            log.error("    %s: %s", cid, err)
        sys.exit(1)
    else:
        log.info("All %d model configs passed smoke test ✓", len(configs))

    # --- DataLoader smoke test (only if dataset exists) ---
    dataset_path = Path(args.dataset)
    if dataset_path.exists():
        log.info("DataLoader smoke test …")
        from module5b_dataloaders import make_dataloaders
        try:
            train_dl, val_dl, test_dl = make_dataloaders(
                dataset_path       = str(dataset_path),
                protein_store_path = args.prot_store,
                ligand_store_path  = args.lig_store if Path(args.lig_store).exists() else None,
                batch_size         = args.batch_size,
                num_workers        = 0,
                scaffold_split     = True,
                random_state       = 42,
            )
            log.info(
                "  DataLoaders: train=%d batches | val=%d | test=%d",
                len(train_dl), len(val_dl), len(test_dl),
            )
        except Exception as exc:
            log.warning("DataLoader test skipped: %s", exc)
    else:
        log.info("Dataset not found at %s — skipping DataLoader test.", dataset_path)


# ──────────────────────────────────────────────────────────────────────────────
# Stage 9 — Experiments
# ──────────────────────────────────────────────────────────────────────────────
def run_experiments(args: argparse.Namespace) -> None:
    """Train all model configurations and run full evaluation."""
    _banner("STAGE 9 — Experiment Runner")

    from module9_experiments import (
        ExperimentConfig,
        run_time_bounded_ablation,
    )

    # module6 is a dependency of module9; import TrainConfig from there
    try:
        from module6_training import TrainConfig, DEVICE
    except ImportError:
        log.error(
            "module6_training not found. "
            "Please ensure module6_training.py is present alongside app.py."
        )
        sys.exit(1)

    configs = _resolve_configs(args)

    train_cfg = TrainConfig(
        seeds          = args.seeds,
        epochs         = 2 if args.fast else args.epochs,
        batch_size     = args.batch_size,
        lr             = args.lr,
        checkpoint_dir = args.checkpoint_dir,
    )

    exp_cfg = ExperimentConfig(
        config_ids     = configs,
        seeds          = args.seeds,
        train_cfg      = train_cfg,
        checkpoint_dir = args.checkpoint_dir,
        results_dir    = args.results_dir,
        threshold      = args.threshold,
        device         = _get_device(args),
        skip_training  = args.skip_training,
        run_pairwise   = not args.no_pairwise,
        fast_debug     = args.fast,
    )

    t0 = time.time()
    results = run_time_bounded_ablation(
        dataset_path    = args.dataset,
        lig_store_path  = args.lig_store,
        prot_store_path = args.prot_store,
        exp_cfg         = exp_cfg,
    )
    log.info("Experiments completed in %s", _hms(time.time() - t0))

    # Surface top-3 configs by Spearman
    results_df = results.get("results_df")
    if results_df is not None and not results_df.empty and "spearman_mean" in results_df.columns:
        top = results_df.sort_values("spearman_mean", ascending=False).head(3)
        log.info("Top 3 configs by Spearman ρ:")
        for _, row in top.iterrows():
            log.info(
                "  %-50s  ρ=%.4f ± %.4f",
                row["config_id"],
                row.get("spearman_mean", float("nan")),
                row.get("spearman_std",  float("nan")),
            )


# ──────────────────────────────────────────────────────────────────────────────
# Stage 7 — Uncertainty quantification
# ──────────────────────────────────────────────────────────────────────────────
def run_uncertainty(args: argparse.Namespace) -> None:
    """Load a trained ensemble and compute decomposed uncertainty estimates."""
    _banner("STAGE 7 — Uncertainty Quantification")

    try:
        from module6_training import (
            KinaseLigandDataset,
            collate_fn,
            load_saved_split_indices,
            DEVICE,
        )
    except ImportError:
        log.error("module6_training not found. Required for uncertainty mode.")
        sys.exit(1)

    from module7_uncertainty import (
        compute_calibration_metrics,
        load_ensemble,
        reliability_diagram_data,
        uncertainty_ranked_hits,
    )
    from torch.utils.data import DataLoader, Subset

    configs = _resolve_configs(args)
    device  = _get_device(args)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    for config_id in configs:
        log.info("Uncertainty → %s  (seeds=%s)", config_id, args.seeds)
        try:
            ensemble = load_ensemble(
                config_id      = config_id,
                seeds          = args.seeds,
                checkpoint_dir = args.checkpoint_dir,
                device         = device,
            )

            # Re-use the test split from the first seed's checkpoint
            test_idx = load_saved_split_indices(
                config_id, args.seeds[0], args.checkpoint_dir
            )

            # Build dataset & loader
            try:
                from module2_feature_engineering import load_ligand_feature_store
                from module3_protein_features import load_protein_feature_store

                lig_store  = load_ligand_feature_store(args.lig_store)
                prot_store = load_protein_feature_store(args.prot_store)
                import pandas as pd
                df      = pd.read_parquet(args.dataset)
                dataset = KinaseLigandDataset(df, lig_store, prot_store)
            except Exception as e:
                log.warning("Could not build full dataset (%s); trying module5b path.", e)
                from module5b_dataloaders import KinaseLigandDataset as KLD5b
                dataset = KLD5b(
                    dataset_path       = args.dataset,
                    protein_store_path = args.prot_store,
                    ligand_store_path  = args.lig_store,
                )

            test_ds     = Subset(dataset, test_idx)
            test_loader = DataLoader(
                test_ds,
                batch_size  = 128,
                shuffle     = False,
                collate_fn  = collate_fn,
                num_workers = 0,
            )

            result = ensemble.predict_loader(test_loader)

            # Calibration metrics
            cal = compute_calibration_metrics(result)
            log.info(
                "  Spearman(|err|,σ)=%.3f  Coverage@95=%.3f  ECE=%.3f",
                cal["spearman_err_sigma"],
                cal["coverage_95"],
                cal["ece"],
            )

            # Save artefacts
            stem = f"uncertainty_{config_id}"
            result.to_dataframe().to_csv(
                results_dir / f"{stem}_predictions.csv", index=False
            )
            reliability_diagram_data(result).to_csv(
                results_dir / f"{stem}_reliability.csv", index=False
            )

            hits = uncertainty_ranked_hits(result, top_k=50, min_pred=args.threshold)
            hits.to_csv(results_dir / f"{stem}_hits.csv", index=False)

            log.info(
                "  Saved: %s_predictions.csv | %s_reliability.csv | %s_hits.csv",
                stem, stem, stem,
            )

        except Exception as exc:
            log.error("Uncertainty failed for %s: %s", config_id, exc, exc_info=True)


# ──────────────────────────────────────────────────────────────────────────────
# Export — Results workbook
# ──────────────────────────────────────────────────────────────────────────────
def run_export(args: argparse.Namespace) -> None:
    """Export all pipeline results to a formatted Excel workbook."""
    _banner("EXPORT — Results Workbook")

    from results_exporter import export_results_workbook

    path = export_results_workbook(
        results_dir  = args.results_dir,
        dataset_path = args.dataset,
        output_path  = args.output_xlsx,
    )
    log.info("Workbook saved → %s", path)


# ──────────────────────────────────────────────────────────────────────────────
# Full pipeline
# ──────────────────────────────────────────────────────────────────────────────
def run_full(args: argparse.Namespace) -> None:
    """Run every stage in sequence: dataset → validate → experiments → export."""
    _banner("FULL PIPELINE")

    t_start = time.time()

    log.info("[1/4] Dataset builder …")
    run_dataset(args)

    log.info("[2/4] Model validation …")
    run_validate_models(args)

    log.info("[3/4] Experiments …")
    run_experiments(args)

    log.info("[4/4] Export workbook …")
    run_export(args)

    log.info("Full pipeline completed in %s", _hms(time.time() - t_start))


# ──────────────────────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────────────────────
def _resolve_configs(args: argparse.Namespace) -> list[str]:
    """Return the list of config_ids to run, honouring --config 'all'."""
    from module5_models import ALL_CONFIG_IDS

    raw = getattr(args, "config", "all") or "all"
    if raw == "all":
        return list(ALL_CONFIG_IDS)
    return [c.strip() for c in raw.split(",") if c.strip()]


def _get_device(args: argparse.Namespace) -> str:
    """Return the target compute device."""
    if hasattr(args, "device") and args.device:
        return args.device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# ──────────────────────────────────────────────────────────────────────────────
# Argument parser
# ──────────────────────────────────────────────────────────────────────────────
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="app.py",
        description="Kinase–ligand IC50 prediction pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Mode ──────────────────────────────────────────────────────────────
    p.add_argument(
        "--mode",
        choices=["full", "dataset", "validate", "train", "experiments",
                 "uncertainty", "export"],
        default="full",
        help=(
            "Pipeline stage to run:\n"
            "  full         → run all stages end-to-end\n"
            "  dataset      → build/refresh dataset_clean.parquet\n"
            "  validate     → smoke-test all model configs\n"
            "  train        → alias for 'experiments' (single-config friendly)\n"
            "  experiments  → train + evaluate all configs\n"
            "  uncertainty  → ensemble uncertainty quantification\n"
            "  export       → write pipeline_results.xlsx"
        ),
    )

    p.add_argument(
        "--list-configs",
        action="store_true",
        help="Print all available model configuration IDs and exit.",
    )

    # ── Paths ─────────────────────────────────────────────────────────────
    paths = p.add_argument_group("Paths")
    paths.add_argument("--excel",          default=DEFAULT_EXCEL,
                       help="Input kinase catalogue Excel (ML.xlsx)")
    paths.add_argument("--dataset",        default=DEFAULT_DATASET,
                       help="Parquet dataset path (input or output)")
    paths.add_argument("--prot-store",     default=DEFAULT_PROT_STORE,
                       help="Protein feature store (.pt file from module3)")
    paths.add_argument("--lig-store",      default=DEFAULT_LIG_STORE,
                       help="Ligand feature store (directory from module2)")
    paths.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR,
                       help="Checkpoint output directory")
    paths.add_argument("--results-dir",    default=DEFAULT_RESULTS_DIR,
                       help="Results output directory")
    paths.add_argument("--output-xlsx",    default=DEFAULT_OUTPUT_XLSX,
                       help="Output Excel workbook path")

    # ── Dataset builder args ───────────────────────────────────────────────
    ds = p.add_argument_group("Dataset Builder (--mode dataset or full)")
    ds.add_argument("--workers",       type=int,   default=8,
                    help="Parallel fetch threads for ChEMBL/BindingDB/PubChem")
    ds.add_argument("--no-cache",      action="store_true",
                    help="Ignore cached parquet and re-fetch from APIs")
    ds.add_argument("--min-actives",   type=int,   default=20,
                    help="Minimum active compounds per kinase")
    ds.add_argument("--min-inactives", type=int,   default=20,
                    help="Minimum inactive compounds per kinase")
    ds.add_argument("--classification-mode", default=None,
                    choices=[None, "hard_threshold", "binary_threshold"],
                    help="Optional dataset classification label mode")
    ds.add_argument("--active-cutoff-nm",       type=float, default=500.0,
                    help="Active IC50 cutoff (nM) for hard-threshold mode")
    ds.add_argument("--inactive-cutoff-nm",     type=float, default=5000.0,
                    help="Inactive IC50 cutoff (nM) for hard-threshold mode")
    ds.add_argument("--binary-threshold-pic50", type=float, default=7.0,
                    help="pIC50 cutoff for binary-threshold classification")

    # ── Training / experiment args ─────────────────────────────────────────
    tr = p.add_argument_group("Training / Experiments")
    tr.add_argument("--config", default="all",
                    help=(
                        "Model config ID(s), comma-separated, or 'all'. "
                        "Use --list-configs to see options."
                    ))
    tr.add_argument("--seeds",      nargs="+", type=int, default=DEFAULT_SEEDS,
                    help="Random seeds for multi-seed training")
    tr.add_argument("--epochs",     type=int,  default=DEFAULT_EPOCHS)
    tr.add_argument("--batch-size", type=int,  default=DEFAULT_BATCH_SIZE)
    tr.add_argument("--lr",         type=float, default=DEFAULT_LR,
                    help="Adam learning rate")
    tr.add_argument("--threshold",  type=float, default=DEFAULT_THRESHOLD,
                    help="pIC50 threshold for EF1% active/inactive split")
    tr.add_argument("--device",     default=None,
                    help="Compute device ('cuda', 'cpu'). Auto-detected if omitted.")
    tr.add_argument("--skip-training", action="store_true",
                    help="Skip training and load existing checkpoints for evaluation")
    tr.add_argument("--no-pairwise",   action="store_true",
                    help="Skip Wilcoxon pairwise significance tests")
    tr.add_argument("--fast",          action="store_true",
                    help="Fast debug mode: 2 epochs, 3 configs, tiny dataset")

    return p


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = _build_parser()
    args   = parser.parse_args()

    # --list-configs shortcut
    if args.list_configs:
        from module5_models import ALL_CONFIG_IDS
        print("\nAvailable model configuration IDs:")
        for i, cid in enumerate(ALL_CONFIG_IDS, 1):
            print(f"  {i:2d}. {cid}")
        print()
        sys.exit(0)

    # Normalise 'train' as an alias for 'experiments'
    if args.mode == "train":
        args.mode = "experiments"

    # Ensure output directories exist
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    log.info("=" * 65)
    log.info("  Kinase–Ligand IC50 Prediction Pipeline")
    log.info("  Mode    : %s", args.mode)
    log.info("  Config  : %s", getattr(args, "config", "all"))
    log.info("  Seeds   : %s", getattr(args, "seeds", DEFAULT_SEEDS))
    log.info("  Device  : %s", _get_device(args))
    log.info("=" * 65)

    dispatch = {
        "full":         run_full,
        "dataset":      run_dataset,
        "validate":     run_validate_models,
        "experiments":  run_experiments,
        "uncertainty":  run_uncertainty,
        "export":       run_export,
    }

    try:
        dispatch[args.mode](args)
    except KeyboardInterrupt:
        log.warning("Interrupted by user.")
        sys.exit(1)
    except Exception as exc:
        log.error("Pipeline failed: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()