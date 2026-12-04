"""Re-evaluate the published HEK expression-level cross-validation checkpoints."""

from pathlib import Path
import re

import pandas as pd
import torch
from sklearn.model_selection import KFold

from esm.model.esm2_supervised import ESM2

from evaluate_checkpoint import evaluate_checkpoint, save_metrics


PROJECT = Path(__file__).resolve().parents[1]
TEST_FILE = PROJECT / "Data" / "TE_REL_Endogenous_Cao" / "HEK_sequence.csv"
CHECKPOINT_DIR = PROJECT / "Model" / "Downstream" / "TE_EL"
CHECKPOINT_PREFIX = (
    "MJ4_seed1337_EL_ESM2SI_3.1.1e-2.H.dropout2_HEK_rnaseq_log_utr_seqlen100_"
    "AvgEmbFalse_BosEmbTrue_CNNlayer0_epoch300_patiences0_nodes40_dropout30.2"
)
RESULT_FILE = Path(__file__).with_name("hek_el_metrics.json")


def evaluate_folds(data, splits, fine_tuned):
    prefix = f"{CHECKPOINT_PREFIX}_finetune{fine_tuned}_huberlossTrue_magicFalse_lr0.01"
    checkpoints = {}
    for checkpoint in CHECKPOINT_DIR.glob(f"{prefix}_fold*_epoch*.pt"):
        match = re.fullmatch(r"_fold(\d+)_epoch(\d+)\.pt", checkpoint.name[len(prefix):])
        if not match:
            raise ValueError(f"Unexpected HEK checkpoint name: {checkpoint.name}")
        fold, epoch = map(int, match.groups())
        if fold in checkpoints:
            raise ValueError(f"More than one HEK checkpoint for fold {fold}.")
        checkpoints[fold] = (checkpoint, epoch)
    if set(checkpoints) != set(range(len(splits))):
        raise ValueError(f"The ten HEK checkpoints are incomplete for fine-tuned={fine_tuned}.")

    mode = "fine-tuned" if fine_tuned else "frozen encoder"
    folds = []
    for fold, validation_indices in enumerate(splits):
        checkpoint, epoch = checkpoints[fold]
        metrics = evaluate_checkpoint(
            data.iloc[validation_indices], "rnaseq_log", checkpoint, ESM2, f"HEK EL {mode} fold {fold}"
        )
        print(f"HEK EL {mode} fold {fold}: Spearman {metrics['spearman_r']:.4f}", flush=True)
        folds.append({"fold": fold, "epoch": epoch, "checkpoint": checkpoint.name, **metrics})

    metric_columns = ["pearson_r", "pearson_r_squared", "spearman_r", "regression_r2", "rmse", "mae"]
    table = pd.DataFrame(folds, columns=metric_columns)
    mean = table.mean().to_dict()
    print(
        f"HEK EL {mode} | {len(folds)} folds | "
        f"mean Spearman {mean['spearman_r']:.4f} | mean Pearson {mean['pearson_r']:.4f}",
        flush=True,
    )
    return {"mean": mean, "std": table.std().to_dict(), "folds": folds}


def main():
    torch.set_num_threads(4)
    data = pd.read_csv(TEST_FILE, usecols=["utr", "rnaseq_log"])
    cv = KFold(n_splits=10, shuffle=True, random_state=1337)
    splits = [validation for _, validation in cv.split(data)]
    result = {
        "dataset": TEST_FILE.name,
        "target": "rnaseq_log",
        "device": "cpu",
        "samples": len(data),
        "fold_seed": 1337,
        "frozen_encoder": evaluate_folds(data, splits, fine_tuned=False),
        "fine_tuned_encoder": evaluate_folds(data, splits, fine_tuned=True),
    }
    save_metrics(result, RESULT_FILE)


if __name__ == "__main__":
    main()
