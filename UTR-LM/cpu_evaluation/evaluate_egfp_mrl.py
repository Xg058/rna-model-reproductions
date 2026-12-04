"""Evaluate the released eGFP MRL checkpoint on the author's 4.1 test split."""

from pathlib import Path

import pandas as pd
import torch

from esm.model.esm2_secondarystructure import ESM2

from evaluate_checkpoint import evaluate_checkpoint, save_metrics


PROJECT = Path(__file__).resolve().parents[1]
TEST_FILE = (
    PROJECT / "Data" / "MRL_Random50Nuc_SynthesisLibrary_Sample"
    / "4.1_test_data_GSM3130435_egfp_unmod_1.csv"
)
CHECKPOINT = PROJECT / "Model" / "Downstream" / "MRL" / (
    "MJ3_seed1337_ESM2SISS_FS4.1.ep93.1e-2.dr5_unmod_1_utr_10folds_rl_"
    "LabelScalerFalse_LabelLog2False_AvgEmbFalse_BosEmbTrue_CNNlayer0_"
    "epoch300_nodes40_dropout30.5_finetuneTrue_huberlossTrue_lr0.01_fold0_epoch299.pt"
)
RESULT_FILE = Path(__file__).with_name("egfp_mrl_metrics.json")


def main():
    torch.set_num_threads(4)
    test = pd.read_csv(TEST_FILE, usecols=["utr", "rl"])
    metrics = evaluate_checkpoint(test, "rl", CHECKPOINT, ESM2, "eGFP MRL")
    result = {
        "dataset": TEST_FILE.name,
        "split": "4.1 rank",
        "checkpoint": CHECKPOINT.name,
        "fold": 0,
        "epoch": 299,
        "device": "cpu",
        **metrics,
    }
    print(
        f"eGFP MRL | {metrics['samples']} test rows | "
        f"Spearman {metrics['spearman_r']:.4f} | Pearson {metrics['pearson_r']:.4f} | "
        f"R² {metrics['regression_r2']:.4f}"
    )
    save_metrics(result, RESULT_FILE)


if __name__ == "__main__":
    main()
