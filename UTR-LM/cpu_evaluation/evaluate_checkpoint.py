"""Evaluate the released UTR-LM checkpoints that use the final BOS embedding."""

import json

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.nn import functional as F
from tqdm import tqdm

from esm import Alphabet, FastaBatchedDataset


def evaluate_checkpoint(data, label_column, checkpoint, encoder_class, description):
    if data.empty or data["utr"].isna().any() or not np.isfinite(data[label_column]).all():
        raise ValueError(f"The {description} data contain missing or invalid values.")

    alphabet = Alphabet(standard_toks="AGCT", mask_prob=0.0)
    dataset = FastaBatchedDataset(data[label_column].tolist(), data["utr"].tolist(), mask_prob=0.0)
    batches = dataset.get_batch_indices(toks_per_batch=4096, extra_toks_per_seq=1)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_sampler=batches,
        collate_fn=alphabet.get_batch_converter(),
    )

    raw_weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = {key.removeprefix("module."): tensor for key, tensor in raw_weights.items()}
    encoder = encoder_class(num_layers=6, embed_dim=128, attention_heads=16, alphabet=alphabet)
    encoder.load_state_dict({
        key.removeprefix("esm2."): tensor
        for key, tensor in weights.items()
        if key.startswith("esm2.")
    })
    encoder.eval()

    observed = []
    predicted = []
    with torch.inference_mode():
        for labels, _, _, tokens, _, _ in tqdm(loader, desc=description, unit="batch", disable=None):
            output = encoder(tokens, repr_layers=[6], need_head_weights=False, return_contacts=False)
            bos_embedding = output["representations"][6][:, 0]
            # The released heads use BosEmbTrue and CNNlayer0.
            hidden = F.relu(F.linear(bos_embedding, weights["fc.weight"], weights["fc.bias"]))
            prediction = F.linear(hidden, weights["output.weight"], weights["output.bias"])
            observed.extend(torch.as_tensor(labels, dtype=torch.float32).tolist())
            predicted.extend(prediction.flatten().tolist())

    if len(predicted) != len(data) or not np.isfinite(predicted).all():
        raise RuntimeError("Evaluation did not produce a finite prediction for every test row.")

    pearson = float(pearsonr(observed, predicted)[0])
    return {
        "samples": len(observed),
        "pearson_r": pearson,
        "pearson_r_squared": pearson ** 2,
        "spearman_r": float(spearmanr(observed, predicted)[0]),
        "regression_r2": float(r2_score(observed, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(observed, predicted))),
        "mae": float(mean_absolute_error(observed, predicted)),
    }


def save_metrics(result, path):
    result_text = json.dumps(result, indent=2, allow_nan=False)
    path.write_text(result_text + "\n", encoding="utf-8")
    print(f"Saved aggregate metrics to {path}")
