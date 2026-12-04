import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from torch import nn

from rinalmo.config import model_config
from rinalmo.data.alphabet import Alphabet
from rinalmo.data.downstream.secondary_structure.dataset import SecondaryStructureDataset
from rinalmo.model.downstream import SecStructPredictionHead
from rinalmo.model.model import RiNALMo
from rinalmo.utils.sec_struct import prob_mat_to_sec_struct, ss_f1, ss_precision, ss_recall


ROOT = Path(__file__).resolve().parents[1]
TEST_COUNTS = {"tRNA": 557, "5s": 1283}


class StructurePredictor(nn.Module):
    def __init__(self):
        super().__init__()
        config = model_config("giga")
        config.model.transformer.use_flash_attn = False
        self.lm = RiNALMo(config)
        self.pred_head = SecStructPredictionHead(config.model.transformer.embed_dim, num_blocks=2)

    def forward(self, tokens):
        representation = self.lm(tokens)["representation"]
        return self.pred_head(representation[:, 1:-1, :])


def load_model(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    threshold = float(state.pop("threshold"))
    model = StructurePredictor()

    for index, block in enumerate(model.lm.transformer.blocks):
        flash_prefix = f"lm.transformer.blocks.{index}.mh_attn."
        plain_prefix = f"{flash_prefix}mh_attn."
        packed = state.pop(f"{flash_prefix}Wqkv.weight")
        for projection, weight in zip(("to_q", "to_k", "to_v"), packed.chunk(3, dim=0)):
            state[f"{plain_prefix}{projection}.weight"] = weight
        state[f"{plain_prefix}out_proj.weight"] = state.pop(f"{flash_prefix}out_proj.weight")
        # FlashAttention recomputes this fixed RoPE frequency buffer from the head size.
        state[f"{plain_prefix}rotary_emb.inv_freq"] = block.mh_attn.mh_attn.rotary_emb.inv_freq

    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval(), threshold


@torch.inference_mode()
def evaluate(family, device, batch_size, limit):
    checkpoint = ROOT / "weights" / f"rinalmo_giga_ss_archiveII-{family}_ft.pt"
    test_dir = ROOT / "ss_data" / "archiveII" / family / "test"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    dataset = SecondaryStructureDataset(test_dir, Alphabet(**model_config("giga").alphabet))
    if len(dataset) != TEST_COUNTS[family]:
        raise ValueError(f"Expected {TEST_COUNTS[family]} official {family} test samples, found {len(dataset)}")
    dataset.ss_paths.sort()

    # InstanceNorm in the prediction head uses the true sequence dimensions.
    # Equal-length batches preserve the original single-sequence evaluation.
    by_length = defaultdict(list)
    sample_count = min(limit, len(dataset)) if limit is not None else len(dataset)
    for index in range(sample_count):
        sample = dataset[index]
        by_length[len(sample[1])].append(sample)

    print(f"Loading {checkpoint.name} for {device}", flush=True)
    start = perf_counter()
    model, threshold = load_model(checkpoint, device)
    load_seconds = perf_counter() - start
    print(f"Evaluating {sample_count} {family} test samples at threshold {threshold:g}", flush=True)

    start = perf_counter()
    rows = []
    for length, samples in sorted(by_length.items()):
        for offset in range(0, len(samples), batch_size):
            batch = samples[offset:offset + batch_size]
            tokens = torch.stack([sample[2] for sample in batch]).to(device)
            probabilities = model(tokens).sigmoid().cpu().numpy()
            for (sample_id, seq, _, target), probs in zip(batch, probabilities):
                prediction = prob_mat_to_sec_struct(probs, seq, threshold=threshold)
                target = target.numpy()
                rows.append({
                    "sample_id": sample_id,
                    "length": length,
                    "precision": float(ss_precision(target, prediction)),
                    "recall": float(ss_recall(target, prediction)),
                    "f1": float(ss_f1(target, prediction)),
                })
            if len(rows) % 50 < len(batch) or len(rows) == sample_count:
                print(f"{family} {len(rows)}/{sample_count} ({perf_counter() - start:.1f}s)", flush=True)

    summary = {
        "dataset": f"ArchiveII {family} official held-out test split",
        "checkpoint": checkpoint.name,
        "threshold": threshold,
        "samples": len(rows),
        "device": device,
        "dtype": "float32",
        "batch_size": batch_size,
        "torch_version": torch.__version__,
        "max_batch_size": batch_size,
        "load_seconds": load_seconds,
        "evaluation_seconds": perf_counter() - start,
        **{f"macro_{metric}": mean(row[metric] for row in rows) for metric in ("precision", "recall", "f1")},
    }
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate released RiNALMo weights on ArchiveII tRNA or 5S rRNA.")
    parser.add_argument("family", choices=TEST_COUNTS)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Evaluate a small smoke-test subset without saving full results")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch size and limit must be positive")
    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        parser.error("The current process cannot access MPS. Use a macOS terminal or select CPU.")

    summary, rows = evaluate(args.family, device, args.batch_size, args.limit)
    print(json.dumps(summary, indent=2), flush=True)
    if args.limit is None:
        output = Path(__file__).resolve().parent / f"archiveii_{args.family.lower()}_metrics.json"
        with NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as handle:
            json.dump({**summary, "per_sample": rows}, handle, indent=2, allow_nan=False)
            handle.write("\n")
        Path(handle.name).replace(output)
        print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
