import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import trange

from config import DATASETS, method_config
from data import load_dataset, load_embeddings, load_pseudo_labels, make_bidirectional_test_graph
from method import predict


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce one dataset in the main result table.")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--seed-start", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed_start)
    device = torch.device(args.device)
    dataset_config = DATASETS[args.dataset]
    config = method_config(dataset_config)

    data = load_dataset(args.dataset_root, args.dataset, dataset_config)
    test_ids = data.test_ids.long()
    labels = data.labels[test_ids].to(device)
    features = F.normalize(
        load_embeddings(args.dataset_root, dataset_config, test_ids, data.labels.numel()).float().to(device),
        dim=-1,
    )
    pseudo_labels = load_pseudo_labels(args.dataset_root, dataset_config, data.class_names)
    if pseudo_labels.numel() != test_ids.numel():
        raise ValueError(f"Expected {test_ids.numel()} LLM responses, found {pseudo_labels.numel()}.")
    pseudo_labels = pseudo_labels.to(device)
    edge_index = make_bidirectional_test_graph(
        data.edge_index.to(device),
        test_ids.to(device),
        data.labels.numel(),
    )

    runs = []
    for offset in trange(args.repeat, desc=args.dataset, unit="run"):
        seed = args.seed_start + offset
        prediction = predict(features, edge_index, pseudo_labels, len(data.class_names), config, seed)
        accuracy = float((prediction == labels).float().mean().cpu())
        runs.append({"seed": seed, "accuracy": accuracy})

    accuracies = [run["accuracy"] for run in runs]
    accuracy_mean = sum(accuracies) / len(accuracies)
    accuracy_variance = sum((value - accuracy_mean) ** 2 for value in accuracies) / len(accuracies)
    summary = {
        "dataset": args.dataset,
        "accuracy_mean": accuracy_mean,
        "accuracy_std": accuracy_variance**0.5,
        "repeat": args.repeat,
        "seed_start": args.seed_start,
        "method_config": asdict(config),
        "runs": runs,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_path = args.output_root / f"{args.dataset}.json"
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "runs"}, indent=2))


if __name__ == "__main__":
    main()

