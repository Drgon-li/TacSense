"""Encode one collected or published tactile window."""
import argparse
import json

import torch

from .data import ThinDataset, read_episode_window
from .encoder import MODELS, create_encoder, load_encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--model-dir", help="Directory containing the pretrained encoder bundles")
    weights.add_argument("--random-init", action="store_true", help="Run an untrained encoder for an interface demo")
    parser.add_argument("--normalizer", help="Normalization JSON for --random-init")
    parser.add_argument("--seed", type=int, default=0, help="Random initialization seed")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--episode")
    inputs.add_argument("--dataset")
    parser.add_argument("--anchor", type=int)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.random_init and not args.normalizer:
        parser.error("--random-init requires --normalizer")
    if args.model_dir and args.normalizer:
        parser.error("--model-dir uses the normalizer shipped with the pretrained weights")
    if args.episode:
        force, valid = read_episode_window(args.episode, args.anchor)
    else:
        dataset = ThinDataset(args.dataset, args.split)
        try:
            row = dataset[args.index]
            force, valid = row["force_n"], row["valid_mask"]
        finally:
            dataset.close()
    if args.random_init:
        model = create_encoder(
            args.model, normalizer_path=args.normalizer, seed=args.seed, device=args.device,
        ).eval()
    else:
        model = load_encoder(args.model, model_dir=args.model_dir, device=args.device)
    with torch.inference_mode():
        token = model(torch.from_numpy(force)[None], torch.from_numpy(valid)[None])
    print(json.dumps({
        "model": args.model,
        "initialization": "random" if args.random_init else "pretrained",
        "shape": list(token.shape),
        "token": token.tolist(),
    }))


if __name__ == "__main__":
    main()
