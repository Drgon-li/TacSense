"""Encode one collected or published tactile window."""
import argparse
import json

import torch

from .data import ThinDataset, read_episode_window
from .encoder import MODELS, load_encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--model-dir", required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--episode")
    inputs.add_argument("--dataset")
    parser.add_argument("--anchor", type=int)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.episode:
        force, valid = read_episode_window(args.episode, args.anchor)
    else:
        dataset = ThinDataset(args.dataset, args.split)
        try:
            row = dataset[args.index]
            force, valid = row["force_n"], row["valid_mask"]
        finally:
            dataset.close()
    model = load_encoder(args.model, model_dir=args.model_dir, device=args.device)
    with torch.inference_mode():
        token = model(torch.from_numpy(force)[None], torch.from_numpy(valid)[None])
    print(json.dumps({"model": args.model, "shape": list(token.shape), "token": token.tolist()}))
