"""Train or fine-tune an encoder with the masked A-D supervised objective."""
from __future__ import annotations

import argparse
from itertools import islice
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader
import yaml

from ..data import ThinDataset
from ..encoder import MODELS, create_encoder, load_encoder, sha256_file
from .loss import V4FormalMultiTaskLoss
from .readout import V4FormalMultiTaskHead
from .registry import V4_REGISTRY_ID_V2_2


def _loss(batch, encoder, head, objective, layout, stats, device):
    token = encoder(batch["force_n"], batch["valid_mask"])
    predictions = head(token)
    targets, masks = {}, {}
    for spec in layout:
        name, start, width = spec["name"], spec["offset"], spec["width"]
        target = batch["targets"][:, start:start + width].to(device)
        mask = batch["target_mask"][:, start:start + width].to(device).bool()
        if name in stats:
            mean = torch.as_tensor(stats[name]["mean"], device=device)
            std = torch.as_tensor(stats[name]["std"], device=device).clamp_min(1e-6)
            target = (target - mean) / std
        targets[name], masks[name] = target, mask
    loss, details = objective(predictions, targets, masks)
    if not torch.isfinite(loss):
        raise RuntimeError("Training objective is nonfinite")
    valid_count = details["valid_total"]
    return loss, valid_count


def _batches(loader, limit):
    return iter(loader) if limit is None else islice(loader, limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, help="Local pretrained model directory")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--limit-batches", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260822)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) <= 0 or args.workers < 0 or (
        args.limit_batches is not None and args.limit_batches <= 0
    ):
        parser.error("Use positive epochs, batch size and batch limit, with nonnegative workers")
    torch.manual_seed(args.seed)
    normalizer_path = args.dataset / "normalization.json"
    if args.pretrained is None:
        encoder = create_encoder(args.model, normalizer_path=normalizer_path, seed=args.seed, device=args.device)
    else:
        encoder = load_encoder(args.model, model_dir=args.pretrained, device=args.device)
        if sha256_file(args.pretrained / args.model / "normalization.json") != sha256_file(normalizer_path):
            raise ValueError("Pretrained and dataset normalizers differ")
    config = yaml.safe_load((args.config_dir / f"{args.model}.yaml").read_text(encoding="utf-8"))
    assets = json.loads((args.dataset / "target_statistics.json").read_text(encoding="utf-8"))
    head = V4FormalMultiTaskHead(dropout=0.1, registry_id=V4_REGISTRY_ID_V2_2).to(args.device)
    loss_config = {**config["loss"], "pos_weights": assets["binary_pos_weights"]}
    objective = V4FormalMultiTaskLoss(registry_id=V4_REGISTRY_ID_V2_2, **loss_config).to(args.device)
    train = ThinDataset(args.dataset, "train")
    val = ThinDataset(args.dataset, "val")
    train_loader = DataLoader(
        train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(val, batch_size=args.batch_size, num_workers=args.workers)
    parameters = [*encoder.parameters(), *head.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=3e-4, weight_decay=1e-2)
    steps = min(len(train_loader), args.limit_batches or len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * steps)
    args.output = args.output / args.model
    args.output.mkdir(parents=True, exist_ok=False)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        encoder.train()
        head.train()
        for batch in _batches(train_loader, args.limit_batches):
            optimizer.zero_grad(set_to_none=True)
            loss, count = _loss(batch, encoder, head, objective, train.layout, assets["regression_targets"], args.device)
            if count == 0:
                raise RuntimeError("Training batch has no valid A-D labels")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
        encoder.eval()
        head.eval()
        score = 0.0
        examples = 0
        with torch.inference_mode():
            for batch in _batches(val_loader, args.limit_batches):
                loss, count = _loss(batch, encoder, head, objective, val.layout, assets["regression_targets"], args.device)
                if count:
                    size = len(batch["window_id"])
                    score += float(loss) * size
                    examples += size
        if not examples:
            raise RuntimeError("Validation yielded no valid targets")
        score /= examples
        print(json.dumps({"epoch": epoch, "validation_ad_loss": score}), flush=True)
        if score < best:
            best = score
            for name, module in (("encoder", encoder.backbone), ("readout", head)):
                path = args.output / f"{name}.safetensors"
                stage = path.with_suffix(".partial")
                save_file({key: value.detach().cpu().contiguous() for key, value in module.state_dict().items()}, stage)
                stage.replace(path)
            (args.output / "normalization.json").write_bytes(normalizer_path.read_bytes())
            config = {
                **config, "model_id": args.model, "epoch": epoch, "validation_ad_loss": best,
                "weights_sha256": sha256_file(args.output / "encoder.safetensors"),
                "normalizer_sha256": sha256_file(args.output / "normalization.json"),
            }
            (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    train.close()
    val.close()


if __name__ == "__main__":
    main()
