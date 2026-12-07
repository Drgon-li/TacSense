"""Unified V4 complete Level A-D mask-first multi-task loss.

The loss is intentionally mask-first and never sums raw losses directly:
per-task weights are applied, then tasks are normalized inside their semantic
group, then group weights form the total.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .readout import (
    V4_BINARY_LABELS,
    V4_DEFAULT_PILOT_ENABLED_LABELS,
    V4_FORMAL_LABEL_SET,
    V4_FORMAL_SPECS,
    V4_TASK_GROUPS,
    V4FormalTaskSpec,
    get_formal_specs,
    registry_active_training_labels,
    registry_binary_labels,
    registry_task_groups,
    validate_enabled_tasks,
)
from .registry import V4_REGISTRY_ID_V2_1, V4_TRAINING_DISABLED_LABELS

DEFAULT_V4_TASK_WEIGHTS: Mapping[str, float] = {name: 1.0 for name in V4_FORMAL_LABEL_SET}
DEFAULT_V4_GROUP_WEIGHTS: Mapping[str, float] = {
    "contact_event": 1.0,
    "future_risk": 1.0,
    "force": 0.5,
    "spatial_location": 1.0,
    "support": 0.5,
    "patch_geometry": 1.0,
    "temporal_statistics": 0.25,
}


def _as_tensor_map(
    values: Mapping[str, float] | None,
    *,
    known_labels: frozenset[str] = V4_FORMAL_LABEL_SET,
    binary_labels: frozenset[str] = V4_BINARY_LABELS,
    binary_only: bool = False,
) -> dict[str, Tensor]:
    result: dict[str, Tensor] = {}
    for name, value in (values or {}).items():
        if name not in known_labels:
            raise ValueError(f"unknown V4 formal task in weight map: {name}")
        if binary_only and name not in binary_labels:
            raise ValueError(f"V4 pos_weight is only valid for binary tasks: {name}")
        result[name] = torch.as_tensor(value, dtype=torch.float32)
    return result


def _reshape_task(prediction: Tensor, target: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    prediction = prediction.float()
    target = target.to(prediction.device).float()
    mask = mask.to(prediction.device).bool()
    if prediction.ndim == 1:
        prediction = prediction.unsqueeze(-1)
    if target.ndim == 1:
        target = target.unsqueeze(-1)
    if mask.ndim == 1:
        mask = mask.unsqueeze(-1)
    if prediction.shape != target.shape or prediction.shape != mask.shape:
        raise ValueError(
            f"V4 task shape mismatch: pred {tuple(prediction.shape)}, "
            f"target {tuple(target.shape)}, mask {tuple(mask.shape)}"
        )
    return prediction, target, mask


def v4_formal_task_loss(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
    spec: V4FormalTaskSpec,
    *,
    pos_weight: Tensor | float | None = None,
) -> tuple[Tensor, int]:
    """Masked per-task loss. All-masked batches return a finite zero loss."""
    prediction = prediction.float()
    target = target.to(prediction.device)
    mask = mask.to(prediction.device).bool()

    if spec.kind == "categorical":
        if prediction.ndim != 2 or prediction.shape[-1] != spec.dim:
            raise ValueError(
                f"{spec.name} categorical prediction must be [B,{spec.dim}], "
                f"got {tuple(prediction.shape)}"
            )
        if target.ndim == 1:
            class_target = target.long()
            class_mask = mask.reshape(-1)
        elif target.ndim == 2 and target.shape[-1] == 1:
            class_target = target[:, 0].long()
            class_mask = mask[:, 0] if mask.ndim == 2 else mask.reshape(-1)
        elif target.ndim == 2 and target.shape[-1] == spec.dim:
            class_target = target.argmax(dim=-1).long()
            class_mask = mask.all(dim=-1) if mask.ndim == 2 else mask.reshape(-1)
        else:
            raise ValueError(
                f"{spec.name} categorical target must be [B], [B,1], or [B,{spec.dim}], "
                f"got {tuple(target.shape)}"
            )
        valid = class_mask & torch.isfinite(class_target.float())
        valid_count = int(valid.sum().item())
        if valid_count == 0:
            return prediction.sum() * 0.0, 0
        loss = F.cross_entropy(prediction[valid], class_target[valid])
        return loss, valid_count

    prediction, target, mask = _reshape_task(prediction, target.float(), mask)
    valid = mask & torch.isfinite(target)
    valid_count = int(valid.sum().item())
    if valid_count == 0:
        return prediction.sum() * 0.0, 0

    if spec.kind in {"binary", "multilabel"}:
        if pos_weight is not None:
            pos_weight = torch.as_tensor(pos_weight, device=prediction.device, dtype=prediction.dtype)
            if pos_weight.ndim == 0:
                pos_weight = pos_weight.reshape(1)
            if pos_weight.shape != (prediction.shape[-1],):
                raise ValueError(
                    f"{spec.name} pos_weight must have shape [{prediction.shape[-1]}], "
                    f"got {tuple(pos_weight.shape)}"
                )
        loss = F.binary_cross_entropy_with_logits(
            prediction[valid],
            target[valid].clamp(0.0, 1.0),
            pos_weight=pos_weight,
            reduction="mean",
        )
    else:
        loss = F.smooth_l1_loss(prediction[valid], target[valid], reduction="mean")
    return loss, valid_count


def orientation_circular_mae_deg(
    predictions: Mapping[str, Tensor],
    targets: Mapping[str, Tensor],
    masks: Mapping[str, Tensor],
) -> float:
    """Joint sin/cos circular evaluation.  Loss remains two regression heads."""
    sin_name = "patch_orientation_sin2theta"
    cos_name = "patch_orientation_cos2theta"
    if sin_name not in predictions or cos_name not in predictions:
        return 0.0
    pred_sin, _, mask_sin = _reshape_task(
        predictions[sin_name], targets[sin_name], masks[sin_name]
    )
    pred_cos, _, mask_cos = _reshape_task(
        predictions[cos_name], targets[cos_name], masks[cos_name]
    )
    valid = (mask_sin & mask_cos & torch.isfinite(pred_sin) & torch.isfinite(pred_cos)).flatten()
    if not valid.any():
        return 0.0
    pred_theta = 0.5 * torch.atan2(pred_sin.flatten()[valid], pred_cos.flatten()[valid])
    target_sin = targets[sin_name].to(pred_sin.device).float().reshape(-1)
    target_cos = targets[cos_name].to(pred_cos.device).float().reshape(-1)
    target_theta = 0.5 * torch.atan2(target_sin[valid], target_cos[valid])
    diff = torch.atan2(
        torch.sin(pred_theta - target_theta), torch.cos(pred_theta - target_theta)
    ).abs()
    return float(torch.rad2deg(diff).mean().detach().cpu())


class V4FormalMultiTaskLoss(nn.Module):
    """Weighted/grouped loss over a configurable subset of the complete V4 Level A-D labels.

    ``enabled`` is a training-only switch.  The model still exposes all complete Level A-D
    heads; disabling a task only removes it from this loss instance.
    """

    def __init__(
        self,
        *,
        enabled: Sequence[str] | None = None,
        task_weights: Mapping[str, float] | None = None,
        group_weights: Mapping[str, float] | None = None,
        pos_weights: Mapping[str, float] | None = None,
        registry_id: str = V4_REGISTRY_ID_V2_1,
    ) -> None:
        super().__init__()
        self.registry_id = str(registry_id)
        self.specs = dict(get_formal_specs(self.registry_id))
        self.task_groups = dict(registry_task_groups(self.registry_id))
        self.binary_labels = registry_binary_labels(self.registry_id)
        selected = registry_active_training_labels(self.registry_id) if enabled is None else enabled
        self.enabled = validate_enabled_tasks(selected, self.registry_id)
        if not self.enabled:
            raise ValueError("V4 formal loss requires at least one enabled task")
        default_task_weights = {name: 1.0 for name in self.specs}
        self.task_weights = {
            name: float((task_weights or default_task_weights).get(name, default_task_weights[name]))
            for name in self.enabled
        }
        resolved_groups = {**DEFAULT_V4_GROUP_WEIGHTS, **(group_weights or {})}
        self.group_weights = {
            name: float(resolved_groups.get(name, 1.0)) for name in set(self.task_groups.values())
        }
        self.pos_weights = _as_tensor_map(
            pos_weights,
            known_labels=frozenset(self.specs),
            binary_labels=self.binary_labels,
            binary_only=True,
        )

    def forward(
        self,
        predictions: Mapping[str, Tensor],
        targets: Mapping[str, Tensor],
        masks: Mapping[str, Tensor],
    ) -> tuple[Tensor, dict[str, Any]]:
        if not predictions:
            raise ValueError("V4 formal loss requires non-empty predictions")
        missing_pred = sorted(set(self.enabled) - set(predictions))
        if missing_pred:
            raise KeyError(f"missing V4 formal predictions: {missing_pred}")
        missing_target = sorted(set(self.enabled) - set(targets))
        if missing_target:
            raise KeyError(f"missing V4 formal targets: {missing_target}")
        missing_mask = sorted(set(self.enabled) - set(masks))
        if missing_mask:
            raise KeyError(f"missing V4 formal masks: {missing_mask}")

        task_losses: dict[str, Tensor] = {}
        valid_counts: dict[str, int] = {}
        for name in self.enabled:
            spec = self.specs[name]
            pos_weight = self.pos_weights.get(name)
            loss, count = v4_formal_task_loss(
                predictions[name],
                targets[name],
                masks[name],
                spec,
                pos_weight=pos_weight,
            )
            weighted = loss * self.task_weights[name]
            task_losses[name] = weighted
            valid_counts[name] = count

        grouped: dict[str, list[Tensor]] = {}
        for name, loss in task_losses.items():
            if valid_counts[name] == 0:
                continue
            grouped.setdefault(self.task_groups[name], []).append(loss)

        total: Tensor | None = None
        group_losses: dict[str, Tensor] = {}
        for group, losses in grouped.items():
            group_loss = sum(losses) / max(1, len(losses))
            group_losses[group] = group_loss
            contribution = group_loss * self.group_weights.get(group, 1.0)
            total = contribution if total is None else total + contribution

        if total is None:
            first = next(iter(predictions.values()))
            total = first.sum() * 0.0

        details: dict[str, Any] = {
            "tasks": {
                name: {
                    "loss": float(task_losses[name].detach().cpu()),
                    "weighted_loss": float(task_losses[name].detach().cpu()),
                    "valid_count": valid_counts[name],
                    "group": self.task_groups[name],
                }
                for name in self.enabled
            },
            "group_losses": {
                name: float(value.detach().cpu()) for name, value in group_losses.items()
            },
            "valid_total": sum(valid_counts.values()),
            "active_tasks": sum(1 for value in valid_counts.values() if value > 0),
            "enabled_training_label_count": len(self.enabled),
            "registry_id": self.registry_id,
            "registry_label_count": len(self.specs),
            "training_disabled_labels": list(V4_TRAINING_DISABLED_LABELS),
            "finite": bool(torch.isfinite(total).item()),
        }
        return total, details
