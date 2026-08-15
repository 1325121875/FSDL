import torch
import torch.nn.functional as F
from typing import Callable, Dict, Optional


def process_size_features(
    size_feat: torch.Tensor,
    struct_vec: torch.Tensor,
    *,
    size_conf_thresh: float,
    size_gate_scale: float,
    size_encoder: torch.nn.Module,
    size_projector: torch.nn.Module,
    size_gate: torch.nn.Module,
    stage_gate_head: torch.nn.Module,
    check_finite: Optional[Callable[[torch.Tensor, str], None]] = None,
) -> Optional[Dict[str, torch.Tensor]]:
    if size_feat is None or struct_vec is None:
        return None
    if size_feat.dim() == 1:
        size_feat = size_feat.unsqueeze(0)
    size_feat = size_feat.to(struct_vec.device)
    size_norm = size_feat.clone()
    size_norm[:, 4:6] = size_norm[:, 4:6] - 1.0
    combined = torch.cat([size_norm, struct_vec], dim=1)
    size_embed = size_encoder(combined)
    size_embed = torch.nan_to_num(size_embed, nan=0.0, posinf=1e4, neginf=-1e4)
    if check_finite is not None:
        check_finite(size_embed, "size_encoder_output")

    raw_conf = size_feat[:, -1:].clamp(0.0, 1.0)
    sigma_avg = size_feat[:, 6:8].mean(dim=1, keepdim=True).clamp(min=0.0)
    confidence = torch.sqrt(raw_conf + 1e-6)
    sigma_weight = torch.exp(-sigma_avg)
    confidence = torch.clamp(confidence * sigma_weight, 0.0, 1.0)
    if size_conf_thresh > 0.0:
        confidence = torch.where(confidence >= size_conf_thresh, confidence, torch.zeros_like(confidence))
    active_mask = (confidence.squeeze(-1) > 0)
    active_mask_f = active_mask.unsqueeze(-1).float()

    size_proj_raw = size_projector(size_embed)
    proj_scale = torch.sqrt(torch.clamp(confidence, min=0.0) + 1e-6)
    normalized_proj = F.normalize(size_proj_raw, dim=1)
    size_proj = normalized_proj * proj_scale
    size_proj_active = size_proj * active_mask_f
    size_proj_active = torch.nan_to_num(size_proj_active, nan=0.0, posinf=1e4, neginf=-1e4)
    if check_finite is not None:
        check_finite(size_proj_active, "size_proj_active")

    gate_raw = size_gate(size_embed)
    gate_pre = torch.tanh(gate_raw)

    gate_penalty = torch.zeros_like(confidence).to(gate_pre.dtype)
    if active_mask.any():
        gate_penalty[active_mask] = torch.mean(torch.abs(gate_pre[active_mask]), dim=1, keepdim=True)
    gate_penalty = gate_penalty.to(confidence.dtype)
    gate_penalty = torch.nan_to_num(gate_penalty, nan=0.0)

    gate_conf = confidence * gate_pre
    gate_effect = size_gate_scale * gate_conf
    gate_effect_active = gate_effect * active_mask_f
    gate_effect_active = torch.nan_to_num(gate_effect_active, nan=0.0)
    if check_finite is not None:
        check_finite(gate_effect_active, "gate_effect_active")

    stage_logits = torch.tanh(stage_gate_head(size_embed))
    if torch.isnan(stage_logits).any() or torch.isinf(stage_logits).any():
        print("[Debug][SizeGate] stage_logits anomaly detected")
        print("  size_embed max abs:", float(size_embed.abs().max()))
    base_ratio = stage_logits.new_full(stage_logits.shape, 0.6)
    stage_ratios = 0.3 + 0.35 * (stage_logits + 1.0)
    stage_ratios = torch.where(active_mask.unsqueeze(-1), stage_ratios, base_ratio)
    stage_ratios = torch.nan_to_num(stage_ratios, nan=0.6, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    if check_finite is not None:
        check_finite(stage_ratios, "stage_ratios")

    return {
        "size_proj": size_proj_active,
        "gate_penalty": gate_penalty,
        "confidence": confidence,
        "gate_effect": gate_effect_active,
        "stage_ratios": stage_ratios,
    }


def apply_size_prior(
    feature: torch.Tensor,
    size_info: Optional[Dict[str, torch.Tensor]],
    scale: float = 1.0,
):
    if size_info is None:
        return feature, None, None, None
    size_proj = size_info["size_proj"]
    gate_effect = size_info["gate_effect"]
    if size_proj is None or gate_effect is None or scale <= 0.0:
        fused = feature
    else:
        fused = feature + scale * gate_effect * size_proj
    fused = torch.nan_to_num(fused, nan=0.0, posinf=1e4, neginf=-1e4)
    return fused, size_proj, size_info["gate_penalty"], size_info["confidence"]

