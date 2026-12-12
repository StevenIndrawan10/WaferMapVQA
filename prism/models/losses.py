import torch
import torch.nn.functional as F


def asymmetric_loss(logits, targets, gamma_neg=2.0, gamma_pos=0.0, clip=0.05, eps=1e-8):
    """ASL (Ridnik et al., ICCV 2021) for multi-label presence; down-weights easy negatives."""
    p = torch.sigmoid(logits)
    p_neg = (1 - p + clip).clamp(max=1) if clip > 0 else 1 - p
    lp = targets * torch.log(p.clamp(min=eps)) * (1 - p) ** gamma_pos
    ln = (1 - targets) * torch.log(p_neg.clamp(min=eps)) * (p ** gamma_neg if clip == 0 else (1 - p_neg) ** gamma_neg)
    return -(lp + ln).mean()


def logit_adjusted_ce(logits, target, log_prior, tau=1.0, label_smoothing=0.0):
    """Menon et al. (ICLR 2021): train with logits + tau*log(prior) -> balanced-error-optimal classifier."""
    return F.cross_entropy(logits + tau * log_prior, target, label_smoothing=label_smoothing)


def mask_loss(mask_logits, mask_targets, has_mask, on, pos_weight=3.0):
    """Per-pixel BCE + soft dice on wafer pixels, only for samples with mask supervision."""
    if has_mask.sum() == 0:
        return mask_logits.sum() * 0.0
    m = mask_logits[has_mask]
    t = mask_targets[has_mask]
    o = on[has_mask].expand_as(m).float()
    pw = torch.tensor(pos_weight, device=m.device)
    bce = F.binary_cross_entropy_with_logits(m, t, pos_weight=pw, reduction="none")
    bce = (bce * o).sum() / o.sum().clamp(min=1)
    p = torch.sigmoid(m) * o
    inter = (p * t).sum((2, 3))
    denom = p.sum((2, 3)) + t.sum((2, 3))
    present = t.sum((2, 3)) > 0
    dice = 1 - (2 * inter + 1) / (denom + 1)
    dice = dice[present].mean() if present.any() else bce * 0
    return bce + dice


def masked_bce(logits, targets, has):
    if has.sum() == 0:
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logits[has], targets[has])


def fact_loss(fact_logits: dict, fact_targets: torch.Tensor, names):
    total, n = 0.0, 0
    for i, k in enumerate(names):
        y = fact_targets[:, i]
        if (y >= 0).any():
            total = total + F.cross_entropy(fact_logits[k], y, ignore_index=-1)
            n += 1
    return total / max(n, 1) if n else sum(v.sum() for v in fact_logits.values()) * 0.0
