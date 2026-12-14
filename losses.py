"""Bayesian point supervision on a stride-eight training grid."""

import torch
from torch import nn


class PointSupervision(nn.Module):
    def __init__(self, crop=256, stride=8, sigma=8.0, background_ratio=0.15):
        super().__init__()
        axis = torch.arange(stride / 2, crop, stride)
        self.register_buffer("centers", torch.cartesian_prod(axis, axis).flip(1))
        self.scale = -0.5 / sigma**2
        self.background_ratio = background_ratio

    @torch.no_grad()
    def posterior(self, points, short_sides):
        """Each column distributes one density bin over heads and background."""
        result = []
        for xy, side in zip(points, short_sides):
            if not xy.numel():
                result.append(None)
                continue
            distances_sq = (xy[:, None] - self.centers).square().sum(-1)
            nearest = distances_sq.amin(dim=0).sqrt()
            background = (self.background_ratio * side - nearest).square()
            logits = torch.cat((distances_sq, background[None])) * self.scale
            result.append(logits.softmax(dim=0))
        return result

    def forward(self, assignment, density):
        losses = []
        for prob, values in zip(assignment, density.flatten(1)):
            if prob is None:
                losses.append(values.sum().abs())
            else:
                shares = (prob * values).sum(dim=1)
                target = torch.ones_like(shares)
                target[-1] = 0
                losses.append((shares - target).abs().sum())
        return torch.stack(losses).mean()
