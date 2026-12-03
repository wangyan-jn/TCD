#!/usr/bin/env python3
"""Deterministic, test-only evaluation for TCD.

Paper mapping:
  - ``TCD.gamma_head`` and ``TCD.temporal_proj`` implement TCW.
  - ``TrackGraphModule`` and ``TrackNodeSTEncoder`` implement TCG.
  - CCL is a training-only objective and is therefore absent from inference.

The evaluator reads the fixed test frames and cached object trajectories,
loads one final model checkpoint, and reports single-view Acc@1 and Acc@5.
No test-time augmentation or training-time optimization is performed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from evaluation.inputs import INPUT_HELP, decode_frames, load_inputs

PACKAGE_ROOT = Path(__file__).resolve().parent


class DeepScoreMLP(nn.Module):

    def __init__(self, embed: int, depth: int=4):
        super().__init__()
        if depth < 4:
            raise ValueError('causal scorer depth must be at least 4')
        hidden = embed
        layers = [nn.LayerNorm(embed)]
        dim = embed
        for _ in range(depth - 1):
            layers.append(nn.Linear(dim, hidden))
            layers.append(nn.GELU())
            dim = hidden
        layers.append(nn.Linear(dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TrackNodeSTEncoder(nn.Module):
    """Spatiotemporal trajectory-node encoder (E3 node-construction upgrade).

    Replaces the order-blind "per-frame RoI mean, then temporal mean" node
    with three lightweight components:
      (a) box-coordinate encoding: per-frame normalized (cx,cy,w,h) plus the
          adjacent-frame delta, projected and added to the frame RoI feature,
          so nodes know WHERE the object is and how it moves;
      (b) time-aware aggregation: a learnable temporal embedding feeds a small
          scoring head whose masked softmax replaces the uniform temporal
          mean, so nodes are sensitive to frame order;
      (c) explicit change encoding: masked mean of adjacent-frame feature
          differences projected onto the node (trajectory = content + change).
    Every new path ends in a zero-initialized linear, so a checkpoint trained
    with mean-pooled nodes resumes at exactly its original function.
    """

    def __init__(self, embed: int=768, num_frames: int=8, hidden: int=192):
        super().__init__()
        self.coord_mlp = nn.Sequential(nn.Linear(8, hidden), nn.GELU(), nn.Linear(hidden, embed))
        nn.init.zeros_(self.coord_mlp[-1].weight)
        nn.init.zeros_(self.coord_mlp[-1].bias)
        self.time_embed = nn.Parameter(torch.empty(1, 1, num_frames, embed))
        nn.init.trunc_normal_(self.time_embed, std=0.02)
        self.frame_score = nn.Sequential(nn.LayerNorm(embed), nn.Linear(embed, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.frame_score[-1].weight)
        nn.init.zeros_(self.frame_score[-1].bias)
        self.motion_proj = nn.Linear(embed, embed)
        nn.init.zeros_(self.motion_proj.weight)
        nn.init.zeros_(self.motion_proj.bias)

    def forward(self, frame_feats, frame_valid, boxes):
        valid = frame_valid.to(frame_feats.dtype)
        (x1, y1, x2, y2) = boxes.to(frame_feats.dtype).unbind(-1)
        geo = torch.stack(((x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1), dim=-1)
        delta = torch.diff(geo, dim=2, prepend=geo[:, :, :1])
        coord = self.coord_mlp(torch.cat((geo, delta), dim=-1))
        h = frame_feats + coord * valid.unsqueeze(-1)
        T = h.shape[2]
        score = self.frame_score(h + self.time_embed[:, :, :T].to(h.dtype))
        score = score.squeeze(-1).masked_fill(valid <= 0, -10000.0)
        attn = torch.softmax(score, dim=2) * valid
        attn = attn / attn.sum(2, keepdim=True).clamp_min(1e-06)
        content = (attn.unsqueeze(-1) * h).sum(2)
        dfeat = torch.diff(h, dim=2)
        pair_valid = (valid[:, :, 1:] * valid[:, :, :-1]).unsqueeze(-1)
        motion = (dfeat * pair_valid).sum(2) / pair_valid.sum(2).clamp_min(1.0)
        return content + self.motion_proj(motion)


class TrackGraphModule(nn.Module):
    """E3: trajectory temporal causal graph with edge masking (design 2).

    Nodes = tracked instances (RoI-pooled from backbone spatial tokens).
    Edge weight = temporal-overlap x semantic-similarity (doc 4.1).
    Causal edge mask = soft gate from per-node causal scores (doc 4.2,
    differentiable version of the binary high/low-causal cut).
    Two rounds of masked attention message passing (doc 4.3).
    With ``st_nodes`` the nodes are built by TrackNodeSTEncoder (coordinate +
    order-aware aggregation + change encoding) instead of the temporal mean.
    """

    def __init__(self, embed: int=768, layers: int=2, topk: int=3, causal_depth: int=4, st_nodes: bool=False, num_frames: int=8):
        super().__init__()
        self.st_encoder = TrackNodeSTEncoder(embed, num_frames=num_frames) if st_nodes else None
        self.node_norm = nn.LayerNorm(embed)
        self.causal_score = DeepScoreMLP(embed, depth=causal_depth)
        self.edge_score = nn.Sequential(nn.Linear(embed * 2, embed // 4), nn.GELU(), nn.Linear(embed // 4, 1))
        self.topk = topk
        self.layers = nn.ModuleList()
        for _ in range(layers):
            self.layers.append(nn.ModuleDict({'q': nn.Linear(embed, embed), 'k': nn.Linear(embed, embed), 'v': nn.Linear(embed, embed), 'norm': nn.LayerNorm(embed)}))

    def forward(self, node_feats, node_mask, time_overlap, frame_feats=None, frame_valid=None, boxes=None, return_nodes=False):
        if self.st_encoder is not None and frame_feats is not None:
            node_feats = self.st_encoder(frame_feats, frame_valid, boxes)
        x = self.node_norm(node_feats)
        beta = torch.sigmoid(self.causal_score(x)).squeeze(-1)
        probe = getattr(self, 'probe_mode', 'none')
        if probe in ('drop_high', 'drop_low'):
            k = min(int(getattr(self, 'probe_k', 3)), beta.shape[1])
            rank = beta if probe == 'drop_high' else -beta
            rank = rank.masked_fill(node_mask <= 0, float('-inf'))
            drop_idx = rank.topk(k, dim=-1).indices
            node_mask = node_mask.clone()
            node_mask.scatter_(1, drop_idx, 0.0)
        elif probe == 'beta_invert':
            beta = 1.0 - beta
        elif probe == 'beta_const':
            beta = torch.full_like(beta, float(getattr(self, 'probe_const', 0.5)))
        elif probe == 'beta_random':
            beta = torch.rand_like(beta)
        dump = getattr(self, 'probe_dump', None)
        if dump is not None:
            dump.append((beta.detach().float().cpu(), node_mask.detach().float().cpu()))
        track_weight = node_mask.unsqueeze(-1)
        track_pooled = (x * track_weight).sum(1) / track_weight.sum(1).clamp_min(1e-06)
        pair_valid = node_mask.unsqueeze(1) * node_mask.unsqueeze(2)
        unit = F.normalize(x, dim=-1)
        semantic = (unit @ unit.transpose(1, 2) + 1.0) * 0.5
        adjacency = time_overlap * semantic * pair_valid
        topk = min(self.topk, adjacency.shape[-1])
        keep = torch.zeros_like(adjacency)
        indices = adjacency.topk(topk, dim=-1).indices
        keep.scatter_(-1, indices, 1.0)
        adjacency = adjacency * keep
        target_high_source_low = beta.unsqueeze(2) * (1.0 - beta.unsqueeze(1))
        causal_mask = 1.0 - target_high_source_low
        xi = x.unsqueeze(2).expand(-1, -1, x.shape[1], -1)
        xj = x.unsqueeze(1).expand(-1, x.shape[1], -1, -1)
        learned_edge = torch.sigmoid(self.edge_score(torch.cat((xi, xj), dim=-1))).squeeze(-1)
        edge_mask = adjacency * causal_mask * learned_edge
        for layer in self.layers:
            (q, k, v) = (layer['q'](x), layer['k'](x), layer['v'](x))
            attn = q @ k.transpose(1, 2) / math.sqrt(q.shape[-1])
            attn = attn.masked_fill(pair_valid == 0, -10000.0)
            attn = attn.softmax(-1) * edge_mask
            attn = attn / attn.sum(-1, keepdim=True).clamp_min(1e-06)
            x = layer['norm'](x + attn @ v)
        weight = (beta * node_mask).unsqueeze(-1)
        pooled = (x * weight).sum(1) / weight.sum(1).clamp_min(1e-06)
        if return_nodes:
            return (pooled, track_pooled, beta, node_feats)
        return (pooled, track_pooled, beta)


NORMALIZE = transforms.Normalize(
    mean=(0.486, 0.457, 0.407), std=(0.229, 0.224, 0.225)
)
IMAGE_SIZE = (224, 224)


def _frame_tensor(path: Path | BytesIO) -> torch.Tensor:
    """Plain deterministic test transform: RGB, 224x224 resize, normalization."""
    with Image.open(path) as image:
        image = image.convert("RGB").resize(IMAGE_SIZE, Image.BILINEAR)
        return NORMALIZE(transforms.ToTensor()(image))


class _FrameDataset(Dataset):
    def __init__(self, root: Path, dataset: str):
        cache = PACKAGE_ROOT / "evaluation" / "tracks" / f"{dataset}.npz"
        self.video_ids, self.labels, self.frame_paths, self.boxes = load_inputs(dataset, root, cache)

    def __len__(self) -> int:
        return len(self.video_ids)

    def __getitem__(self, index: int):
        clip = torch.stack([_frame_tensor(path) for path in decode_frames(self.frame_paths[index])])
        return (
            clip,
            int(self.labels[index]),
            self.video_ids[index],
            torch.from_numpy(self.boxes[index]),
        )


class TCD(nn.Module):
    """Final TCD inference graph (TCW + TCG on InternVideo2-B).

    CCL changes the learned checkpoint during training but adds no inference
    branch, so this class contains only the feed-forward components used at
    test time.
    """

    def __init__(
        self,
        num_classes: int,
        *,
        max_tracks: int,
        aux_weight: float,
        graph_topk: int = 3,
        causal_depth: int = 4,
        num_frames: int = 8,
        use_flash_attention: bool = False,
    ):
        super().__init__()
        from evaluation.internvideo2.internvideo2flashattention import (
            internvideo2_base_patch14_224,
        )

        self.backbone = internvideo2_base_patch14_224(
            pretrained=False,
            num_classes=num_classes,
            num_frames=num_frames,
            use_flash_attn=use_flash_attention,
            use_checkpoint=False,
            checkpoint_num=0,
        )
        embed = 768

        # TCW: score frame features, aggregate them, and add the residual.
        self.gamma_head = nn.Sequential(
            nn.LayerNorm(embed),
            nn.Linear(embed, embed // 4),
            nn.GELU(),
            nn.Linear(embed // 4, 1),
        )
        self.temporal_proj = nn.Linear(embed, embed)
        self.temporal_aux_head = nn.Linear(embed, num_classes, bias=False)
        self.gate = nn.Parameter(torch.ones(1))

        # TCG: construct and sparsely propagate object-trajectory nodes.
        self.graph = TrackGraphModule(
            embed,
            topk=graph_topk,
            causal_depth=causal_depth,
            st_nodes=True,
            num_frames=num_frames,
        )
        self.graph_proj = nn.Linear(embed, embed)
        self.track_proj = nn.Linear(embed, embed)
        self.graph_aux_head = nn.Linear(embed, num_classes, bias=False)
        self.track_aux_head = nn.Linear(embed, num_classes, bias=False)
        self.graph_gate = nn.Parameter(torch.ones(1))
        self.track_gate = nn.Parameter(torch.ones(1))
        self.e3_aux_logits_weight = aux_weight
        self.max_tracks = max_tracks

    def forward(self, clips: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        global_feat, spatial = self._forward_tokens(clips)
        batch, time, locations, channels = spatial.shape
        grid = int(math.sqrt(locations))
        fmap = spatial.reshape(batch, time, grid, grid, channels)
        temporal_feat = spatial.mean(dim=2)

        gamma = torch.softmax(self.gamma_head(temporal_feat).squeeze(-1), dim=1)
        temporal_weighted = (gamma.unsqueeze(-1) * temporal_feat).sum(1)
        fused = global_feat + self.gate * self.temporal_proj(temporal_weighted)

        nodes, node_mask, spans, frame_mean, frame_valid = self._pool_track_nodes(
            fmap, boxes
        )
        intersection = (spans.unsqueeze(1) * spans.unsqueeze(2)).sum(-1)
        union = (
            (spans.unsqueeze(1) + spans.unsqueeze(2)) > 0
        ).float().sum(-1)
        time_overlap = intersection / union.clamp_min(1e-6)
        graph_feat, track_feat, _ = self.graph(
            nodes,
            node_mask,
            time_overlap,
            frame_feats=frame_mean,
            frame_valid=frame_valid,
            boxes=boxes,
        )
        fused = (
            fused
            + self.graph_gate * self.graph_proj(graph_feat)
            + self.track_gate * self.track_proj(track_feat)
        )
        logits = self.backbone.head(self.backbone.fc_dropout(fused))
        aux_logits = (
            self.graph_aux_head(graph_feat)
            + self.temporal_aux_head(temporal_weighted)
            + self.track_aux_head(track_feat)
        )
        return logits + self.e3_aux_logits_weight * aux_logits

    @staticmethod
    def _pool_track_nodes(fmap: torch.Tensor, boxes: torch.Tensor):
        """RoI-pool spatial tokens into per-frame and per-trajectory features."""
        _, _, grid, _, _ = fmap.shape
        present = boxes.sum(-1) > 0
        x1, y1, x2, y2 = boxes.unbind(-1)
        c0 = torch.trunc(x1 * grid).long().clamp(0, grid)
        c1 = (torch.trunc(x2 * grid).long() + 1).clamp(0, grid)
        r0 = torch.trunc(y1 * grid).long().clamp(0, grid)
        r1 = (torch.trunc(y2 * grid).long() + 1).clamp(0, grid)
        rows = torch.arange(grid, device=fmap.device).view(1, 1, 1, grid, 1)
        cols = torch.arange(grid, device=fmap.device).view(1, 1, 1, 1, grid)
        roi = (
            present[..., None, None]
            & (rows >= r0[..., None, None])
            & (rows < r1[..., None, None])
            & (cols >= c0[..., None, None])
            & (cols < c1[..., None, None])
        )
        roi_float = roi.to(fmap.dtype)
        pixel_count = roi_float.sum(dim=(-1, -2))
        frame_valid = pixel_count > 0
        frame_sum = torch.einsum("bktxy,btxyc->bktc", roi_float, fmap)
        frame_mean = frame_sum / pixel_count.clamp_min(1).unsqueeze(-1)
        nodes = (
            (frame_mean * frame_valid.unsqueeze(-1)).sum(2)
            / frame_valid.sum(2).clamp_min(1).unsqueeze(-1)
        )
        node_mask = frame_valid.any(2).to(fmap.dtype)
        return (
            nodes,
            node_mask,
            present.to(fmap.dtype),
            frame_mean,
            frame_valid.to(fmap.dtype),
        )

    def _forward_tokens(self, clips: torch.Tensor):
        """Run InternVideo2 and retain its ordered spatial token sequence."""
        backbone = self.backbone
        if hasattr(backbone, "forward_tokens"):
            return backbone.forward_tokens(clips)
        tokens = backbone.patch_embed(clips.type(backbone.dtype))
        batch, time, locations, channels = tokens.shape
        tokens = tokens.view(batch, time * locations, channels)
        cls_tokens = backbone.cls_token.expand(batch, -1, -1)
        tokens = torch.cat((cls_tokens, tokens), dim=1)
        tokens = tokens + backbone.pos_embed
        residual = None
        for block in backbone.blocks:
            if isinstance(tokens, tuple) and len(tokens) == 2:
                tokens, residual = tokens
            tokens = block(tokens, residual=residual)
        if isinstance(tokens, tuple) and len(tokens) == 2:
            tokens, residual = tokens
            if residual is not None:
                tokens = tokens + residual
        spatial = tokens[:, 1:, :].reshape(
            batch, time, locations, channels
        )
        pooled = backbone.clip_projector(tokens)
        global_feat = backbone.fc_norm(pooled)
        return global_feat, spatial


def _accuracy(logits: torch.Tensor, labels: torch.Tensor) -> tuple[int, int]:
    top5 = logits.topk(5, dim=1).indices
    correct = top5.eq(labels[:, None])
    return int(correct[:, :1].any(1).sum()), int(correct.any(1).sum())


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    """Compute exact single-run Acc@1 and Acc@5 over every protocol sample."""
    model.eval()
    top1 = top5 = count = 0
    use_bf16 = getattr(model, "use_bf16", False)
    for clips, labels, _, boxes in loader:
        clips = clips.to(device, non_blocking=True).permute(0, 2, 1, 3, 4)
        labels = labels.to(device, non_blocking=True)
        boxes = boxes.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(clips.float(), boxes)
        batch_top1, batch_top5 = _accuracy(logits, labels)
        top1 += batch_top1
        top5 += batch_top5
        count += labels.numel()
    return 100.0 * top1 / count, 100.0 * top5 / count, count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate TCD on the paper's test clips.",
        epilog=INPUT_HELP, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset", required=True, choices=("msrvtt", "activitynet", "ssv2")
    )
    parser.add_argument("--data-root", type=Path, help="Dataset directory (default: data/<dataset>).")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, help="Videos per batch (SSv2: 64, other datasets: 16)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    batch_size = args.batch_size if args.batch_size is not None else (64 if args.dataset == "ssv2" else 16)
    if batch_size < 1:
        parser.error("--batch-size must be positive")

    seed = {"msrvtt": 42, "activitynet": 42, "ssv2": 11}[args.dataset]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False

    classes, tracks, aux_weight = {
        "msrvtt": (20, 4, 0.15),
        "activitynet": (200, 4, 0.15),
        "ssv2": (174, 9, 0.20),
    }[args.dataset]
    use_flash_attention = use_bf16 = args.dataset == "ssv2"
    checkpoint = args.checkpoint or PACKAGE_ROOT / "checkpoints" / f"{args.dataset}.pt"
    if not checkpoint.is_file():
        parser.error(f"Missing {checkpoint}. Download the dataset's checkpoint from the README.")
    data_root = args.data_root or PACKAGE_ROOT / "data" / args.dataset
    dataset = _FrameDataset(data_root, args.dataset)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    device = torch.device(args.device)
    model = TCD(
        classes,
        max_tracks=tracks,
        aux_weight=aux_weight,
        use_flash_attention=use_flash_attention,
    ).to(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    unexpected_toc = [key for key in state if key.startswith("toc_proj.")]
    for key in unexpected_toc:
        del state[key]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}"
        )
    model.use_bf16 = use_bf16
    top1, top5, count = evaluate(model, loader, device)
    try:
        checkpoint_label = str(checkpoint.resolve().relative_to(PACKAGE_ROOT))
    except ValueError:
        checkpoint_label = checkpoint.name
    result = {
        "dataset": args.dataset,
        "checkpoint": checkpoint_label,
        "samples": count,
        "Acc@1": top1,
        "Acc@5": top5,
        "seed": seed,
        "views": 1,
        "batch_size": batch_size,
    }
    print(json.dumps(result, indent=2))
    output = args.output or PACKAGE_ROOT / "results" / f"{args.dataset}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
