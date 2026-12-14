"""DSINet for aligned visible and thermal images."""

import hashlib
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


SWIN_SHA256 = "70812ab6b0a7a38712409d13976df9431632466eaacf991d5e90d9a1e91f3ab1"
DSINET_SHA256 = "7c52e1c42d0c9a3ac81f40a79b324de816c12dad1403af1cc4648a675446b2f1"
SWIN_FILE = "swin_base_patch4_window12_384_22k.pth"
RELEASES = "https://github.com/Ziqiu105/DSINet/releases"
WINDOW = 12


def _digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _release_asset(name, checksum):
    cache = Path(torch.hub.get_dir()) / "checkpoints" / "DSINet" / checksum[:12]
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / name
    if not dest.exists():
        route = "download/v1.1" if name == "dsinet.pt" else "latest/download"
        try:
            torch.hub.download_url_to_file(f"{RELEASES}/{route}/{name}", str(dest), hash_prefix=checksum)
        except OSError as err:
            raise RuntimeError(f"Could not download {name}. Pass a local path instead.") from err
    if _digest(dest) != checksum:
        raise ValueError(f"Checksum mismatch for {dest}. Supply a verified local checkpoint.")
    return dest


def _read_backbone(path):
    if str(path) == "release":
        path = _release_asset(SWIN_FILE, SWIN_SHA256)
    elif _digest(path) != SWIN_SHA256:
        raise ValueError("Expected the ImageNet-22K swin_base_patch4_window12_384_22k.pth weights.")
    params = torch.load(path, map_location="cpu", weights_only=True)["model"]
    return {
        re.sub(r"^layers\.(\d+)\.downsample\.", r"downsamples.\1.", k): v
        for k, v in params.items()
        if k.startswith(("patch_embed.", "layers.")) and not k.endswith("attn_mask")
    }


def _windows(x):
    n, h, w, c = x.shape
    tiles = x.reshape(n, h // WINDOW, WINDOW, w // WINDOW, WINDOW, c)
    return tiles.transpose(2, 3).reshape(-1, WINDOW**2, c)


def _wrap_mask(h, w, x):
    # After a half-window roll, the wrapped strip on each axis is a separate region.
    y = torch.arange(h, device=x.device) >= h - WINDOW // 2
    z = torch.arange(w, device=x.device) >= w - WINDOW // 2
    regions = _windows((2 * y[:, None] + z[None, :])[None, :, :, None])
    return (regions != regions.transpose(1, 2)).to(x.dtype) * -100.0


class WindowAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.heads = channels // 32
        self.qkv = nn.Linear(channels, 3 * channels)
        self.proj = nn.Linear(channels, channels)
        span = 2 * WINDOW - 1
        self.relative_position_bias_table = nn.Parameter(torch.empty(span**2, self.heads))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        axis = torch.arange(WINDOW)
        linear = (span * axis[:, None] + axis).flatten()
        self.register_buffer("relative_position_index", linear[:, None] - linear + span**2 // 2)

    def forward(self, tiles, mask):
        batch, tokens, c = tiles.shape
        q, k, v = self.qkv(tiles).reshape(batch, tokens, 3, self.heads, 32).permute(2, 0, 3, 1, 4)
        logits = (q * (32 ** -0.5)) @ k.transpose(-1, -2)
        bias = self.relative_position_bias_table[self.relative_position_index]
        logits = logits + bias.permute(2, 0, 1)
        if mask is not None:
            logits = (logits.unflatten(0, (-1, len(mask))) + mask[:, None]).flatten(0, 1)
        attn = F.dropout(logits.softmax(-1), p=0.3, training=self.training)
        return self.proj((attn @ v).transpose(1, 2).reshape(batch, tokens, c))


class SwinBlock(nn.Module):
    def __init__(self, c, shift, drop):
        super().__init__()
        self.shift, self.drop = shift, drop
        self.norm1 = nn.LayerNorm(c)
        self.attn = WindowAttention(c)
        self.norm2 = nn.LayerNorm(c)
        self.mlp = nn.ModuleDict({"fc1": nn.Linear(c, 4 * c), "fc2": nn.Linear(4 * c, c)})

    def residual(self, x, update):
        if self.training and self.drop:
            keep = 1 - self.drop
            gate = update.new_empty((x.size(0), 1, 1, 1)).bernoulli_(keep)
            update = update * gate.div_(keep)
        return x + update

    def forward(self, x, mask):
        n, h, w, c = x.shape
        a = F.pad(self.norm1(x), (0, 0, 0, -w % WINDOW, 0, -h % WINDOW))
        hp, wp = a.shape[1:3]
        if self.shift:
            a = a.roll((-self.shift, -self.shift), (1, 2))
        tiles = self.attn(_windows(a), mask if self.shift else None)
        a = tiles.view(n, hp // WINDOW, wp // WINDOW, WINDOW, WINDOW, c)
        a = a.transpose(2, 3).reshape(n, hp, wp, c)
        if self.shift:
            a = a.roll((self.shift, self.shift), (1, 2))
        x = self.residual(x, a[:, :h, :w])
        return self.residual(x, self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x)))))


class SwinEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.ModuleDict({"proj": nn.Conv2d(3, 128, 4, 4), "norm": nn.LayerNorm(128)})
        self.layers = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        rates = iter(torch.linspace(0, 0.1, 24).tolist())
        for level, depth in enumerate((2, 2, 18, 2)):
            c = 128 << level
            blocks = nn.ModuleList(SwinBlock(c, i % 2 * (WINDOW // 2), next(rates)) for i in range(depth))
            self.layers.append(nn.ModuleDict({"blocks": blocks}))
            self.add_module(f"norm{level}", nn.LayerNorm(c))
            if level < 3:
                self.downsamples.append(nn.ModuleDict({
                    "reduction": nn.Linear(4 * c, 2 * c, bias=False), "norm": nn.LayerNorm(4 * c)
                }))

    def initialize(self, params):
        missing, extra = self.load_state_dict(params, strict=False)
        if extra or any(not (k.startswith("norm") or k.endswith("relative_position_index")) for k in missing):
            raise ValueError(f"Incompatible Swin-B weights. Missing {missing}, unexpected {extra}")

    def forward(self, image):
        x = self.patch_embed.norm(self.patch_embed.proj(image).movedim(1, -1))
        pyramid = []
        for i, stage in enumerate(self.layers):
            h, w = x.shape[1:3]
            mask = _wrap_mask(h + (-h % WINDOW), w + (-w % WINDOW), x)
            for block in stage.blocks:
                x = block(x, mask)
            if i:
                pyramid.append(getattr(self, f"norm{i}")(x).movedim(-1, 1).contiguous())
            if i < 3:
                merge = self.downsamples[i]
                padded = F.pad(x, (0, 0, 0, w % 2, 0, h % 2))
                neighbors = [padded[:, j % 2::2, j // 2::2] for j in range(4)]
                x = merge.reduction(merge.norm(torch.cat(neighbors, dim=-1)))
        return pyramid


class MapHead(nn.Module):
    def __init__(self):
        super().__init__()
        for level in (4, 3, 2):
            self.add_module(f"linear_c{level}", nn.ModuleDict({"proj": nn.Linear(64 << level, 512)}))
        self.linear_fuse = nn.Sequential(nn.Conv2d(1536, 512, 1), nn.ReLU())
        self.linear_pred = nn.Conv2d(512, 1, 1)

    def forward(self, pyramid):
        size = pyramid[0].shape[-2:]
        layers = []
        for level in (4, 3, 2):
            x = pyramid[level - 2]
            proj = getattr(self, f"linear_c{level}").proj
            z = proj(x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(x.size(0), 512, *x.shape[-2:])
            if level != 2:
                z = F.interpolate(z, size=size, mode="bilinear", align_corners=False)
            layers.append(z)
        features = self.linear_fuse(torch.cat(layers, 1))
        return self.linear_pred(F.dropout2d(features, p=0.1, training=self.training))


class PairedMasks(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.channel_proj1 = nn.Linear(c, c)
        self.channel_proj2 = nn.Linear(c, c)
        self.cross_attn = nn.ModuleDict({
            "q": nn.Linear(2 * c, c), "k1": nn.Linear(c, c), "k2": nn.Linear(c, c)
        })
        for layer in self.cross_attn.values():
            nn.init.trunc_normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)
        self.end_proj1 = nn.Linear(c, c)
        self.end_proj2 = nn.Linear(c, c)

    def forward(self, rgb, thermal):
        r = F.relu(self.channel_proj1(rgb.flatten(2).transpose(1, 2)))
        t = F.relu(self.channel_proj2(thermal.flatten(2).transpose(1, 2)))
        q = self.cross_attn.q(torch.cat((r, t), -1))
        scale = q.size(-1) ** -0.5
        masks = (self.end_proj1(q * self.cross_attn.k1(r) * scale),
                 self.end_proj2(q * self.cross_attn.k2(t) * scale))
        return tuple(mask.sigmoid().transpose(1, 2).reshape_as(rgb).contiguous() for mask in masks)


class DSINet(nn.Module):
    """The six returned tensors are D_R, D_T, D_F, W_R, W_T and the RGB gain."""

    def __init__(self, pretrained=None):
        super().__init__()
        self.backbone_rgb = SwinEncoder()
        self.backbone_t = SwinEncoder()
        self.decode_head_rgb = MapHead()
        self.decode_head_t = MapHead()
        self.FFMs = nn.ModuleList(PairedMasks(c) for c in (256, 512, 1024))
        self.decode_head_w_rgb = MapHead()
        self.decode_head_w_t = MapHead()
        self.k = nn.Parameter(torch.tensor([10.0]))
        self.b = nn.Parameter(torch.tensor([0.44]))
        if pretrained is not None:
            weights = _read_backbone(pretrained)
            self.backbone_rgb.initialize(weights)
            self.backbone_t.initialize(weights)
        for head in (self.decode_head_rgb, self.decode_head_t, self.decode_head_w_rgb, self.decode_head_w_t):
            for layer in (head.linear_fuse[0], head.linear_pred):
                nn.init.kaiming_normal_(layer.weight, mode="fan_in")

    def forward(self, images, value):
        rgb = self.backbone_rgb(images[0])
        thermal = self.backbone_t(images[1])
        calibrated_r, calibrated_t = [], []
        for masks, r, t in zip(self.FFMs, rgb, thermal):
            ar, at = masks(r, t)
            calibrated_r.append(ar * r)
            calibrated_t.append(at * t)
        dr = self.decode_head_rgb(rgb)
        dt = self.decode_head_t(thermal)
        wr = self.decode_head_w_rgb(calibrated_r)
        wt = self.decode_head_w_t(calibrated_t)
        level = value.reshape(dr.size(0), -1).mean(1).to(self.k.dtype)
        gain = (1 + torch.exp(-self.k * (level - self.b))).reciprocal().view(-1, 1, 1, 1)
        return dr, dt, gain * (dr * wr) + dt * wt, wr, wt, gain.expand_as(dr)


def load_model(checkpoint, device):
    if str(checkpoint) == "release":
        checkpoint = _release_asset("dsinet.pt", DSINET_SHA256)
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net = DSINet()
    net.load_state_dict(data["model"], strict=True)
    return net.to(device).eval()
