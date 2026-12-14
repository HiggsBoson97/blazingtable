#!/usr/bin/env python3
"""Standalone CoreML FP16 model converter for Blazingtable v0.9.0.

Invoked ONLY during `blazingtable models install` (never at inference/render
time). Converts verified upstream weights into Apple Silicon CoreML `.mlpackage`
bundles:

  - `ansel_raw_denoise`: `denoise-large-single-v1.anselnn` ->
      `ansel_raw_denoise_large_512.mlpackage`
      (5-channel [mosaic, R, G, B, sigma] -> 1-channel denoised mosaic, 512x512)
  - `scunet_rgb_denoise`: `scunet_color_real_psnr.pth` ->
      `scunet_color_real_psnr_256.mlpackage`
      (static rank-<=5 WMSA SCUNet, 3-channel RGB 256x256, FP16)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple


CANONICAL_SPECS = {
    "ansel_raw_denoise": {
        "input_filename": "denoise-large-single-v1.anselnn",
        "output_filename": "ansel_raw_denoise_large_512.mlpackage",
        "sha256": "bc5ef61637a3d63902bee2d367995e8b1d1219d1062268458ea71d550a43ae35",
    },
    "scunet_rgb_denoise": {
        "input_filename": "scunet_color_real_psnr.pth",
        "output_filename": "scunet_color_real_psnr_256.mlpackage",
        "sha256": "fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def verify_file_sha256(path: Path, expected: str) -> None:
    actual = sha256_file(path)
    if actual != expected.lower():
        raise RuntimeError(
            f"SHA256 mismatch for {path.name}: expected {expected.lower()}, got {actual}"
        )


def _require_deps():
    missing = []
    for mod in ("numpy", "torch", "coremltools"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        raise RuntimeError(
            "Missing Python conversion dependencies: "
            + ", ".join(missing)
            + f" (active python: {sys.executable}). "
            + "Install torch, numpy, and coremltools in this environment or pass --python <path>."
        )


def _save_mlpackage_atomic(mlmodel, out_pkg: Path) -> None:
    out_pkg.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_pkg.parent / f".tmp_{out_pkg.stem}_{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        tmp_pkg = tmp_dir / out_pkg.name
        mlmodel.save(str(tmp_pkg))
        if out_pkg.exists():
            shutil.rmtree(out_pkg)
        shutil.move(str(tmp_pkg), str(out_pkg))
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 1. Ansel Unified Bayer + X-Trans RAW Denoise UNet
# ---------------------------------------------------------------------------
def convert_ansel_raw_denoise(
    input_path: Path,
    output_path: Path,
    expected_sha256: Optional[str] = None,
    verify_parity: bool = True,
) -> Dict[str, object]:
    import coremltools as ct
    import numpy as np
    import torch
    import torch.nn as nn

    if not input_path.is_file():
        raise FileNotFoundError(f"Input weights file not found: {input_path}")
    if expected_sha256:
        verify_file_sha256(input_path, expected_sha256)

    def conv_block(cin: int, cout: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1),
            nn.GELU(),
        )

    class AnselUNet(nn.Module):
        def __init__(self, base: int = 32, depth: int = 4, in_channels: int = 5, out_channels: int = 1):
            super().__init__()
            self.out_channels = out_channels
            widths = [base * (2 ** i) for i in range(depth + 1)]
            self.enc = nn.ModuleList()
            self.down = nn.ModuleList()
            cin = in_channels
            for w in widths[:-1]:
                self.enc.append(conv_block(cin, w))
                self.down.append(nn.Conv2d(w, w, 2, stride=2))
                cin = w
            self.bottleneck = conv_block(widths[-2], widths[-1])
            self.up = nn.ModuleList()
            self.dec = nn.ModuleList()
            for w_skip, w in zip(reversed(widths[:-1]), reversed(widths[1:])):
                self.up.append(nn.Conv2d(w, w_skip, 1))
                self.dec.append(conv_block(2 * w_skip, w_skip))
            self.head = nn.Conv2d(widths[0], out_channels, 3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            signal = x[:, : self.out_channels]
            skips = []
            h = x
            for enc, down in zip(self.enc, self.down):
                h = enc(h)
                skips.append(h)
                h = down(h)
            h = self.bottleneck(h)
            for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
                h = up(nn.functional.interpolate(h, scale_factor=2, mode="nearest"))
                h = dec(torch.cat([skip, h], dim=1))
            return signal - self.head(h)

    with open(input_path, "rb") as f:
        magic = f.read(8)
        if magic != b"ANSELDN1":
            raise RuntimeError(f"Invalid .anselnn magic header: {magic!r}")
        hlen = struct.unpack("<I", f.read(4))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        payload = f.read()

    cfg = hdr["cfg"]
    base = int(cfg.get("base", 32))
    depth = int(cfg.get("depth", 4))
    in_ch = int(cfg.get("in_channels", 5))
    out_ch = int(cfg.get("out_channels", 1))
    if in_ch != 5 or out_ch != 1:
        raise RuntimeError(f"Unexpected Ansel UNet channels: in={in_ch}, out={out_ch}")

    model = AnselUNet(base=base, depth=depth, in_channels=in_ch, out_channels=out_ch)
    sd = {}
    for t in hdr["tensors"]:
        count = int(np.prod(t["shape"]))
        arr = np.frombuffer(payload, dtype=np.float32, count=count, offset=t["offset"]).copy()
        sd[t["name"]] = torch.from_numpy(arr.reshape(t["shape"]))
    model.load_state_dict(sd, strict=True)
    model.eval()

    tile = 512
    ex = torch.zeros(1, 5, tile, tile, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(model, ex)

    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="mosaic_in", shape=(1, 5, tile, tile), dtype=np.float32)],
        outputs=[ct.TensorType(name="mosaic_out", dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS14,
        skip_model_load=True,
    )
    _save_mlpackage_atomic(mlmodel, output_path)

    metrics: Dict[str, object] = {
        "model": "ansel_raw_denoise",
        "params": sum(p.numel() for p in model.parameters()),
        "output": str(output_path),
    }

    if verify_parity:
        rng = np.random.default_rng(1234)
        sample = np.zeros((1, 5, tile, tile), dtype=np.float32)
        sample[0, 0] = np.clip(0.35 + rng.normal(0.0, 0.03, (tile, tile)), 0.0, 1.0)
        sample[0, 1, 0::2, 0::2] = 1.0
        sample[0, 2, 0::2, 1::2] = 1.0
        sample[0, 2, 1::2, 0::2] = 1.0
        sample[0, 3, 1::2, 1::2] = 1.0
        sample[0, 4] = 0.02
        with torch.no_grad():
            ref = model(torch.from_numpy(sample)).numpy()
        loaded = ct.models.MLModel(str(output_path), compute_units=ct.ComputeUnit.ALL)
        pred = loaded.predict({"mosaic_in": sample})["mosaic_out"]
        nan_count = int(np.isnan(pred).sum() + np.isinf(pred).sum())
        mae = float(np.abs(pred - ref).mean())
        if nan_count != 0:
            raise RuntimeError(f"ansel_raw_denoise parity check failed: nan_count={nan_count}")
        if mae >= 2e-3:
            raise RuntimeError(f"ansel_raw_denoise FP16 MAE too high: {mae:.6e}")
        metrics["mae"] = mae
        metrics["nan_count"] = nan_count

    return metrics


# ---------------------------------------------------------------------------
# 2. SCUNet-color-real-psnr (Pure PyTorch, Static Rank-<=5 WMSA, CoreML FP16)
# ---------------------------------------------------------------------------
def convert_scunet_rgb_denoise(
    input_path: Path,
    output_path: Path,
    expected_sha256: Optional[str] = None,
    verify_parity: bool = True,
) -> Dict[str, object]:
    import coremltools as ct
    import numpy as np
    import torch
    import torch.nn as nn

    if not input_path.is_file():
        raise FileNotFoundError(f"Input weights file not found: {input_path}")
    if expected_sha256:
        verify_file_sha256(input_path, expected_sha256)

    def _cyclic_shift_2d(x: torch.Tensor, dy: int, dx: int, h: int, w: int) -> torch.Tensor:
        # Replaces torch.roll for clean static CoreML MIL lowering.
        # x: [B, H, W, C]
        if dy != 0:
            s = dy % h
            if s != 0:
                x = torch.cat((x[:, s:, :, :], x[:, :s, :, :]), dim=1)
        if dx != 0:
            s = dx % w
            if s != 0:
                x = torch.cat((x[:, :, s:, :], x[:, :, :s, :]), dim=2)
        return x

    def _build_shift_mask(nh: int, nw: int, ws: int, shift: int) -> torch.Tensor:
        # Exact SW-MSA attention mask matching cszn/SCUNet, materialized as
        # float additive mask (-1e4 on masked positions) of shape [nh*nw, 1, ws*ws, ws*ws].
        m = torch.zeros((nh, nw, ws, ws, ws, ws), dtype=torch.bool)
        s = ws - shift
        m[-1, :, :s, :, s:, :] = True
        m[-1, :, s:, :, :s, :] = True
        m[:, -1, :, :s, :, s:] = True
        m[:, -1, :, s:, :, :s] = True
        m = m.reshape(nh * nw, 1, ws * ws, ws * ws)
        out = torch.zeros_like(m, dtype=torch.float32)
        out = out.masked_fill(m, -1e4)
        return out

    class StaticWMSA(nn.Module):
        def __init__(
            self,
            input_dim: int,
            output_dim: int,
            head_dim: int,
            window_size: int,
            wtype: str,
            spatial_res: int,
        ):
            super().__init__()
            self.input_dim = input_dim
            self.output_dim = output_dim
            self.head_dim = head_dim
            self.scale = head_dim ** -0.5
            self.n_heads = input_dim // head_dim
            self.window_size = window_size
            self.type = wtype
            self.spatial_res = spatial_res
            self.embedding_layer = nn.Linear(input_dim, 3 * input_dim, bias=True)
            self.relative_position_params = nn.Parameter(
                torch.zeros((self.n_heads, 2 * window_size - 1, 2 * window_size - 1))
            )
            self.linear = nn.Linear(input_dim, output_dim)

            # Static buffers populated once before tracing so forward uses rank <= 5 only.
            self.register_buffer(
                "_static_rel_bias",
                torch.zeros((1, self.n_heads, window_size * window_size, window_size * window_size), dtype=torch.float32),
                persistent=False,
            )
            nh = spatial_res // window_size
            nw = spatial_res // window_size
            shift = window_size // 2
            self.register_buffer(
                "_static_shift_mask",
                _build_shift_mask(nh, nw, window_size, shift) if wtype != "W" else torch.zeros((1, 1, 1, 1), dtype=torch.float32),
                persistent=False,
            )

        def bake_static_buffers(self) -> None:
            ws = self.window_size
            coords = torch.tensor([[i, j] for i in range(ws) for j in range(ws)], dtype=torch.long)
            rel = coords[:, None, :] - coords[None, :, :] + ws - 1
            rel_bias = self.relative_position_params[:, rel[:, :, 0], rel[:, :, 1]].detach().clone()
            self._static_rel_bias.copy_(rel_bias.unsqueeze(0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Input x: [1, H, W, C] with static H=W=self.spatial_res divisible by window_size.
            ws = self.window_size
            h = self.spatial_res
            w = self.spatial_res
            c = self.input_dim
            nh = h // ws
            nw = w // ws
            nwin = nh * nw
            npix = ws * ws
            nheads = self.n_heads

            if self.type != "W":
                x = _cyclic_shift_2d(x, ws // 2, ws // 2, h, w)

            # Squeeze B=1 so reshape/permute never exceeds rank 5!
            x3 = x.squeeze(0)  # [H, W, C]
            x5 = x3.reshape(nh, ws, nw, ws, c).permute(0, 2, 1, 3, 4)  # [nh, nw, ws, ws, C] (rank 5)
            xw = x5.reshape(nwin, npix, c)  # [nwin, npix, C] (rank 3)

            qkv = self.embedding_layer(xw)  # [nwin, npix, 3*C] (rank 3)
            qkv = qkv.reshape(nwin, npix, 3, nheads, self.head_dim).permute(2, 0, 3, 1, 4)  # rank 5
            q, k, v = qkv[0], qkv[1], qkv[2]  # [nwin, nheads, npix, head_dim] (rank 4)

            sim = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # rank 4
            sim = sim + self._static_rel_bias  # [1, nheads, npix, npix]
            if self.type != "W":
                sim = sim + self._static_shift_mask  # [nwin, 1, npix, npix]

            probs = torch.softmax(sim, dim=-1)
            out = torch.matmul(probs, v).permute(0, 2, 1, 3).reshape(nwin, npix, c)  # rank 3
            out = self.linear(out)
            out = out.reshape(nh, nw, ws, ws, c).permute(0, 2, 1, 3, 4).reshape(1, h, w, c)  # rank 5 -> 4

            if self.type != "W":
                out = _cyclic_shift_2d(out, h - (ws // 2), w - (ws // 2), h, w)
            return out

    class Block(nn.Module):
        def __init__(self, dim: int, head_dim: int, window_size: int, wtype: str, res: int):
            super().__init__()
            effective_type = "W" if res <= window_size else wtype
            self.ln1 = nn.LayerNorm(dim)
            self.msa = StaticWMSA(dim, dim, head_dim, window_size, effective_type, res)
            self.ln2 = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(
                nn.Linear(dim, 4 * dim),
                nn.GELU(),
                nn.Linear(4 * dim, dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.msa(self.ln1(x))
            x = x + self.mlp(self.ln2(x))
            return x

    class ConvTransBlock(nn.Module):
        def __init__(self, conv_dim: int, trans_dim: int, head_dim: int, window_size: int, wtype: str, res: int):
            super().__init__()
            self.conv_dim = conv_dim
            self.trans_dim = trans_dim
            self.trans_block = Block(trans_dim, head_dim, window_size, wtype, res)
            ch = conv_dim + trans_dim
            self.conv1_1 = nn.Conv2d(ch, ch, 1, 1, 0, bias=True)
            self.conv1_2 = nn.Conv2d(ch, ch, 1, 1, 0, bias=True)
            self.conv_block = nn.Sequential(
                nn.Conv2d(conv_dim, conv_dim, 3, 1, 1, bias=False),
                nn.ReLU(True),
                nn.Conv2d(conv_dim, conv_dim, 3, 1, 1, bias=False),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            conv_x, trans_x = torch.split(self.conv1_1(x), (self.conv_dim, self.trans_dim), dim=1)
            conv_x = self.conv_block(conv_x) + conv_x
            trans_x = trans_x.permute(0, 2, 3, 1)
            trans_x = self.trans_block(trans_x)
            trans_x = trans_x.permute(0, 3, 1, 2)
            res = self.conv1_2(torch.cat((conv_x, trans_x), dim=1))
            return x + res

    class StaticSCUNet(nn.Module):
        def __init__(self, in_nc: int = 3, config=(4, 4, 4, 4, 4, 4, 4), dim: int = 64, input_resolution: int = 256):
            super().__init__()
            head_dim = 32
            ws = 8
            self.m_head = nn.Sequential(nn.Conv2d(in_nc, dim, 3, 1, 1, bias=False))
            self.m_down1 = nn.Sequential(
                *[ConvTransBlock(dim // 2, dim // 2, head_dim, ws, "W" if i % 2 == 0 else "SW", input_resolution) for i in range(config[0])],
                nn.Conv2d(dim, 2 * dim, 2, 2, 0, bias=False),
            )
            self.m_down2 = nn.Sequential(
                *[ConvTransBlock(dim, dim, head_dim, ws, "W" if i % 2 == 0 else "SW", input_resolution // 2) for i in range(config[1])],
                nn.Conv2d(2 * dim, 4 * dim, 2, 2, 0, bias=False),
            )
            self.m_down3 = nn.Sequential(
                *[ConvTransBlock(2 * dim, 2 * dim, head_dim, ws, "W" if i % 2 == 0 else "SW", input_resolution // 4) for i in range(config[2])],
                nn.Conv2d(4 * dim, 8 * dim, 2, 2, 0, bias=False),
            )
            self.m_body = nn.Sequential(
                *[ConvTransBlock(4 * dim, 4 * dim, head_dim, ws, "W" if i % 2 == 0 else "SW", input_resolution // 8) for i in range(config[3])],
            )
            self.m_up3 = nn.Sequential(
                nn.ConvTranspose2d(8 * dim, 4 * dim, 2, 2, 0, bias=False),
                *[ConvTransBlock(2 * dim, 2 * dim, head_dim, ws, "W" if i % 2 == 0 else "SW", input_resolution // 4) for i in range(config[4])],
            )
            self.m_up2 = nn.Sequential(
                nn.ConvTranspose2d(4 * dim, 2 * dim, 2, 2, 0, bias=False),
                *[ConvTransBlock(dim, dim, head_dim, ws, "W" if i % 2 == 0 else "SW", input_resolution // 2) for i in range(config[5])],
            )
            self.m_up1 = nn.Sequential(
                nn.ConvTranspose2d(2 * dim, dim, 2, 2, 0, bias=False),
                *[ConvTransBlock(dim // 2, dim // 2, head_dim, ws, "W" if i % 2 == 0 else "SW", input_resolution) for i in range(config[6])],
            )
            self.m_tail = nn.Sequential(nn.Conv2d(dim, in_nc, 3, 1, 1, bias=False))

        def forward(self, x0: torch.Tensor) -> torch.Tensor:
            x1 = self.m_head(x0)
            x2 = self.m_down1(x1)
            x3 = self.m_down2(x2)
            x4 = self.m_down3(x3)
            x = self.m_body(x4)
            x = self.m_up3(x + x4)
            x = self.m_up2(x + x3)
            x = self.m_up1(x + x2)
            return self.m_tail(x + x1)

    tile = 256
    sd = torch.load(str(input_path), map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "params" in sd and isinstance(sd["params"], dict):
        sd = sd["params"]

    model = StaticSCUNet(in_nc=3, config=(4, 4, 4, 4, 4, 4, 4), dim=64, input_resolution=tile).eval().float()
    model.load_state_dict(sd, strict=True)
    for mod in model.modules():
        if isinstance(mod, StaticWMSA):
            mod.bake_static_buffers()

    ex = torch.zeros(1, 3, tile, tile, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(model, ex)

    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="image", shape=(1, 3, tile, tile), dtype=np.float32)],
        outputs=[ct.TensorType(name="denoised", dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS14,
        skip_model_load=True,
    )
    _save_mlpackage_atomic(mlmodel, output_path)

    metrics: Dict[str, object] = {
        "model": "scunet_rgb_denoise",
        "params": sum(p.numel() for p in model.parameters()),
        "output": str(output_path),
    }

    if verify_parity:
        rng = np.random.default_rng(5678)
        sample = np.clip(0.45 + rng.normal(0.0, 0.08, (1, 3, tile, tile)), 0.0, 1.0).astype(np.float32)
        with torch.no_grad():
            ref = model(torch.from_numpy(sample)).numpy()
        loaded = ct.models.MLModel(str(output_path), compute_units=ct.ComputeUnit.CPU_AND_GPU)
        pred = loaded.predict({"image": sample})["denoised"]
        nan_count = int(np.isnan(pred).sum() + np.isinf(pred).sum())
        mae = float(np.abs(pred - ref).mean())
        if nan_count != 0:
            raise RuntimeError(f"scunet_rgb_denoise parity check failed: nan_count={nan_count}")
        if mae >= 1e-3:
            raise RuntimeError(f"scunet_rgb_denoise FP16 MAE too high: {mae:.6e}")
        metrics["mae"] = mae
        metrics["nan_count"] = nan_count

    return metrics


def _maybe_reexec_python(requested_python: Optional[str]) -> None:
    if not requested_python:
        return
    req = str(Path(requested_python).resolve())
    cur = str(Path(sys.executable).resolve())
    if req != cur:
        os.execv(req, [req] + [a for a in sys.argv])


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert Blazingtable v0.9.0 PyTorch weights into CoreML FP16 .mlpackage bundles."
    )
    parser.add_argument(
        "--model",
        choices=sorted(CANONICAL_SPECS.keys()),
        help="Model ID to convert.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Convert all supported models from --input directory into --output directory.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input weight file path (for --model) or directory containing weights (for --all).",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output .mlpackage path (for --model) or directory (for --all).",
    )
    parser.add_argument(
        "--verify-sha256",
        action="store_true",
        help="Verify input file SHA256 against the canonical v0.9.0 checksum before conversion.",
    )
    parser.add_argument(
        "--python",
        default=None,
        help="Optional Python interpreter path containing torch and coremltools.",
    )
    parser.add_argument(
        "--skip-parity-check",
        action="store_true",
        help="Skip CoreML FP16 vs PyTorch FP32 parity check after conversion.",
    )
    args = parser.parse_args()

    _maybe_reexec_python(args.python)

    if not args.all and not args.model:
        parser.error("Must specify either --model <id> or --all")

    _require_deps()

    in_path = Path(args.input)
    out_path = Path(args.output)
    results = []

    models_to_run = sorted(CANONICAL_SPECS.keys()) if args.all else [args.model]
    for mid in models_to_run:
        spec = CANONICAL_SPECS[mid]
        src = (in_path / spec["input_filename"]) if (args.all or in_path.is_dir()) else in_path
        dst = (out_path / spec["output_filename"]) if (args.all or out_path.suffix != ".mlpackage") else out_path
        expected_sha = spec["sha256"] if args.verify_sha256 else None
        if mid == "ansel_raw_denoise":
            res = convert_ansel_raw_denoise(src, dst, expected_sha, verify_parity=not args.skip_parity_check)
        elif mid == "scunet_rgb_denoise":
            res = convert_scunet_rgb_denoise(src, dst, expected_sha, verify_parity=not args.skip_parity_check)
        else:
            raise RuntimeError(f"Unsupported model: {mid}")
        results.append(res)

    print(json.dumps({"ok": True, "converted": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
