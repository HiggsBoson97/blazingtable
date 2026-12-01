#!/usr/bin/env python3
"""Export any 4-channel Bayer RGGB PyTorch denoiser (e.g. RawNIND / U-Net) to
Apple Silicon CoreML MLProgram (.mlpackage) for Blazingtable's native ANE runtime.

Usage:
  python3 tools/export_bayer_coreml.py --out ~/.local/share/blazingtable/models/rawnind_bayer.mlpackage

Input contract expected by Blazingtable's AneEngine::run_coreml_raw_denoise_u16:
  - Input name:  "bayer_in"  shape (1, 4, 256, 256) float32 in [0..1] (RGGB 4-plane macro-pixels)
  - Output name: "bayer_out" shape (1, 4, 256, 256) float32 in [0..1]
"""
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="", help="Optional PyTorch state_dict for a 4->4 Bayer U-Net")
    ap.add_argument("--out", default=str(Path.home() / ".local/share/blazingtable/models/rawnind_bayer.mlpackage"))
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import coremltools as ct

    class CompactBayerDenoiseNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(4, 32, 3, padding=1), nn.GELU(),
                nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                nn.Conv2d(32, 4, 3, padding=1),
            )

        def forward(self, x):
            return torch.clamp(x + self.net(x), 0.0, 1.0)

    model = CompactBayerDenoiseNet().eval()
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))

    example = torch.zeros(1, 4, 256, 256, dtype=torch.float32)
    traced = torch.jit.trace(model, example)
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        compute_units=ct.ComputeUnit.ALL,
        inputs=[ct.TensorType(name="bayer_in", shape=example.shape)],
        outputs=[ct.TensorType(name="bayer_out")],
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(out_path))
    print(f"Saved Apple Neural Engine CoreML Bayer model to {out_path}")


if __name__ == "__main__":
    main()
