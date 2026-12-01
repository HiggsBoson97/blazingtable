#!/usr/bin/env python3
"""Export open-license PyTorch semantic parsing models (19-class CelebAMask-HQ BiSeNet / SegFormer
for person/face/hair/skin/clothes, or sky segmentation) into Apple Neural Engine FP16 CoreML `.mlpackage`.

Install target:
  ~/.local/share/blazingtable/models/semantic_person.mlpackage
  ~/.local/share/blazingtable/models/semantic_sky.mlpackage

Blazingtable automatically discovers and dispatches these models on Apple Neural Engine (`coreml_semantic_ane`)
with zero ONNX Runtime dependency!
"""
import argparse
from pathlib import Path
import sys


def main():
    ap = argparse.ArgumentParser(description="Convert semantic parsing model to CoreML ANE .mlpackage")
    ap.add_argument("--task", choices=["person", "sky"], default="person",
                    help="Target semantic model stem (semantic_person or semantic_sky)")
    ap.add_argument("--hf-model", default=None,
                    help="HuggingFace SegFormer model id (default: jonathandinu/face-parsing for person, "
                         "nvidia/segformer-b0-finetuned-ade-512-512 for sky)")
    ap.add_argument("--size", type=int, default=512, help="Square input resolution (default: 512)")
    ap.add_argument("--out-dir", default=str(Path.home() / ".local/share/blazingtable/models"),
                    help="Destination directory for .mlpackage")
    args = ap.parse_args()

    try:
        import torch
        import torch.nn as nn
        import coremltools as ct
        from transformers import AutoModelForSemanticSegmentation
    except ImportError as e:
        print(f"Missing dependency ({e}). Install with: pip install torch coremltools transformers", file=sys.stderr)
        sys.exit(1)

    model_id = args.hf_model or (
        "jonathandinu/face-parsing" if args.task == "person"
        else "nvidia/segformer-b0-finetuned-ade-512-512"
    )
    out_name = f"semantic_{args.task}.mlpackage"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_name

    print(f"[export_semantic_coreml] Loading {model_id} ...")
    base = AutoModelForSemanticSegmentation.from_pretrained(model_id).eval()

    class Wrapper(nn.Module):
        def __init__(self, m, task, sz):
            super().__init__()
            self.m = m
            self.task = task
            self.sz = sz

        def forward(self, x):
            # CoreML ImageType feeds [1, 3, H, W] in [0..1] after scale=1/255; apply ImageNet norm
            mean = torch.tensor([0.485, 0.456, 0.406], dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
            logits = self.m(pixel_values=(x - mean) / std).logits
            logits = nn.functional.interpolate(logits, size=(self.sz, self.sz), mode="bilinear", align_corners=False)
            if self.task == "sky":
                # ADE20K class 2 = sky -> return [1, 1, H, W] sky probability
                probs = torch.softmax(logits, dim=1)
                return probs[:, 2:3, :, :]
            return logits  # [1, 19, H, W] CelebAMask-HQ class logits

    wrap = Wrapper(base, args.task, args.size).eval()
    example = torch.zeros(1, 3, args.size, args.size)
    with torch.no_grad():
        traced = torch.jit.trace(wrap, example)

    mlmodel = ct.convert(
        traced,
        inputs=[ct.ImageType(name="image", shape=example.shape, scale=1.0 / 255.0, color_layout=ct.colorlayout.RGB)],
        outputs=[ct.TensorType(name="logits")],
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.macOS14,
    )
    mlmodel.save(str(out_path))
    print(f"[export_semantic_coreml] Saved ANE FP16 CoreML model -> {out_path}")


if __name__ == "__main__":
    main()
