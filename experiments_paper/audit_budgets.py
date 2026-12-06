from __future__ import annotations

import argparse
import json
from pathlib import Path

from .budget import budgeted_model_2d, budgeted_vision_model, closest_model
from .clean_benchmark import PRIMARY_CLEAN_MODELS
from .core import parameter_count
from .exp03_ds_ablation import VARIANTS
from .exp07_architecture_loss_factorial import ControlledBackbone
from .exp09_clean_ds_causal import ControlledVisionClassifier
from .models_2d import MODEL_NAMES_2D, SpatialDSNet


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit every paper-suite parameter budget.")
    parser.add_argument("--target", type=int, default=50_000)
    parser.add_argument("--tolerance", type=float, default=0.08)
    parser.add_argument("--output", type=Path, default=Path("results_paper/parameter_audit.json"))
    args = parser.parse_args()
    records = []

    def add(modality: str, context: str, name: str, model, target: int) -> None:
        count = parameter_count(model)
        deviation = abs(count - target) / target
        if deviation > args.tolerance:
            raise RuntimeError(
                f"{context}/{name}: {count:,} parameters is outside "
                f"{100 * args.tolerance:.1f}% of {target:,}."
            )
        records.append({
            "modality": modality,
            "context": context,
            "model": name,
            "parameters": count,
            "target": target,
            "deviation_percent": 100 * deviation,
        })

    for in_ch, context in ((4, "burgers"), (12, "static_shocks")):
        for name in MODEL_NAMES_2D:
            add(
                "2d",
                context,
                name,
                budgeted_model_2d(name, in_ch, 1, args.target, args.tolerance),
                args.target,
            )
    add(
        "2d",
        "burgers",
        "ConvGRU (Recurrent)",
        budgeted_model_2d("ConvGRU (Recurrent)", 4, 1, args.target, args.tolerance),
        args.target,
    )
    for name, kwargs in VARIANTS.items():
        add("ablation", "burgers", name, SpatialDSNet(in_ch=4, **kwargs), args.target)
    for use_ds in (False, True):
        add(
            "factorial",
            "burgers",
            f"{'DS' if use_ds else 'Plain'} backbone",
            ControlledBackbone(use_ds),
            args.target,
        )
    for context, in_ch, image_size in (
        ("grayscale_28", 1, 28),
        ("rgb_32", 3, 32),
    ):
        for name in PRIMARY_CLEAN_MODELS:
            add(
                "clean_vision",
                context,
                name,
                budgeted_vision_model(
                    name,
                    args.target,
                    args.tolerance,
                    in_ch=in_ch,
                    image_size=image_size,
                ),
                args.target,
            )
    for target in (25_000, 50_000, 100_000):
        for name in ("ConvNeXt Lite", "Spatial DS-Net (Ours)"):
            add(
                "clean_scaling",
                "rgb_32",
                name,
                budgeted_vision_model(
                    name,
                    target,
                    args.tolerance,
                    in_ch=3,
                    image_size=32,
                ),
                target,
            )
    for context, in_ch in (("grayscale_28", 1), ("rgb_32", 3)):
        template = closest_model(
            "DS backbone width selector",
            lambda width: ControlledVisionClassifier(in_ch, 10, width, True),
            range(4, 193),
            args.target,
            args.tolerance,
        )
        width = template.input.out_channels
        for use_ds in (False, True):
            add(
                "clean_causal",
                context,
                "DS backbone" if use_ds else "Plain backbone",
                ControlledVisionClassifier(in_ch, 10, width, use_ds),
                args.target,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(
        f"PASS: {len(records)} configurations; maximum deviation "
        f"{max(record['deviation_percent'] for record in records):.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
