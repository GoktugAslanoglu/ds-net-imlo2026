from __future__ import annotations

from collections.abc import Sequence

from torch.utils.data import DataLoader

from .budget import budgeted_vision_model
from .checkpoints import classifier_checkpoint_path, save_classifier_checkpoint
from .clean_vision import load_clean_dataset
from .core import (
    ResultWriter,
    RunRecord,
    Timer,
    default_device,
    log,
    make_generator,
    parameter_count,
    seed_everything,
)
from .data import deterministic_subset
from .models_vision import VISION_MODELS
from .train_eval import evaluate_classifier, train_classifier


PRIMARY_CLEAN_MODELS = VISION_MODELS


def run_clean_benchmark(
    *,
    args,
    experiment: str,
    dataset_names: Sequence[str],
    default_epochs: int,
) -> None:
    epochs = args.epochs or (2 if args.quick else default_epochs)
    batch_size = args.batch_size or 128
    device = default_device(args.device)
    writer_config = {
        **vars(args),
        "effective_epochs": epochs,
        "effective_batch_size": batch_size,
    }
    writer = ResultWriter(
        args.output_dir,
        experiment,
        writer_config,
        resume_keys=(
            "datasets",
            "train_samples",
            "test_samples",
            "learning_rate",
            "label_smoothing",
            "data_seed",
            "target_params",
            "param_tolerance",
            "save_checkpoints",
            "effective_epochs",
            "effective_batch_size",
        ),
    )
    for dataset_name in dataset_names:
        data = load_clean_dataset(dataset_name, args.data_dir)
        for model_name in args.models:
            audited = budgeted_vision_model(
                model_name,
                args.target_params,
                args.param_tolerance,
                in_ch=data.in_channels,
                classes=data.classes,
                image_size=data.image_size,
            )
            log(
                f"[audit] dataset={dataset_name} model={model_name} "
                f"parameters={parameter_count(audited):,}"
            )
            del audited

        train = deterministic_subset(data.train, args.train_samples, args.data_seed)
        test = deterministic_subset(data.test, args.test_samples, args.data_seed + 1)
        for seed in args.seeds:
            for model_name in args.models:
                record_name = f"{dataset_name}/{model_name}"
                checkpoint = classifier_checkpoint_path(
                    args.output_dir, experiment, dataset_name, model_name, seed
                )
                if writer.has(record_name, seed):
                    if getattr(args, "save_checkpoints", False) and not checkpoint.exists():
                        raise RuntimeError(
                            f"Completed result has no checkpoint: {checkpoint}. "
                            "Use a fresh output directory or rerun without --resume."
                        )
                    continue
                seed_everything(seed)
                train_loader = DataLoader(
                    train,
                    batch_size=batch_size,
                    shuffle=True,
                    generator=make_generator(seed),
                    num_workers=args.num_workers,
                    pin_memory=device.type == "cuda",
                    persistent_workers=args.num_workers > 0,
                )
                test_loader = DataLoader(
                    test,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=args.num_workers,
                    pin_memory=device.type == "cuda",
                    persistent_workers=args.num_workers > 0,
                )
                model = budgeted_vision_model(
                    model_name,
                    args.target_params,
                    args.param_tolerance,
                    in_ch=data.in_channels,
                    classes=data.classes,
                    image_size=data.image_size,
                ).to(device)
                with Timer() as timer:
                    train_classifier(
                        model,
                        train_loader,
                        device,
                        epochs,
                        learning_rate=args.learning_rate,
                        label_smoothing=args.label_smoothing,
                        cosine_decay=True,
                    )
                metrics = evaluate_classifier(model, test_loader, device)
                if getattr(args, "save_checkpoints", False):
                    save_classifier_checkpoint(
                        checkpoint,
                        model,
                        {
                            "dataset": dataset_name,
                            "model": model_name,
                            "seed": seed,
                            "in_channels": data.in_channels,
                            "classes": data.classes,
                            "image_size": data.image_size,
                            "parameters": parameter_count(model),
                            "epochs": epochs,
                            "batch_size": batch_size,
                            "learning_rate": args.learning_rate,
                            "label_smoothing": args.label_smoothing,
                            "metrics": metrics,
                        },
                    )
                writer.add(RunRecord(
                    experiment,
                    record_name,
                    seed,
                    parameter_count(model),
                    timer.seconds,
                    metrics,
                ))
    writer.summarize()
