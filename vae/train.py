"""Fine-tune and export a scalar-field variational autoencoder."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader

if __package__:
    from .codec import export_directory
    from .data import FieldStore, FieldWindows, selected_samples
    from .model import ScalarAutoencoder
else:
    from codec import export_directory
    from data import FieldStore, FieldWindows, selected_samples
    from model import ScalarAutoencoder


BASE_VAE = "stabilityai/sd-vae-ft-ema"


def load_pretrained(args):
    if args.init_vae_dir is not None:
        return AutoencoderKL.from_pretrained(str(export_directory(args.init_vae_dir)), local_files_only=True)
    if args.pretrained_source is not None:
        source = args.pretrained_source
        if Path(source).is_dir():
            return AutoencoderKL.from_pretrained(str(export_directory(source)), local_files_only=True)
        return AutoencoderKL.from_pretrained(source)
    # Reuse the cached base model when available.
    try:
        return AutoencoderKL.from_pretrained(BASE_VAE, local_files_only=True)
    except OSError:
        return AutoencoderKL.from_pretrained(BASE_VAE)


def scan_range(stores):
    # Determine common normalization bounds across the supplied fields.
    minimum, maximum = math.inf, -math.inf
    for store in stores:
        for sample in range(store.shape[0]):
            values = store.read(sample, 0, store.shape[1]).numpy()
            low, high = float(np.min(values)), float(np.max(values))
            if not math.isfinite(low) or not math.isfinite(high):
                raise ValueError(f"Nonfinite field values in sample {sample} of {store.path}.")
            minimum, maximum = min(minimum, low), max(maximum, high)
        store.close()
    return minimum, maximum


def training_loss(prediction, target, posterior, args):
    prediction = prediction.float()
    loss = F.mse_loss(prediction, target) + args.l1_weight * F.l1_loss(prediction, target)
    if args.gradient_weight:
        # Match spatial finite differences in both directions.
        axes = (-2, -1)
        gradient = sum(F.l1_loss(prediction.diff(dim=axis), target.diff(dim=axis)) for axis in axes)
        loss = loss + args.gradient_weight * gradient
    if args.kl_weight:
        loss = loss + args.kl_weight * posterior.kl().float().mean()
    return loss


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=("solid", "fluid", "acoustics"))
    parser.add_argument("--data-path", required=True, type=Path, nargs="+",
                        help="One or more scalar-field arrays or HDF5 files or directories.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dataset-key", default="t0_fields/pressure")
    parser.add_argument("--discard-tail-frames", type=int, default=0)
    parser.add_argument("--training-range", nargs="+", type=int)
    parser.add_argument("--holdout-last-samples", nargs=2, type=int, metavar=("BLOCK", "COUNT"))
    base = parser.add_mutually_exclusive_group()
    base.add_argument("--pretrained-source", help="Local AutoencoderKL export or explicit Hugging Face model ID.")
    base.add_argument("--init-vae-dir", type=Path, help="Explicit single-channel VAE export for further fine-tuning.")
    base.add_argument("--resume", type=Path, help="A checkpoint written by this entrypoint.")
    parser.add_argument("--data-min", type=float)
    parser.add_argument("--data-max", type=float)
    parser.add_argument("--latent-scale", type=float, default=0.18215)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--adapter-only-steps", type=int, default=0)
    parser.add_argument("--l1-weight", type=float, default=0.05)
    parser.add_argument("--gradient-weight", type=float, default=0.01)
    parser.add_argument("--kl-weight", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mixed-precision", action="store_true", help="Use bfloat16 autocasting on CUDA.")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if (args.data_min is None) != (args.data_max is None):
        parser.error("--data-min and --data-max must be supplied together.")
    if min(args.epochs, args.batch_size) < 1 or min(args.num_workers, args.adapter_only_steps) < 0:
        parser.error("Epochs and batch size must be positive, and worker and adapter step counts must be nonnegative.")
    if any(not math.isfinite(value) or value < 0 for value in (
        args.lr, args.weight_decay, args.l1_weight, args.gradient_weight, args.kl_weight, args.latent_scale
    )) or not args.lr or not args.latent_scale:
        parser.error("Training weights must be finite and nonnegative, and the learning rate and latent scale must be positive.")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    stores = [FieldStore(path, dataset_key=args.dataset_key, discard_tail=args.discard_tail_frames)
              for path in args.data_path]
    if len({store.shape[2:] for store in stores}) != 1:
        raise ValueError("All input data must have matching spatial dimensions.")
    if args.training_range is not None and len(stores) != 1:
        raise ValueError("Explicit training ranges require exactly one data path.")
    # Resume with the original normalization bounds and VAE configuration.
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume is not None else None
    if checkpoint is not None:
        if checkpoint["case"] != args.case:
            raise ValueError("Checkpoint and requested cases differ.")
        if args.data_min is not None and (args.data_min, args.data_max) != (checkpoint["minimum"], checkpoint["maximum"]):
            raise ValueError("The supplied data bounds differ from the checkpoint bounds.")
        minimum, maximum = checkpoint["minimum"], checkpoint["maximum"]
        args.latent_scale = checkpoint["vae_config"]["scaling_factor"]
        args.adapter_only_steps = checkpoint["adapter_only_steps"]
        backbone = AutoencoderKL.from_config(checkpoint["vae_config"])
    else:
        minimum, maximum = scan_range(stores) if args.data_min is None else (args.data_min, args.data_max)
        backbone = load_pretrained(args)
    if not math.isfinite(minimum) or not math.isfinite(maximum) or maximum <= minimum:
        raise ValueError("The VAE requires finite data bounds with data_max greater than data_min.")

    # Fit the scalar-field autoencoder on individual physical frames.
    datasets = [FieldWindows(store, selected_samples(store.shape[0], args.training_range,
                                                     args.holdout_last_samples), 1, 1) for store in stores]
    loader = DataLoader(ConcatDataset(datasets), batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda")
    model = ScalarAutoencoder(backbone, args.latent_scale).to(device)
    if args.adapter_only_steps and not model.rgb:
        raise ValueError("Adapter-only training requires a three-channel base autoencoder.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    start_epoch, step = 0, 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch, step = checkpoint["epoch"] + 1, checkpoint["step"]
        del checkpoint
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training on {len(loader.dataset)} frames with bounds [{minimum:.9g}, {maximum:.9g}].", flush=True)
    for epoch in range(start_epoch, args.epochs):
        loss_sum = torch.zeros((), device=device)
        for batch in loader:
            # Keep the backbone frozen during an adapter-only warm-up when requested.
            model.backbone.requires_grad_(step >= args.adapter_only_steps)
            field = batch["target"].to(device, non_blocking=True)
            field = 2 * (field - minimum) / (maximum - minimum) - 1
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16,
                                enabled=args.mixed_precision and device.type == "cuda"):
                prediction, posterior = model(field)
            loss = training_loss(prediction, field, posterior, args)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite VAE loss at step {step}.")
            loss.backward()
            optimizer.step()
            step += 1
            loss_sum += loss.detach()
        print(f"Epoch {epoch + 1}: mean loss = {loss_sum.item() / len(loader):.6g}", flush=True)
        temporary = args.output_dir / f"last.{os.getpid()}.tmp"
        try:
            torch.save({"case": args.case, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "vae_config": dict(model.backbone.config), "epoch": epoch, "step": step,
                        "minimum": minimum, "maximum": maximum,
                        "adapter_only_steps": args.adapter_only_steps}, temporary)
            temporary.replace(args.output_dir / "last.pt")
        finally:
            temporary.unlink(missing_ok=True)

    # Export inference weights alongside the normalization and latent scaling parameters.
    export = args.output_dir / "diffusers_model"
    model.export(export)
    stats = {"data_min": minimum, "data_max": maximum, "normalized_range": [-1, 1],
             "latent_scale": args.latent_scale, "case": args.case}
    stats_name = "pressure_stats.json" if args.case == "acoustics" else "stress_stats.json"
    (export / stats_name).write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"Exported the single-channel VAE to {export}.", flush=True)


if __name__ == "__main__":
    main()
