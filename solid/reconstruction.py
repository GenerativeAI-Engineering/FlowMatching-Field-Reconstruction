"""Training and inference for latent scalar-field reconstruction."""

import argparse
import copy
import math
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler

if __package__:
    from .codec import FieldCodec
    from .data import FieldStore, FieldWindows, read_geometry, selected_samples
    from .model import MODEL_NAMES, ReconstructionDiT
    from .transport import compute_loss, sample_latents
else:
    from codec import FieldCodec
    from data import FieldStore, FieldWindows, read_geometry, selected_samples
    from model import MODEL_NAMES, ReconstructionDiT
    from transport import compute_loss, sample_latents

# ==================== Shared configuration and utilities =====================
CASE = "solid"

CHECKPOINT_VERSION = 3
CONFIG_OPTIONS = (
    "model", "num_frames", "upsampling", "noise", "recon_geo_mask", "vae_latent_mode",
    "dataset_key", "discard_tail_frames",
)
CHECKPOINT_CONFIG_KEYS = {*CONFIG_OPTIONS, "latent_size", "latent_channels"}


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return result


def parse_grid(values):
    if values is None:
        return None
    if not values:
        return (64, 64)
    if len(values) == 1:
        return (values[0], values[0])
    if len(values) == 2:
        return tuple(values)
    raise ValueError("Provide at most two grid dimensions.")


def validate_grid(grid, spatial_shape):
    if grid is not None and any(size % cells for size, cells in zip(spatial_shape, grid)):
        raise ValueError(f"The averaging grid {grid} must evenly divide the spatial shape {spatial_shape}.")


def degrade(field, config, codec, geometry=None):
    # Downsample spatial blocks and expand them back to the original grid.
    grid = config["upsampling"]
    if grid is not None:
        height, width = field.shape[-2:]
        kernel = (height // grid[0], width // grid[1])
        coarse = F.avg_pool2d(field.reshape(-1, 1, height, width), kernel)
        field = F.interpolate(coarse, size=(height, width), mode="nearest").reshape_as(field)
    # Apply Gaussian noise in physical units after any spatial downsampling.
    if config["noise"]:
        field = field + torch.randn_like(field) * (config["noise"] * codec.value_range)
    if config["recon_geo_mask"]:
        if geometry is None:
            raise ValueError("A geometry mask is required for the selected source preprocessing.")
        field = field.masked_fill(geometry[:, None] <= -0.5, 0)
    return field


@torch.no_grad()
def encode_batch(batch, config, codec, device):
    batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    target = batch["target"]
    source = degrade(target, config, codec, batch.get("geometry"))
    target_latent = codec.encode(target, config["vae_latent_mode"])
    source_latent = target_latent if source is target and config["vae_latent_mode"] == "mode" else codec.encode(
        source, config["vae_latent_mode"]
    )
    return source_latent, target_latent


class LatentWindows(Dataset):
    def __init__(self, path, count):
        self.path = path
        self.count = count
        self.data = None

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if self.data is None:
            self.data = np.load(self.path, mmap_mode="r", allow_pickle=False)
        source, target = torch.from_numpy(np.array(self.data[index], dtype=np.float32, copy=True))
        return {"source": source, "target": target}


@contextmanager
def cache_latents(args, dataset, codec, config, device, rank):
    if not args.cache_recon_latents:
        yield dataset
        return
    temporary = None
    payload = [None, None]
    try:
        # Rank zero stores one source and target latent pair per training window.
        if rank == 0:
            try:
                directory = args.latent_cache_dir or args.output_dir
                directory.mkdir(parents=True, exist_ok=True)
                temporary = tempfile.TemporaryDirectory(prefix="latents-", dir=directory.resolve())
                path = Path(temporary.name) / "windows.npy"
                payload[0] = str(path)
                shape = (len(dataset), 2, dataset.frames, config["latent_channels"],
                         config["latent_size"], config["latent_size"])
                cache = np.lib.format.open_memmap(path, "w+", dtype=args.latent_cache_dtype, shape=shape)
                try:
                    loader = DataLoader(dataset, batch_size=args.latent_cache_batch_size)
                    print(f"Caching {len(dataset)} training windows.", flush=True)
                    offset = 0
                    for batch in loader:
                        size = len(batch["target"])
                        source, target = encode_batch(batch, config, codec, device)
                        cache[offset:offset + size, 0] = source.cpu().numpy()
                        cache[offset:offset + size, 1] = target.cpu().numpy()
                        offset += size
                    cache.flush()
                finally:
                    del cache
                    dataset.store.close()
            except Exception as error:
                if not dist.is_initialized():
                    raise
                payload[1] = f"{type(error).__name__}: {error}"
        if dist.is_initialized():
            dist.broadcast_object_list(payload, src=0)
        if payload[1]:
            raise RuntimeError(f"Latent cache initialization failed: {payload[1]}")
        cached = LatentWindows(payload[0], len(dataset))
        try:
            yield cached
        finally:
            cached.data = None
        if dist.is_initialized():
            dist.barrier()
    finally:
        if temporary is not None:
            temporary.cleanup()


def make_model(config):
    return ReconstructionDiT(config["model"], config["latent_size"], config["latent_channels"], config["num_frames"])


def save_checkpoint(path, payload):
    # Replace the previous checkpoint only after serialization completes.
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def codec_settings(codec):
    return [codec.minimum, codec.maximum, codec.scale]


@contextmanager
def distributed_device(cpu):
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    cuda = torch.cuda.is_available() and not cpu
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    if world_size > 1:
        backend = "nccl" if cuda and dist.is_nccl_available() else "gloo"
        dist.init_process_group(backend=backend)
    try:
        yield device, rank, world_size
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


# ============================= Training workflow =============================
def training_arguments():
    parser = argparse.ArgumentParser(description=f"Train the {CASE} field reconstruction model.")
    parser.add_argument("--data-path", required=True, type=Path, help="Original, uncorrupted field data.")
    parser.add_argument("--vae-dir", required=True, type=Path, help="Exported single-channel VAE directory.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--resume", type=Path, help="Resume a training checkpoint written by this release.")
    parser.add_argument("--training-range", nargs="+", type=int, help="Inclusive sample or seed ranges.")
    parser.add_argument("--holdout-last-samples", nargs=2, type=int, metavar=("BLOCK", "COUNT"))
    parser.add_argument("--dataset-key", default="t0_fields/pressure", help="Dataset key for HDF5 input.")
    parser.add_argument("--discard-tail-frames", type=int, default=0)
    parser.add_argument("--model", choices=MODEL_NAMES)
    parser.add_argument("--framewise-dit", action="store_true", help="Train one frame at a time.")
    parser.add_argument("--num-frames", type=positive_int, default=20)
    parser.add_argument("--vae-latent-mode", choices=("mode", "sample"), default="mode")
    parser.add_argument("--upsampling", nargs="*", type=positive_int,
                        help="Number of spatial averaging blocks along each axis. Omit values for 64 by 64.")
    parser.add_argument("--noise", nargs="?", type=float, const=0.01,
                        help="Gaussian noise standard deviation as a fraction of the VAE data range.")
    parser.add_argument("--geometry-path", type=Path, help="Aligned [sample,height,width] geometry masks.")
    parser.add_argument("--recon-geo-mask", action="store_true", help="Zero source pixels in void regions.")
    parser.add_argument("--cache-recon-latents", action="store_true", help="Precompute latents in a temporary cache.")
    parser.add_argument("--latent-cache-dir", type=Path, help="Parent directory visible to every training rank.")
    parser.add_argument("--latent-cache-dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--latent-cache-batch-size", type=positive_int, default=8)
    parser.add_argument("--batch-size", type=positive_int, default=2, help="Global batch size across training ranks.")
    parser.add_argument("--num-workers", type=int, default=0, help="Number of data loader workers per training rank.")
    parser.add_argument("--epochs", type=positive_int, default=100)
    parser.add_argument("--max-steps", type=positive_int)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-scheduler", action="store_true", help="Enable linear warmup and cosine learning-rate decay.")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.99, help="Set to zero to disable EMA.")
    parser.add_argument("--ckpt-every", type=int, default=0)
    parser.add_argument("--log-every", type=positive_int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mixed-precision", action="store_true", help="Use bfloat16 autocasting on CUDA.")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.framewise_dit and args.model is not None and not args.model.startswith("DiT-"):
        parser.error("--framewise-dit requires a DiT model. Select an ST-DiT model for sequence reconstruction.")
    args.model = args.model or ("DiT-B/2" if args.framewise_dit else "ST-DiT-B/2")
    args.framewise_dit = args.model.startswith("DiT-")
    args.geometry_path = getattr(args, "geometry_path", None)
    args.recon_geo_mask = getattr(args, "recon_geo_mask", False)
    try:
        args.upsampling = parse_grid(args.upsampling)
    except ValueError as error:
        parser.error(str(error))
    if args.recon_geo_mask and (args.geometry_path is None or args.upsampling is None):
        parser.error("--recon-geo-mask requires --geometry-path and --upsampling.")
    if args.cache_recon_latents and args.vae_latent_mode != "mode":
        parser.error("Latent caching requires --vae-latent-mode mode.")
    if args.noise is not None and (not math.isfinite(args.noise) or args.noise < 0):
        parser.error("--noise must be finite and nonnegative.")
    if min(args.warmup_steps, args.num_workers, args.ckpt_every, args.discard_tail_frames) < 0:
        parser.error("Step, worker, and tail counts must be nonnegative.")
    if any(not math.isfinite(value) or value < 0 for value in (args.lr, args.weight_decay, args.grad_clip)) or not args.lr:
        parser.error("Use a finite positive learning rate and finite nonnegative weight decay and gradient clipping.")
    if not 0 <= args.ema_decay < 1:
        parser.error("EMA decay must be in the interval [0, 1).")
    return args


def training_dataset(args):
    store = FieldStore(args.data_path, dataset_key=args.dataset_key, discard_tail=args.discard_tail_frames)
    samples = selected_samples(store.shape[0], args.training_range, args.holdout_last_samples)
    # Preserve complete stress histories for spatiotemporal training.
    frames = 1 if args.framewise_dit else args.num_frames
    stride = frames
    if not args.framewise_dit and store.shape[1] != frames:
        raise ValueError("Solid spatiotemporal training uses complete sequences. Set --num-frames to the data length.")
    geometry = args.geometry_path if args.recon_geo_mask else None
    return FieldWindows(store, samples, frames, stride, geometry_path=geometry)


def train_cli():
    args = training_arguments()
    with distributed_device(args.cpu) as (device, rank, world_size):
        train(args, device, rank, world_size)


def train(args, device, rank, world_size):
    if args.batch_size % world_size:
        raise ValueError("The global batch size must be divisible by the number of ranks.")
    torch.manual_seed(args.seed + rank)
    dataset = training_dataset(args)
    # The frozen VAE determines the spatial size and channel count of the latent model.
    codec = FieldCodec(args.vae_dir, CASE, device)
    height, width = dataset.store.shape[-2:]
    if height != width or height % codec.downsampling_factor:
        raise ValueError("The field must be square and its size must be divisible by the VAE downsampling factor.")
    validate_grid(args.upsampling, (height, width))
    config = {name: getattr(args, name) for name in CONFIG_OPTIONS}
    config.update(latent_size=height // codec.downsampling_factor, latent_channels=codec.channels)
    base = make_model(config).to(device)
    state = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume is not None else None
    if state is not None:
        if checkpoint_config(state) != config or state.get("vae_stats") != codec_settings(codec):
            raise ValueError("Resume requires matching model, preprocessing, and VAE statistics.")
        base.load_state_dict(state["model"])
    model = base
    if world_size > 1:
        model = DistributedDataParallel(base, device_ids=[device.index] if device.type == "cuda" else None)
    ema = copy.deepcopy(base).eval().requires_grad_(False) if rank == 0 and args.ema_decay else None
    optimizer = torch.optim.AdamW(base.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    start_epoch, start_batch, step = 0, 0, 0
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, start_batch, step = state["epoch"], state["batch"], state["step"]
        if ema is not None and "ema" in state:
            ema.load_state_dict(state["ema"])
        del state
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with cache_latents(args, dataset, codec, config, device, rank) as training_data:
        if args.cache_recon_latents:
            codec.model.to("cpu")
        sampler = DistributedSampler(training_data, world_size, rank, seed=args.seed)
        loader = DataLoader(training_data, batch_size=args.batch_size // world_size, sampler=sampler,
                            num_workers=args.num_workers, pin_memory=device.type == "cuda")
        steps_limit = min(args.epochs * len(loader), args.max_steps or math.inf)
        if rank == 0:
            print(f"Training {config['model']} on {len(dataset)} windows using {world_size} rank(s).", flush=True)
        for epoch in range(start_epoch, args.epochs):
            if step >= steps_limit:
                break
            sampler.set_epoch(epoch)
            totals = torch.zeros(2, device=device)
            for batch_number, batch in enumerate(loader, start=1):
                if epoch == start_epoch and batch_number <= start_batch:
                    continue
                if args.cache_recon_latents:
                    source = batch["source"].to(device, non_blocking=True)
                    target = batch["target"].to(device, non_blocking=True)
                else:
                    source, target = encode_batch(batch, config, codec, device)
                if args.lr_scheduler:
                    if step < args.warmup_steps:
                        multiplier = (step + 1) / args.warmup_steps
                    else:
                        progress = (step - args.warmup_steps) / max(1, steps_limit - args.warmup_steps - 1)
                        multiplier = 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2
                    optimizer.param_groups[0]["lr"] = args.lr * multiplier
                optimizer.zero_grad(set_to_none=True)
                loss = compute_loss(model, source, target, args)
                # Check for nonfinite loss across ranks before backpropagation.
                finite = torch.isfinite(loss.detach()).int()
                if world_size > 1:
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not finite.item():
                    raise FloatingPointError(f"Nonfinite reconstruction loss at step {step}.")
                loss.backward()
                if args.grad_clip:
                    torch.nn.utils.clip_grad_norm_(base.parameters(), args.grad_clip)
                optimizer.step()
                if ema is not None:
                    with torch.no_grad():
                        for average, current in zip(ema.parameters(), base.parameters()):
                            average.lerp_(current, 1 - args.ema_decay)
                step += 1
                totals[0] += loss.detach() * source.shape[0]
                totals[1] += source.shape[0]
                if rank == 0 and step % args.log_every == 0:
                    print(f"Step {step}: loss = {loss.item():.6g}", flush=True)
                if rank == 0 and args.ckpt_every and step % args.ckpt_every == 0:
                    write_training_state(args.output_dir / f"step-{step}.pt", config, codec,
                                         base, ema, optimizer, epoch, batch_number, len(loader), step)
                if step >= steps_limit:
                    break
            if world_size > 1:
                dist.all_reduce(totals)
            if rank == 0 and totals[1].item():
                print(f"Epoch {epoch + 1}: mean loss = {(totals[0] / totals[1]).item():.6g}", flush=True)
                write_training_state(args.output_dir / "last.pt", config, codec, base, ema, optimizer,
                                     epoch, batch_number, len(loader), step)


def write_training_state(path, config, codec, model, ema, optimizer, epoch, batch, batches_per_epoch, step):
    next_epoch, completed_batches = (epoch + 1, 0) if batch == batches_per_epoch else (epoch, batch)
    payload = {"format_version": CHECKPOINT_VERSION, "case": CASE, "config": config, "vae_stats": codec_settings(codec),
               "model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "epoch": next_epoch, "batch": completed_batches, "step": step}
    if ema is not None:
        payload["ema"] = ema.state_dict()
    save_checkpoint(path, payload)


def checkpoint_config(checkpoint):
    version = checkpoint.get("format_version")
    if version not in (1, 2, CHECKPOINT_VERSION):
        raise ValueError("Expected a supported flow-matching reconstruction checkpoint.")
    if checkpoint.get("case") != CASE:
        raise ValueError("The checkpoint was trained for a different physical field.")
    config = checkpoint.get("config")
    if not isinstance(config, dict) or not CHECKPOINT_CONFIG_KEYS <= config.keys():
        raise ValueError("The checkpoint is missing required reconstruction settings.")
    # Older checkpoints may retain flags for disabled options.
    extra_keys = config.keys() - CHECKPOINT_CONFIG_KEYS
    if extra_keys and (version == CHECKPOINT_VERSION or any(config[key] is not False for key in extra_keys)):
        raise ValueError("The checkpoint contains unsupported reconstruction settings.")
    return {key: config[key] for key in CHECKPOINT_CONFIG_KEYS}


# ============================ Inference workflow =============================
@torch.no_grad()
def reconstruct(model, source, codec, config, args):
    # Batch independent frames for DiT and preserve the temporal axis for ST-DiT.
    if model.framewise:
        batches = source.flatten(0, 1).split(args.batch_size)
        batches = (batch[:, None] for batch in batches)
    else:
        batches = (source,)
    results = []
    for batch in batches:
        latent = codec.encode(batch, config["vae_latent_mode"])
        reconstructed = sample_latents(
            model, latent, steps=args.steps, mixed_precision=args.mixed_precision,
        )
        decoded = codec.decode(reconstructed)
        results.append(decoded.flatten(0, 1).cpu())
    return torch.cat(results, dim=0).numpy()


def infer_cli():
    parser = argparse.ArgumentParser(description=f"Reconstruct an observed {CASE} field and save a NumPy array.")
    parser.add_argument("--data-path", type=Path, required=True, help="Observed field data with shape [N,T,H,W].")
    parser.add_argument("--vae-dir", type=Path, required=True, help="Exported single-channel VAE directory.")
    parser.add_argument("--checkpoint", "--ckpt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Destination for a NumPy array with shape [T,H,W].")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--window-start", type=int, default=0, help="First frame to reconstruct.")
    parser.add_argument("--frames", type=positive_int, help="Requested frame count. Defaults to all remaining frames.")
    parser.add_argument("--window-size", type=positive_int,
                        help="Framewise processing window (default: 20). For ST-DiT, must match the training window.")
    parser.add_argument("--dataset-key")
    parser.add_argument("--discard-tail-frames", type=int)
    parser.add_argument("--degrade-input", action="store_true", help="Apply the training source transform to a clean field.")
    parser.add_argument("--upsampling", nargs="*", type=positive_int, help="Override the averaging grid for --degrade-input.")
    parser.add_argument("--noise", nargs="?", type=float, const=0.01, help="Override the noise level for --degrade-input.")
    parser.add_argument("--geometry-path", type=Path, help="Required to reproduce a masked training source.")
    parser.add_argument("--steps", type=positive_int, default=1, help="Euler steps per window (default: 1).")
    parser.add_argument("--method", choices=("euler",), default="euler", help="ODE integration method.")
    parser.add_argument("--batch-size", type=positive_int, default=8, help="Number of frames per call in framewise mode.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-ema", action="store_true", help="Use raw model weights instead of EMA weights.")
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    args.geometry_path = getattr(args, "geometry_path", None)
    if not args.degrade_input and (args.upsampling is not None or args.noise is not None or args.geometry_path is not None):
        parser.error("A source preprocessing override requires --degrade-input.")
    if args.noise is not None and (not math.isfinite(args.noise) or args.noise < 0):
        parser.error("--noise must be finite and nonnegative.")
    if args.output.resolve() in {args.data_path.resolve(), args.checkpoint.resolve()}:
        parser.error("The output path must differ from the input data and checkpoint paths.")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint_config(checkpoint)
    codec = FieldCodec(args.vae_dir, CASE, device)
    if checkpoint.get("vae_stats") != codec_settings(codec):
        raise ValueError("The supplied VAE statistics do not match the reconstruction checkpoint.")
    discard = args.discard_tail_frames
    if discard is None:
        discard = 0 if args.data_path.suffix.lower() == ".npy" else config["discard_tail_frames"]
    store = FieldStore(args.data_path, dataset_key=args.dataset_key or config["dataset_key"], discard_tail=discard)
    try:
        expected_size = config["latent_size"] * codec.downsampling_factor
        if codec.channels != config["latent_channels"] or store.shape[-2:] != (expected_size, expected_size):
            raise ValueError("The observation dimensions and VAE latent channels must match the checkpoint.")
        remaining = store.shape[1] - args.window_start
        count = args.frames or remaining
        if not 0 <= args.sample_index < store.shape[0] or args.window_start < 0 or not 1 <= count <= remaining:
            raise ValueError("The requested sample and frame range must be within the observations.")

        if config["model"].startswith("DiT-"):
            window_size = args.window_size or 20
        else:
            # Preserve the temporal context used during ST-DiT training.
            window_size = config["num_frames"]
            if args.window_size is not None and args.window_size != window_size:
                parser.error(f"This ST-DiT checkpoint requires a {window_size}-frame training window.")
            tail = count % window_size
            if tail:
                complete = count - tail
                print(
                    f"Warning: The requested {count} frames are not divisible by the {window_size}-frame training window. "
                    f"Only {complete} frames fit in complete windows. Dropping {tail} trailing frames.",
                    file=sys.stderr, flush=True,
                )
                if not complete:
                    parser.error("The selected frame range contains no complete training window.")
                count = complete

        model = make_model(config)
        state_key = "ema" if not args.no_ema and "ema" in checkpoint else "model"
        model.load_state_dict(checkpoint[state_key])
        del checkpoint
        model.to(device).eval()

        geometry = None
        if args.degrade_input:
            # Reapply the training degradation when inference starts from a clean field.
            if args.upsampling is not None:
                config["upsampling"] = parse_grid(args.upsampling)
            if args.noise is not None:
                config["noise"] = args.noise
            validate_grid(config["upsampling"], store.shape[-2:])
            if args.geometry_path is not None:
                masks = read_geometry(args.geometry_path, store.shape)
                geometry = torch.tensor(masks[args.sample_index], dtype=torch.float32, device=device)[None]
        output = np.empty((count, *store.shape[-2:]), dtype=np.float32)
        for offset in range(0, count, window_size):
            frames = min(window_size, count - offset)
            field = store.read(args.sample_index, args.window_start + offset, frames).unsqueeze(0).to(device)
            if args.degrade_input:
                field = degrade(field, config, codec, geometry)
            output[offset:offset + frames] = reconstruct(model, field, codec, config, args)
    finally:
        store.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        np.save(stream, output, allow_pickle=False)
    print(f"Saved {output.shape} to {args.output}.", flush=True)
