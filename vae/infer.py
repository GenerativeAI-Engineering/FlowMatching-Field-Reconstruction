"""Encode a scalar field or decode a latent sequence with an exported VAE."""

import argparse
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .codec import FieldCodec
    from .data import FieldStore
else:
    from codec import FieldCodec
    from data import FieldStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("encode", "decode"))
    parser.add_argument("--case", required=True, choices=("solid", "fluid", "acoustics"))
    parser.add_argument("--data-path", required=True, type=Path,
                        help="Field array or HDF5 input for encoding, or a [T,C,H,W] NumPy latent array for decoding.")
    parser.add_argument("--vae-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sample-index", type=int, default=0, help="Sample to encode from a field dataset.")
    parser.add_argument("--dataset-key", default="t0_fields/pressure", help="Dataset key for HDF5 input.")
    parser.add_argument("--batch-size", type=int, default=8, help="Number of frames processed per VAE call.")
    parser.add_argument("--latent-mode", choices=("mode", "sample"), default="mode")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("The batch size must be positive.")
    if args.output.resolve() == args.data_path.resolve():
        parser.error("The output path must differ from the input path.")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    codec = FieldCodec(args.vae_dir, args.case, device)
    outputs = []
    if args.operation == "encode":
        # Read the selected field sequence in batches to limit device memory use.
        store = FieldStore(args.data_path, dataset_key=args.dataset_key)
        try:
            frame_count = store.shape[1]
            if any(size % codec.downsampling_factor for size in store.shape[-2:]):
                raise ValueError("The field dimensions must be divisible by the VAE downsampling factor.")
            for start in range(0, frame_count, args.batch_size):
                count = min(args.batch_size, frame_count - start)
                batch = store.read(args.sample_index, start, count).unsqueeze(0).to(device)
                outputs.append(codec.encode(batch, args.latent_mode)[0].cpu())
        finally:
            store.close()
    else:
        # Decode batches from a memory-mapped latent sequence.
        latent = np.load(args.data_path, mmap_mode="r", allow_pickle=False)
        if latent.ndim != 4 or min(latent.shape) < 1 or latent.shape[1] != codec.channels:
            raise ValueError(f"Expected a nonempty [T,{codec.channels},H,W] latent array.")
        for start in range(0, len(latent), args.batch_size):
            batch = np.array(latent[start:start + args.batch_size], dtype=np.float32, copy=True)
            outputs.append(codec.decode(torch.from_numpy(batch).unsqueeze(0).to(device))[0].cpu())

    output = torch.cat(outputs, dim=0).numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        np.save(stream, output, allow_pickle=False)
    print(f"Saved {output.shape} to {args.output}.", flush=True)


if __name__ == "__main__":
    main()
