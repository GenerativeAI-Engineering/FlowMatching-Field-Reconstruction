"""Reconstruct a solid-mechanics stress field from observations."""

if __package__:
    from .reconstruction import infer_cli
else:
    from reconstruction import infer_cli


if __name__ == "__main__":
    infer_cli()
