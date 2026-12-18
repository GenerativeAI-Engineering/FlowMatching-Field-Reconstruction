"""Train the solid-mechanics stress reconstruction model."""

if __package__:
    from .reconstruction import train_cli
else:
    from reconstruction import train_cli


if __name__ == "__main__":
    train_cli()
