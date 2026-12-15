"""Command line for offline evaluation."""

import argparse

from modelsentry import __version__
from modelsentry.evaluation.cli import register


def main(argv=None):
    parser = argparse.ArgumentParser(prog="modelsentry")
    parser.add_argument("--version", action="version", version=__version__)
    register(parser.add_subparsers(required=True))
    args = parser.parse_args(argv)
    try:
        status = args.func(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(f"{args.stage} failed ({type(error).__name__}). Check input format, digests and output paths.")
    parser.exit(status)


if __name__ == "__main__":
    main()
