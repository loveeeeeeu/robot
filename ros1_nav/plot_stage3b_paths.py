"""Plot controlled Gazebo photo trials without treating simulated roles as perception."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pure", required=True)
    parser.add_argument("--slow", required=True)
    parser.add_argument("--photo", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if __package__:
        from .stage3b_figures import historical
    else:
        from stage3b_figures import historical
    output = Path(args.output)
    if output.suffix.lower() != ".png":
        parser.error("--output should end in .png")
    for ext in (".png", ".pdf", ".svg"):
        if output.with_suffix(ext).exists():
            raise FileExistsError(output.with_suffix(ext))
    historical(output, [Path(args.pure), Path(args.slow), Path(args.photo)])


if __name__ == "__main__":
    main()
