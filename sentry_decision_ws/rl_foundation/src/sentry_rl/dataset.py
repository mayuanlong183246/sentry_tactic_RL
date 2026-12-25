"""Export checked, provenance-scoped dataset rows without a trainer."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

from .recording import EpisodeRecorder, check_model_contract, data_views, model_contract, split_episodes


KINDS = ("bc", "dagger", "ppo")


def export_dataset(directories: list[Path], destination: Path, *, kind: str,
                   validation_fraction: float = .2, seed: int = 0) -> dict[str, int]:
    if kind not in KINDS or not directories:
        raise ValueError("select a dataset kind and one or more episode directories")
    reports, eligible = [], {}
    contract = None
    for directory in directories:
        # Spectator sessions can be very large. Detect their backend before loading frames.
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("backend") != "native_match":
            raise ValueError("dataset exports require native_match evidence")
        report = EpisodeRecorder.validate(directory)
        views = data_views(report)
        if contract is None:
            contract = model_contract(report.manifest)
        else:
            check_model_contract(contract, report.manifest)
        eligible[views.episode_id] = getattr(views, kind)
        reports.append(report)

    train, validation = split_episodes(reports, validation_fraction=validation_fraction, seed=seed)
    splits = {name: [row for report in group for row in eligible[report.manifest["episode_id"]]]
              for name, group in (("train", train), ("validation", validation))}
    counts = {name: len(rows) for name, rows in splits.items()}
    if not any(counts.values()):
        raise ValueError(f"no eligible {kind} rows in the specified episodes")

    payload = {"format": "arena-training-dataset-v1", "kind": kind, "model_contract": contract,
               "split": {"method": "scenario-sha256-v1", "seed": seed, "validation_fraction": validation_fraction},
               **splits}
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".dataset-", mode="w", encoding="utf-8",
                                     delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary, destination)
        finally:
            temporary.unlink()
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("episodes", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        counts = export_dataset(args.episodes, args.output, kind=args.kind,
                                validation_fraction=args.validation_fraction, seed=args.seed)
    except (OSError, ValueError, KeyError) as error:
        print(f"Dataset export: {error}", file=sys.stderr)
        return 1
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
