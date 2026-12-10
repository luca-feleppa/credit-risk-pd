"""Freeze the artifacts evaluated on the test set (before milestone 5).

``python -m pd_model.freeze`` writes ``config.FREEZE_FILE`` with the SHA-256
of the fitted models and of the feature dataset. The file is committed with
the frozen pre-registration; ``python -m pd_model.evaluate --final`` refuses
to run if any artifact differs from it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pd_model import config
from pd_model.evaluate import sha256


def freeze(
    freeze_file: Path = config.FREEZE_FILE,
    artifacts: tuple[Path, ...] = config.FROZEN_ARTIFACTS,
) -> dict[str, str]:
    """Write the SHA-256 of every artifact to ``freeze_file`` and return them.

    Raises:
        RuntimeError: if the freeze file already exists (a freeze is written once).
    """
    if Path(freeze_file).exists():
        raise RuntimeError(f"{freeze_file} already exists: the freeze is written once")
    hashes = {Path(a).name: sha256(a) for a in artifacts}
    payload = {"main_model": config.MAIN_MODEL, "sha256": hashes}
    Path(freeze_file).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return hashes


def main(argv: list[str] | None = None) -> None:
    """Write the freeze file and print the hashes."""
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    for name, digest in freeze().items():
        print(f"{digest}  {name}")


if __name__ == "__main__":
    main()
