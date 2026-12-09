"""Export a single-rank SM89 Qwen4 core with device and host addresses below 1 TiB."""

import argparse
import hashlib
import re
from dataclasses import replace
from pathlib import Path

import hyperflare_recipes
from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE
from ignition.cli import main
from ignition.preparation import core_storage
from ignition.registry import resolve


MODEL = "local-inference-lab/Qwen4-35B-A3B-NVFP4"
UNPACKED_SNAPSHOT_REVISION = "42496ec4a707b56858943534cf3cd5b5aab93f15"
UNPACKED_INDEX_SHA256 = "d3875282a8dbf185f7e721aaa87fdd76f676a0e9c3a139e3d1a6894443837be8"
GIB = 1 << 30


class Qwen40BitStorage(core_storage.CoreStorage):
    def __init__(self, **kwargs):
        if kwargs.get("rank", 0) != 0 or kwargs.get("world", 1) != 1:
            raise ValueError("The 40-bit SM89 layout requires one rank")
        super().__init__(device_window=(256 * GIB, 256 * GIB), **kwargs)
        if self._host_reserved or self._host_vmm or self.host_regions:
            raise RuntimeError("The SM89 layout requires Linux identity-registered host pages")
        self.HOST_BASE = 512 * GIB
        self.HOST_RESERVATION_BYTES = 8 * GIB
        self._host_cursor = self.HOST_BASE


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Local snapshot of the pinned Qwen4 model")
    parser.add_argument("options", nargs=argparse.REMAINDER, help="Ignition arguments after the model ID")
    args = parser.parse_args()
    snapshot = args.snapshot.resolve(strict=True)
    revision = UNPACKED_SNAPSHOT_REVISION
    if snapshot.parent.name == "snapshots":
        if (snapshot.parent.parent.name != "models--" + MODEL.replace("/", "--")
                or not re.fullmatch("[0-9a-f]{40}", snapshot.name)):
            parser.error(f"expected a pinned Hugging Face snapshot of {MODEL}")
        revision = snapshot.name
    elif hashlib.sha256((snapshot / "model.safetensors.index.json").read_bytes()).hexdigest() != UNPACKED_INDEX_SHA256:
        parser.error(f"use the snapshot directory returned by 'hf download {MODEL} --revision COMMIT'")
    resolved = resolve(str(snapshot), recipes=(QWEN4_35B_RECIPE,))
    weights = replace(resolved.checkpoint, repository=MODEL, revision=revision)
    recipe = replace(resolved.recipe, checkpoints=(weights,), served_model_name=MODEL,
                     preparation_capabilities=((8, 9),))
    core_storage.CoreStorage = Qwen40BitStorage
    raise SystemExit(main(["export", MODEL, *args.options], recipes=(recipe,), prog="ignition",
                          source_roots=(("hyperflare_recipes", Path(hyperflare_recipes.__file__).parent),)))
