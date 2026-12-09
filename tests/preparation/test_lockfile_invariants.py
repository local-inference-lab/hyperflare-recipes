# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for lockfile invariants, Depends-On resolution, and dev_env commands."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module(relpath: str, name: str):
    path = REPO_ROOT / relpath
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


check_lockfile = _load_module("tools/check_lockfile.py", "_test_check_lockfile")
depends_on = _load_module("tools/depends_on.py", "_test_depends_on")
dev_env = _load_module("scripts/dev_env.py", "_test_dev_env")

FI_SHA = "a" * 40
FLARE_SHA = "b" * 40
OTHER_SHA = "c" * 40


def _write_fixture_repo(
    root: Path,
    *,
    fi_url: str = f"https://github.com/local-inference-lab/flashinfer.git?branch=main#{FI_SHA}",
    ign_url: str = f"https://github.com/NVIDIA/hyperflare-inference.git?branch=main#{FLARE_SHA}",
    hp_url: str = (
        f"https://github.com/NVIDIA/hyperflare-inference.git"
        f"?subdirectory=heliopause&branch=main#{FLARE_SHA}"
    ),
    cublas_version: str = "13.10.1.6",
    cutlass_version: str = "4.8.1",
    fi_source_extra: str = "",
) -> None:
    (root / "pyproject.toml").write_text(
        f"""
[project]
name = "hyperflare-recipes"
version = "0.1.0"

[tool.uv]
override-dependencies = [
    "nvidia-cublas>=13.6.1.10; sys_platform == 'linux' and (platform_machine == 'aarch64' or platform_machine == 'x86_64')",
]

[tool.uv.sources]
ignition = {{ git = "https://github.com/NVIDIA/hyperflare-inference.git", branch = "main" }}
flashinfer-python = {{ git = "https://github.com/local-inference-lab/flashinfer.git", branch = "main"{fi_source_extra} }}
""",
        encoding="utf-8",
    )
    (root / "uv.lock").write_text(
        f"""
version = 1

[[package]]
name = "flashinfer-python"
version = "0.6.6"
source = {{ git = "{fi_url}" }}

[[package]]
name = "ignition"
version = "0.1.0"
source = {{ git = "{ign_url}" }}

[[package]]
name = "flare-heliopause"
version = "0.1.0"
source = {{ git = "{hp_url}" }}

[[package]]
name = "nvidia-cublas"
version = "{cublas_version}"
source = {{ registry = "https://pypi.org/simple" }}

[[package]]
name = "nvidia-cutlass-dsl"
version = "{cutlass_version}"
source = {{ registry = "https://pypi.org/simple" }}
""",
        encoding="utf-8",
    )


def test_live_repo_lockfile_invariants():
    assert check_lockfile.validate_repo(REPO_ROOT, check_uv=False) == []


def test_check_lockfile_rejects_split_flare_revisions(tmp_path):
    _write_fixture_repo(
        tmp_path,
        hp_url=(
            f"https://github.com/NVIDIA/hyperflare-inference.git"
            f"?subdirectory=heliopause&branch=main#{OTHER_SHA}"
        ),
    )
    errors = check_lockfile.validate_repo(tmp_path, check_uv=False)
    assert any("split Git revisions" in err for err in errors)


def test_check_lockfile_rejects_transitive_rev_shadowing(tmp_path):
    _write_fixture_repo(
        tmp_path,
        fi_url=f"https://github.com/local-inference-lab/flashinfer.git?rev={FI_SHA}#{FI_SHA}",
    )
    errors = check_lockfile.validate_repo(tmp_path, check_uv=False)
    assert any("must track branch=main" in err for err in errors)


def test_check_lockfile_rejects_pyproject_rev_and_skewed_cuda_pins(tmp_path):
    _write_fixture_repo(
        tmp_path,
        fi_source_extra=f', rev = "{FI_SHA}"',
        cublas_version="13.4.1.3",
        cutlass_version="4.7.0",
    )
    errors = check_lockfile.validate_repo(tmp_path, check_uv=False)
    assert any("must not set 'rev'" in err for err in errors)
    assert any("nvidia-cublas" in err for err in errors)
    assert any("nvidia-cutlass-dsl" in err for err in errors)


def test_parse_depends_on_handles_shorthand_urls_and_dedup():
    body = """
    Depends-On: NVIDIA/hyperflare-inference#893
    depends-on: https://github.com/local-inference-lab/flashinfer/pull/301
    Depends-On: nvidia/hyperflare-inference#893
    """
    refs = depends_on.parse_depends_on(body)
    assert [(r.repo, r.number) for r in refs] == [
        ("NVIDIA/hyperflare-inference", 893),
        ("local-inference-lab/flashinfer", 301),
    ]


def test_resolve_depends_on_states_and_gate(tmp_path):
    _write_fixture_repo(tmp_path)
    lock_path = tmp_path / "uv.lock"

    def fake_api(path: str, token: str | None) -> dict:
        if path == "repos/NVIDIA/hyperflare-inference/pulls/10":
            return {"state": "open", "merged": False, "head": {"sha": OTHER_SHA}}
        if path == "repos/local-inference-lab/flashinfer/pulls/20":
            return {
                "state": "closed",
                "merged": True,
                "merge_commit_sha": FI_SHA,
                "head": {"sha": FI_SHA},
            }
        if path == f"repos/local-inference-lab/flashinfer/compare/{FI_SHA}...{FI_SHA}":
            return {"status": "identical"}
        if path == "repos/local-inference-lab/flashinfer/pulls/21":
            return {
                "state": "closed",
                "merged": True,
                "merge_commit_sha": OTHER_SHA,
                "head": {"sha": OTHER_SHA},
            }
        if path == f"repos/local-inference-lab/flashinfer/compare/{OTHER_SHA}...{FI_SHA}":
            return {"status": "behind"}
        if path == "repos/NVIDIA/hyperflare-inference/pulls/11":
            return {"state": "closed", "merged": False, "head": {"sha": OTHER_SHA}}
        raise AssertionError(f"unexpected path {path}")

    resolved = depends_on.resolve_dependencies(
        "Depends-On: NVIDIA/hyperflare-inference#10\n"
        "Depends-On: local-inference-lab/flashinfer#20\n",
        lock_path=lock_path,
        api_get=fake_api,
    )
    by_repo = {r.repo: r for r in resolved}
    assert by_repo["NVIDIA/hyperflare-inference"].status == "needs_override"
    assert by_repo["NVIDIA/hyperflare-inference"].fetch_ref == "refs/pull/10/head"
    assert by_repo["local-inference-lab/flashinfer"].status == "satisfied"

    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps([r.__dict__ for r in resolved]), encoding="utf-8")
    assert depends_on.main(["gate", "--plan", str(plan_path)]) == 1

    # Satisfied-only plan passes the merge gate.
    satisfied = [r.__dict__ for r in resolved if r.status == "satisfied"]
    plan_path.write_text(json.dumps(satisfied), encoding="utf-8")
    assert depends_on.main(["gate", "--plan", str(plan_path)]) == 0

    # Merged-but-not-yet-locked still overrides and blocks merge.
    behind = depends_on.resolve_dependencies(
        "Depends-On: local-inference-lab/flashinfer#21\n",
        lock_path=lock_path,
        api_get=fake_api,
    )
    assert len(behind) == 1 and behind[0].status == "needs_override"
    assert behind[0].fetch_ref == OTHER_SHA

    # Closed unmerged, disallowed repo, and duplicate repo are blocked.
    bad = depends_on.resolve_dependencies(
        "Depends-On: NVIDIA/hyperflare-inference#11\n"
        "Depends-On: NVIDIA/hyperflare-inference#10\n"
        "Depends-On: someone/other-repo#5\n",
        lock_path=lock_path,
        api_get=fake_api,
    )
    assert [r.status for r in bad] == ["blocked", "blocked", "blocked"]


def test_dev_env_upgrade_pairs_ignition_and_heliopause(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(dev_env, "_run", lambda cmd: calls.append(list(cmd)))
    assert dev_env.main(["upgrade", "--flare", "--no-sync"]) == 0
    assert calls[0] == [
        "uv",
        "lock",
        "--upgrade-package",
        "ignition",
        "--upgrade-package",
        "flare-heliopause",
    ]
    assert calls[1][1].endswith("tools/check_lockfile.py")


def test_dev_env_link_installs_heliopause_before_editable_flare(monkeypatch, tmp_path):
    flare_dir = tmp_path / "flare"
    (flare_dir / "heliopause").mkdir(parents=True)
    (flare_dir / "pyproject.toml").write_text("[project]\nname='ignition'\n", encoding="utf-8")
    (flare_dir / "heliopause" / "pyproject.toml").write_text(
        "[project]\nname='flare-heliopause'\n", encoding="utf-8"
    )

    calls: list[list[str]] = []
    monkeypatch.setattr(dev_env, "_run", lambda cmd: calls.append(list(cmd)))
    monkeypatch.setattr(dev_env, "_cmd_status", lambda: None)

    assert dev_env.main(["link", "--flare", str(flare_dir), "--no-sync", "--qualification"]) == 0
    assert len(calls) == 2
    assert calls[0][:5] == ["uv", "pip", "install", "--python", str(dev_env._venv_python())]
    assert "--config-settings" in calls[0]
    assert "build-args=--features=qualification" in calls[0]
    assert calls[0][-1] == str(flare_dir / "heliopause")
    assert calls[1][-2:] == ["-e", str(flare_dir)]
