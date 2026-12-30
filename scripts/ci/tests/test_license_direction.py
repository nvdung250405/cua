"""Negative unit tests for scripts/check-license-direction.py (FF-1 license boundary gate)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts/check-license-direction.py"

MIT_LICENSE_TEXT = (
    "MIT License\n\n"
    "Permission is hereby granted, free of charge, to any person obtaining a copy "
    "of this software and associated documentation files.\n"
)


def _clean_git_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY"):
        env.pop(key, None)
    return env


def _load_module(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    loader.exec_module(mod)
    return mod


class LicenseDirectionNegativeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "LICENSE").write_text(MIT_LICENSE_TEXT, encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=self.root, env=_clean_git_env(), check=True)

    def write_crate(
        self,
        rel_dir: str,
        name: str,
        license_expr: str | None = "MIT",
        deps: dict[str, str] | None = None,
        dev_deps: dict[str, str] | None = None,
    ) -> Path:
        crate_dir = self.root / rel_dir
        (crate_dir / "src").mkdir(parents=True, exist_ok=True)
        (crate_dir / "src/lib.rs").write_text("pub fn marker() {}\n", encoding="utf-8")
        lines = [
            "[package]",
            f'name = "{name}"',
            'version = "0.1.0"',
            'edition = "2021"',
        ]
        if license_expr is not None:
            lines.append(f'license = "{license_expr}"')
        if deps:
            lines.append("")
            lines.append("[dependencies]")
            for dep_name, dep_path in deps.items():
                lines.append(f'{dep_name} = {{ path = "{dep_path}" }}')
        if dev_deps:
            lines.append("")
            lines.append("[dev-dependencies]")
            for dep_name, dep_path in dev_deps.items():
                lines.append(f'{dep_name} = {{ path = "{dep_path}" }}')
        manifest = crate_dir / "Cargo.toml"
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return manifest

    def run_check(self, *extra_args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(self.root), "--strict", "--include-dev", *extra_args],
            cwd=self.root,
            env=_clean_git_env(),
            capture_output=True,
            text=True,
        )

    def test_case1_mit_depending_on_mit_and_apache_passes(self):
        self.write_crate("crates/core-mit", "core-mit", "MIT")
        self.write_crate("crates/util-apache", "util-apache", "Apache-2.0")
        self.write_crate(
            "crates/driver-mit",
            "driver-mit",
            "MIT",
            deps={"core-mit": "../core-mit", "util-apache": "../util-apache"},
        )
        res = self.run_check()
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("No licence direction violations.", res.stdout)

    def test_case2_mit_runtime_dep_on_fsl_fails(self):
        self.write_crate("crates/media-fsl", "media-fsl", "FSL-1.1-MIT")
        self.write_crate(
            "crates/driver-mit",
            "driver-mit",
            "MIT",
            deps={"media-fsl": "../media-fsl"},
        )
        res = self.run_check()
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("driver-mit (crates/driver-mit)", res.stdout)
        self.assertIn("media-fsl (crates/media-fsl)", res.stdout)
        self.assertIn("FSL-1.1-MIT", res.stdout)
        self.assertIn("runtime", res.stdout)

    def test_case3_mit_runtime_dep_on_agpl_fails(self):
        self.write_crate("crates/perception-agpl", "perception-agpl", "AGPL-3.0-only")
        self.write_crate(
            "crates/driver-mit",
            "driver-mit",
            "MIT",
            deps={"perception-agpl": "../perception-agpl"},
        )
        res = self.run_check()
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("driver-mit (crates/driver-mit)", res.stdout)
        self.assertIn("perception-agpl (crates/perception-agpl)", res.stdout)
        self.assertIn("AGPL-3.0-only", res.stdout)

    def test_case4_mit_dev_dep_on_fsl_fails_with_include_dev(self):
        self.write_crate("crates/media-fsl", "media-fsl", "FSL-1.1-MIT")
        self.write_crate(
            "crates/driver-mit",
            "driver-mit",
            "MIT",
            dev_deps={"media-fsl": "../media-fsl"},
        )
        res = self.run_check()
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("driver-mit (crates/driver-mit)", res.stdout)
        self.assertIn("media-fsl (crates/media-fsl)", res.stdout)
        self.assertIn("FSL-1.1-MIT", res.stdout)
        self.assertIn("dev", res.stdout)

    def test_case5_strict_fails_when_crate_has_no_declared_license(self):
        self.write_crate("crates/undeclared-crate", "undeclared-crate", license_expr=None)
        res = self.run_check()
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("undeclared-crate (crates/undeclared-crate)", res.stdout)
        self.assertIn("no declared licence", res.stdout)


class LicenseDirectionWiringTests(unittest.TestCase):
    def test_allowlist_forbids_fsl_and_agpl(self):
        mod = _load_module("check_license_direction_under_test", SCRIPT)
        self.assertNotIn("FSL-1.1-MIT", mod.ALLOWED)
        self.assertNotIn("AGPL-3.0-only", mod.ALLOWED)
        self.assertNotIn("AGPL-3.0", mod.ALLOWED)

    def test_bin_ci_routes_license_direction_in_quick_tier(self):
        ci = _load_module("bin_ci_license_routing", REPO / "bin/ci")

        class DummyCtx:
            notes: list[str] = []
            rust_env: dict[str, str] = {}

            def docs_generators(self, _changes):
                return []

            def crate_trigger(self, *_args):
                return False

        for path in (
            "libs/cua-driver/rust/crates/cua-driver-core/Cargo.toml",
            "libs/cua-driver/typescript/package.json",
            "libs/cua-driver/python/pyproject.toml",
            "libs/lume/Package.swift",
            "LICENSE.md",
            "scripts/check-license-direction.py",
            ".github/workflows/license-check.yml",
        ):
            checks = [
                c
                for c in ci.static_checks(ci.Changes("HEAD", "HEAD", [path]), DummyCtx())
                if c.id == "license-direction"
            ]
            self.assertEqual(len(checks), 1, path)
            self.assertEqual(checks[0].tier, "quick")
            self.assertEqual(checks[0].cmd, "python3 scripts/check-license-direction.py --include-dev")
            self.assertNotIn("--strict", checks[0].cmd)
            self.assertIn(
                ("license-check.yml", "python3 scripts/check-license-direction.py --include-dev"),
                checks[0].ci,
            )


if __name__ == "__main__":
    unittest.main()
