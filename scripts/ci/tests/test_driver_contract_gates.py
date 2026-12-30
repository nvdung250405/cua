"""Routing and workflow-sync tests for FF-2 Cua Driver contract & C ABI regression gates."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def _load_bin_ci():
    loader = importlib.machinery.SourceFileLoader("bin_ci_driver_contract_gates", str(REPO / "bin/ci"))
    spec = importlib.util.spec_from_loader("bin_ci_driver_contract_gates", loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bin_ci_driver_contract_gates"] = mod
    loader.exec_module(mod)
    return mod


ci = _load_bin_ci()


class DummyContext:
    def __init__(self, crate_hits=()):
        self.notes = []
        self.rust_env = {}
        self._crate_hits = set(crate_hits)

    def docs_generators(self, _changes):
        return []

    def crate_trigger(self, changes, _ws_root, roots, path_rx):
        return bool(changes.touches(path_rx)) or bool(self._crate_hits & set(roots))


def planned(files, *, crate_hits=(), full=False):
    changes = ci.Changes("HEAD", "HEAD", files, full=full)
    return {c.id: c for c in ci.static_checks(changes, DummyContext(crate_hits=crate_hits))}


class DriverContractGatesTest(unittest.TestCase):
    def test_abi_header_file_change_triggers_driver_abi_header(self):
        checks = planned(["libs/cua-driver/rust/include/cua_driver_abi.h"])
        self.assertIn("driver-abi-header", checks)
        abi = checks["driver-abi-header"]
        self.assertEqual(abi.cwd, "libs/cua-driver/rust")
        self.assertEqual(
            abi.cmd,
            "cargo run --locked -p cua-driver-bindgen --bin cua-driver-abi-header -- --check",
        )
        self.assertEqual(
            abi.fix,
            "(cd libs/cua-driver/rust && cargo run --locked -p cua-driver-bindgen --bin cua-driver-abi-header)",
        )
        self.assertTrue(abi.safe_fix)
        self.assertEqual(abi.tools, ("cargo",))
        self.assertEqual(abi.group, "cargo:libs/cua-driver/rust")
        self.assertEqual(abi.tier, "build")
        self.assertIn(
            (
                "ci-cua-driver-contract-clients.yml",
                "cargo run --locked -p cua-driver-bindgen --bin cua-driver-abi-header -- --check",
            ),
            abi.ci,
        )

    def test_bindgen_sdk_or_core_crate_change_triggers_driver_abi_header(self):
        for crate, path in (
            ("cua-driver-bindgen", "libs/cua-driver/rust/crates/cua-driver-bindgen/src/lib.rs"),
            ("cua-driver-sdk", "libs/cua-driver/rust/crates/cua-driver-sdk/src/lib.rs"),
            ("cua-driver-core", "libs/cua-driver/rust/crates/cua-driver-core/src/lib.rs"),
        ):
            checks = planned([path], crate_hits={crate})
            self.assertIn("driver-abi-header", checks, crate)

    def test_contract_manifest_or_crate_change_triggers_driver_contract(self):
        for files, hits in (
            (["libs/cua-driver/contract/manifest.json"], set()),
            (
                ["libs/cua-driver/rust/crates/cua-driver-contract/src/cursor_tools.rs"],
                {"cua-driver-contract"},
            ),
        ):
            checks = planned(files, crate_hits=hits)
            self.assertIn("driver-contract", checks, files)
            self.assertIn("cua-contract-gen -- all --check", checks["driver-contract"].cmd)

    def test_unrelated_file_does_not_trigger_driver_contract_or_abi_header(self):
        checks = planned(["README.md"])
        self.assertNotIn("driver-abi-header", checks)
        self.assertNotIn("driver-contract", checks)

    def test_full_mode_includes_driver_contract_and_abi_header(self):
        checks = planned([], full=True)
        self.assertIn("driver-contract", checks)
        self.assertIn("driver-abi-header", checks)

    def test_verify_sync_passes_with_driver_abi_header_wired(self):
        self.assertEqual(ci.verify_sync(), 0)


if __name__ == "__main__":
    unittest.main()
