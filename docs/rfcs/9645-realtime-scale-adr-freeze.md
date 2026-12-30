---
title: Real-time Cua Driver scaling architectural decision freeze (ADR-001..003)
authors:
  - cua-driver
created: 2026-12-30
last_updated: 2026-12-30
status: accepted
discussion: https://github.com/trycua/cua/issues/9645
rfc_pr:
implementation:
  - https://github.com/trycua/cua/issues/9645
supersedes:
superseded_by:
---

# RFC: Real-time Cua Driver scaling architectural decision freeze (ADR-001..003)

## Summary

This RFC freezes three foundational architectural decisions required before
extending [live window observation](9645-live-window-observation.md) (`#9645`)
with real-time overlays, user-first input arbitration, two-tier synchronous
guardrails, and a local full-duplex media plane:

1. **ADR-001 (License Boundary & Sidecar Isolation):** Keep `libs/cua-driver`
   100% `MIT`; never add `FSL-1.1-MIT` or `AGPL-3.0-only` crates to its
   dependency graph (including `dev-dependencies`). Extend the existing MIT
   `cua_driver_core::ipc::lanes` ring buffer with a clean MIT wire shim
   compatible with `rcdp v2`, and isolate optional hardware video encoding
   (`cua-media-codec`, `FSL-1.1-MIT`) behind an out-of-process sidecar
   boundary.
2. **ADR-002 (Two-Stage Phase 2 Safety Rollout):** Split runtime guardrails
   into **Phase 2A** (shipping deterministic Rust `ActionRiskPolicy` < 1 ms +
   HUD-aware `ReviewPause` overlay) and **Phase 2B** (rolling out local
   `CUA-S1` ONNX INT8 via `ort` in **Shadow Mode** first, promoting to blocking
   only after `ECE < 0.05`, CPU `p95 <= 20 ms`, and red-team acceptance pass).
3. **ADR-003 (Locked Operational & Privacy Defaults):** Lock cross-OS global
   kill-switch defaults (`Ctrl+Alt+X` on Windows and Linux, `Cmd+Option+X` on
   macOS; `Ctrl+Shift+Esc` banned as Windows default due to Task Manager
   collision) and require a minimal built-in privacy masking denylist
   (password managers and OS notification centers, Host-extensible) whenever
   `full_desktop` capture is opted in.

## Motivation

Scaling `cua-driver` from turn-based live observation (`#9645`) toward
continuous real-time co-pilot sessions introduces three cross-cutting failure
modes if left undecided before implementation begins:

- **License contamination across monorepo boundaries:** `libs/cua-driver` is
  `MIT`, while `libs/cua/crates/cua-media-codec` and `cua-media-protocol` are
  `FSL-1.1-MIT`. Directly importing `cua-media-*` into `libs/cua-driver` would
  violate the monorepo license direction policy enforced by
  [`scripts/check-license-direction.py`](../../scripts/check-license-direction.py)
  and [`.github/workflows/license-check.yml`](../../.github/workflows/license-check.yml).
- **Coupling deterministic safety delivery to ML model calibration:** Evidence
  in [`libs/cua-s1/MODEL_CARD.md`](../../libs/cua-s1/MODEL_CARD.md) shows that
  4B-class local models cannot meet a `< 20 ms` synchronous CPU budget, while
  sub-1M models (`cua-s1-nano`) require OOD confidence calibration to avoid
  overconfident misclassification. Blocking deterministic policy checks and
  `ReviewPause` on ML calibration delays high-value safety controls.
- **OS shortcut collisions and accidental sensitive-window exposure:** Using
  `Ctrl+Shift+Esc` on Windows invokes Task Manager at the OS level, and
  opting into full-desktop capture without a built-in privacy denylist risks
  exposing password managers and OS notifications to remote models.

## Goals

- Enforce a verifiable, CI-backed MIT license boundary for all
  `libs/cua-driver` crates via `bin/ci --quick` (`FF-1`).
- Decouple Phase 2A deterministic safety shipping from Phase 2B local ML model
  calibration and promotion.
- Establish conflict-free cross-OS kill-switch defaults and baseline privacy
  masking rules before Phase 1 overlay and input-hook work starts.

## Non-goals

- Changing the license of `libs/cua-driver`, `libs/cua/crates/cua-media-*`, or
  any existing monorepo package.
- Enabling `--strict` license-declaration enforcement repo-wide in
  `bin/ci --quick` while unrelated legacy examples, fixtures, and Swift
  packages still fall back to nearest `LICENSE` files.
- Implementing overlay tools, input hooks, telemetry marks, or media sidecars
  in this ADR freeze increment.

## Terminology

- **MIT wire shim:** A minimal `MIT`-licensed framing implementation inside
  `libs/cua-driver` that speaks the documented `rcdp v2` wire contract
  ([`libs/cua/proto/MEDIA.md`](../../libs/cua/proto/MEDIA.md)) without
  depending on `FSL-1.1-MIT` crates.
- **Out-of-process media sidecar:** An optional helper process communicating
  with `cua-driver` over local IPC (`cua_driver_core::ipc::lanes`) to perform
  hardware video encoding without entering the `libs/cua-driver` dependency
  graph or sharing its crash domain.
- **Shadow Mode (`tier2_mode = Shadow`):** Executing the local `CUA-S1` ONNX
  classifier asynchronously or synchronously for telemetry logging only
  (score, calibration metrics, latency) without blocking or modifying action
  execution.
- **HUD-Aware Arbitration:** Input-arbitration rule during `ReviewPause` where
  pointer movement and clicks inside the `ReviewPause` HUD bounds do not
  trigger `user_takeover`, while input on the target application outside the
  HUD triggers `external_takeover` and rejects the pending action.

## Current state

- All 14 crates under `libs/cua-driver/rust/crates/*` inherit `license = "MIT"`
  from [`libs/cua-driver/rust/Cargo.toml`](../../libs/cua-driver/rust/Cargo.toml)
  and pass `python3 scripts/check-license-direction.py --include-dev` with zero
  violations.
- [`libs/cua-driver/rust/crates/cua-driver-core/src/ipc/lanes/mod.rs`](../../libs/cua-driver/rust/crates/cua-driver-core/src/ipc/lanes/mod.rs)
  already provides an `MIT`-licensed IPC frame ring (`FrameWriter`,
  `FrameReader`, `TargetEpoch`).
- [`libs/cua/crates/cua-media-codec/src/lib.rs`](../../libs/cua/crates/cua-media-codec/src/lib.rs)
  provides `FSL-1.1-MIT` hardware video encoding and loopback `AudioCapture`
  (desktop/app output audio, not host microphone input).
- [`.github/workflows/license-check.yml`](../../.github/workflows/license-check.yml)
  runs `python3 scripts/check-license-direction.py --include-dev` on PRs, but
  [`bin/ci`](../../bin/ci) did not yet run this check locally in `--quick` mode.

## Proposal

### ADR-001: 100% MIT `cua-driver` Core & Out-of-Process Media Sidecar Isolation

- **Status:** Accepted & Locked.
- **Decision:**
  1. Never add `FSL-1.1-MIT` crates (`cua-media-codec`, `cua-media-protocol`,
     `cua-media-transport`) or `AGPL-3.0-only` crates to `dependencies`,
     `build-dependencies`, or `dev-dependencies` of any crate in
     `libs/cua-driver`.
  2. Build the local real-time Media Plane by extending
     `cua_driver_core::ipc::lanes` (`MIT`) and implementing a clean `MIT` wire
     shim compatible with the `rcdp v2` wire specification in
     [`libs/cua/proto/MEDIA.md`](../../libs/cua/proto/MEDIA.md).
  3. Isolate heavy hardware video encoding (including any reuse of
     `cua-media-codec` under `FSL-1.1-MIT`) behind an optional out-of-process
     sidecar/plugin boundary connected over local IPC. This preserves MIT
     licensing and isolates GPU driver crashes (`NVENC`, `VA-API`,
     `VideoToolbox`, `MediaFoundation`) from the driver daemon.
- **Verification (`FF-1`):** Run
  `python3 scripts/check-license-direction.py --include-dev` in
  `bin/ci --quick` (synced with `.github/workflows/license-check.yml`), backed
  by isolated negative unit tests running `--strict --include-dev` against
  temporary fixtures to prove `FSL-1.1-MIT`, `AGPL-3.0-only`, dev-dependency
  violations, and undeclared licenses are rejected.

### ADR-002: Two-Stage Phase 2 Safety Rollout (Phase 2A Deterministic Gate -> Phase 2B `CUA-S1` Shadow-to-Block)

- **Status:** Accepted & Locked.
- **Decision:**
  1. **Phase 2A (Shipping Default):** Implement and enable by default Tier-1
     deterministic Rust `ActionRiskPolicy` (`< 1 ms` per action) paired with
     the `ReviewPause` HUD (using HUD-Aware Arbitration) and Accessibility Tree
     diffing.
  2. **Phase 2B (Shadow-to-Block Promotion):** Package `cua-s1-nano-guard`
     quantized to ONNX INT8 via workspace `ort`, shipping initially in
     `tier2_mode = Shadow` (telemetry logging only, non-blocking). Promote to
     `tier2_mode = Enforce` (fail-closed to `ReviewPause` on high risk,
     uncertainty, timeout, or missing weights) only after passing:
     - OOD calibration `ECE < 0.05`;
     - CPU inference latency `p95 <= 20 ms` within a hard `20 ms` worker-pool
       timeout;
     - `>= 95%` pass rate on the `cua-bench` visual prompt-injection red-team
       suite.
- **Verification (`FF-6A` / `FF-6B`):** Separate CI/eval gates for Phase 2A
  deterministic invariants and Phase 2B Shadow-to-Enforce promotion.

### ADR-003: Locked Operational & Privacy Defaults

- **Status:** Accepted & Locked.
- **Decision:**
  1. **Global Kill-Switch defaults (user-remappable via config):**
     - **Windows:** `Ctrl+Alt+X` (built-in alternative: `Ctrl+Shift+Backspace`;
       `Ctrl+Shift+Esc` is explicitly prohibited as default because Windows
       reserves it for Task Manager).
     - **macOS:** `Cmd+Option+X`.
     - **Linux (X11/Wayland):** `Ctrl+Alt+X`.
  2. **Privacy masking for opt-in `full_desktop` capture:** `cua-driver`
     maintains a minimal built-in denylist (common password managers such as
     1Password, Bitwarden, KeePass, Keychain, plus OS notification
     centers/banners) excluded or masked by default whenever `full_desktop` is
     enabled, while allowing the Host to append additional rules through config
     or a `bounded` manifest.
- **Verification:** Cross-OS keybinding default unit tests in Phase 1 and
  privacy-denylist exclusion/masking tests in Phase 3.

## Alternatives considered

1. **Direct dependency from `cua-driver` on `cua-media-codec` (`FSL-1.1-MIT`):**
   Rejected because it breaks `cua-driver`'s `MIT` license guarantee, fails
   `scripts/check-license-direction.py --include-dev`, and pulls GPU encoder
   driver crash risk into the core daemon process.
2. **Blocking Phase 2 delivery until `CUA-S1` Tier-2 blocking is calibrated:**
   Rejected because deterministic Tier-1 policy gating and `ReviewPause` deliver
   immediate protection for irreversible actions without ML latency or OOD
   false-positive risk.
3. **Using `Ctrl+Shift+Esc` or double-`Esc` as default kill-switch:**
   Rejected because `Ctrl+Shift+Esc` triggers Windows Task Manager and
   unintercepted double-`Esc` leaks the first `Esc` keypress into active
   application inputs.

## Compatibility and migration

- Zero breaking changes to the default `cua-driver mcp` surface (`apps`,
  `browser`, `computer`), `cua_driver_*_v1` C ABI, or `#9645` live observation
  envelope.
- Adding `license-direction` to `bin/ci --quick` runs the exact `--include-dev`
  command already blocking PRs in `.github/workflows/license-check.yml`, so no
  existing clean branch is broken.

## Security, privacy, and telemetry

- **License supply-chain boundary:** `ALLOWED` in
  `scripts/check-license-direction.py` remains strictly permissive (`MIT`,
  `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Unlicense`).
- **Fail-closed safety invariant:** Under ADR-002, missing weights, inference
  errors, or timeouts in `Enforce` mode escalate to `ReviewPause` rather than
  silently allowing dispatch.
- **Zero-PII telemetry:** Phase 2B Shadow Mode logs only numeric risk scores,
  verdict enums, and latency marks—never typed text, screen pixels, or app
  content.

## Implementation plan

- **WP-0.1 (this increment):** Freeze ADR-001..003 in `docs/rfcs/`, wire
  `license-direction` (`FF-1`) into `bin/ci --quick` synced with
  `license-check.yml`, and add isolated `--strict --include-dev` negative unit
  tests in `scripts/ci/tests/test_license_direction.py`.
- **WP-0.2 .. WP-0.4:** Telemetry marks (`t0..t7`) + zero-PII gate (`FF-3`),
  contract/ABI regression gate (`FF-2`), and baseline benchmark measurements.
- **Phases 1 -> 2A -> 2B -> 3:** Execute incrementally under the locked
  constraints of ADR-001, ADR-002, and ADR-003.

## Test and acceptance plan

- `python3 scripts/check-license-direction.py --include-dev` exits `0` and
  covers all 14 crates in `libs/cua-driver/rust/crates/*` as `MIT`.
- `python3 -m unittest discover -s scripts/ci/tests -q` exits `0`, including
  negative tests in `test_license_direction.py` verifying `--strict --include-dev`
  blocks `FSL-1.1-MIT`, `AGPL-3.0-only`, dev-dependency violations, and
  undeclared crate licenses.
- `python3 bin/ci --verify-sync` exits `0` confirming `license-direction`
  matches `.github/workflows/license-check.yml`.

## Unresolved questions

- Code-signing identity verification policy for multi-app `app_group` grants
  (carried forward from `#9645`).
- Empirical CPU/RAM/battery footprint envelope on 8 GB RAM hosts (to be
  measured in WP-0.4 and Phase 3).
- Real-world client support matrix for MCP `2026-07-28` `subscriptions/listen`
  versus `2025-06-18` `resources/subscribe` fallback.

## Decision record

Locked on 2026-12-30 ahead of Phase 0 (`WP-0.1`) execution:

- **ADR-001:** Accepted (`MIT` core + `ipc::lanes` + MIT wire shim + optional
  out-of-process sidecar for `FSL-1.1-MIT` hardware codecs).
- **ADR-002:** Accepted (Phase 2A deterministic Rust gate + HUD-aware
  `ReviewPause`; Phase 2B `CUA-S1` ONNX Shadow-to-Block promotion gate).
- **ADR-003:** Accepted (Windows/Linux `Ctrl+Alt+X`, macOS `Cmd+Option+X`,
  remappable; minimal built-in privacy masking denylist for opt-in
  `full_desktop`).
