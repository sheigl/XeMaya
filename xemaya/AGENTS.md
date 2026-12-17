<!--
SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# XeMaya: notes for coding agents

Read this, then `PLAN.md` and `STATUS.md` (same folder). The repository's root `AGENTS.md` is XeStrata's and still
governs code conventions (hardware independence, no vendor-string decisions, licences, SPDX headers), except where this
file overrides it.

## Production safety (non-negotiable)

The development host also serves a production model on the B70 + B65 through Strata 0.2.12, and other work depends
on it. The host's names, folders, units and tools are in `LOCAL.md` (git ignores it; the root `AGENTS.md` says what
goes there); the placeholders below (`<work>`, `<production>`, `<lease>`, `<models>`) are its entries.

- Never stop, restart or reconfigure production services, profiles, binaries or model files
  (`<production>/...`). Read them only.
- Never run GPU work outside the lease (`<lease>/gpulease.py`) and preflight
  (`<production>/preflight.sh`). Never edit those tools. While production holds the whole-host lease,
  only the owners its partition table names may claim a card. XeMaya has no owner there: GPU tests wait for the
  owner's approval.
- Earlier DeepSeek tests on this host caused two host OOMs that killed production services. Run every build and test
  under `systemd-run --user --scope -p MemoryMax=... -p MemorySwapMax=0 nice -n 19 ionice -c3`, with `ninja -j4`.
- No changes to the host's networking, containers, firewall or other services.
- **Host stability (2026-11-09 incident, STATUS.md):** the B60 sits behind the chipset with both NICs; sustained
  streaming to it made the NIC time out and the host lose its network. Do not use the B60 for XeMaya unless the owner
  says so (`--layer-split auto` now leaves it out). Run every GPU job under `tools/xemaya/safety_guard.sh`. Never
  SIGKILL an engine in the middle of GPU work (QUIT, Ctrl-C, SIGTERM and wait). Check `journalctl -k` for
  `NETDEV WATCHDOG` and `xe ... Engine reset` after any GPU run, and stop at the first one. Think through PCIe, disk,
  memory and network load before a long run, and keep long-context runs short and few.
- Nothing is pushed to anyone else's repository. Pushing to `Jumbomuffin777/XeMaya` is allowed.

## Where things are

| What | Where |
|---|---|
| Repo (branch `xemaya/main`, pushes to `origin main`) | `<work>/xemaya/xemaya` (wrapper `<work>/xemaya`) |
| Remotes | `origin` = sheigl/XeMaya (fork, pushes here), `upstream` = Jumbomuffin777/XeMaya |
| Wrapper repo | sheigl/xemaya-workspace (separate git repo for the base folder; this clone is its own repo) |
| Maya reference | `<work>/ref/project-maya` |
| llama.cpp reference graphs (read only) | `<maya-upstream>/llama.cpp-master-20261029/src/models/{deepseek41,deepseek4,glm5-next}.cpp` |
| Build and deploy | only `<work>/xemaya/build.sh`; build output `<work>/xemaya/xemaya/build-release/`, deploy `<work>/xemaya/current/` |
| Python venv for serve tests | `<work>/xemaya/current/.venv` |
| Logs | `<work>/xemaya/xemaya/build-release/*.log`, `<work>/xemaya/BUILD_INFO-build-release` |
| Models | `<models>/ISTA-DASLab/` (DeepSeek, Qwen), `<models>/peasantsmith/GLM-5.3-Flash-Maya-GGUF/` (GLM) |
| Prior Intel work and its lessons | `<maya-upstream>/README.md`, `native-port/AUDIT.md` |

Access to the development host and where `gh` is authenticated: `LOCAL.md`.

## Strict build and deploy rules

- **Build and deploy only with `<work>/xemaya/build.sh`** (the wrapper). Never create or use other build folders
  (`build-*`, `build-icpx`, `build-engine`, `build-xe`) or copy binaries into a deploy folder by hand.
- **The clone `<work>/xemaya/xemaya` is always clean.** Keep it on `main` with no uncommitted or untracked changes
  when building; commit work before running the script.
- **`<work>/xemaya/current` is the production runtime folder** used by llama-swap and the launchers. Never edit it or
  deploy to it from a dev branch or another clone; `build.sh` refuses that.
- **Dev branches use path overrides, not new default folders:**
  `XEMAYA_DIR=<dev clone> XEMAYA_BUILD_DIR=<dev build dir> XEMAYA_DEPLOY_DIR=<dev deploy dir> <work>/xemaya/build.sh`.

## Build and test

Build and deploy only through `<work>/xemaya/build.sh` (see the strict rules above). It runs `tools/xemaya/release.sh`
from the commit, the host tests and the CPU-device parity tests; its logs are in `<work>/xemaya/xemaya/build-release/`.

Kernel parity tests without a GPU: `<work>/xemaya/current/xemaya.sh selftest --cpu`. The selector hides every GPU
from SYCL, so nothing touches the leased cards. Tests that register host memory for device copies
(`elementwise_parity`) need Level Zero and run only on a GPU.

Serve tests: `<work>/xemaya/current/.venv/bin/python -m pytest -q -p no:cacheprovider serve` (930 passed, 23 skipped
after the ports).
Porting an upstream serve commit: `python3 <work>/conf.py show <commit>` prints its conflict hunks,
`resolve <spec.json>` applies per-hunk choices (`ours`, `theirs`, `both`, or `{"text": ...}`), and `finish <commit>
[tests]` runs the commit's tests plus the listed ones and commits only if they pass.

GPU windows (owner-approved, production stopped by the owner): `tools/xemaya/gpu_window.sh` under
`gpulease.py run --holder xemaya-dev` (STATUS.md has the command); it compares against a reference made beforehand on
the CPU with `tools/xemaya/ref_cpu.sh` (llama.cpp v0.8.0 built CPU-only in `<work>/ref/llama.cpp-v0.8.0`)
through `tools/xemaya/compare_ref.py`. `iq_parity` reads its fixtures from `<work>/iq_fixture`
(`tools/iq_fixture.py`); on the CPU device it takes ~35 minutes.

GLM serving pieces: the tokenizer folder `<work>/serve-glm/tok/tokenizer` (from
`tools/strata_tokenizer.py`), the window prompts in `<work>/prompts` (`tools/xemaya/make_prompts.py`).
`XEMAYA_MLA_ATTN=tiled` selects the tiled DSA attention; `XEMAYA_PROMPT_CHECKPOINT=0` turns the prompt-end
checkpoint off. `tools/xemaya/engine_serve.py` drives a loaded engine with many requests (one load per window phase).

Model headers without downloading: `tools/xemaya/gguf_inspect.py hf:OWNER/REPO/PATH.gguf`.
Model shape as the engine reads it: the `model_spec_test` binary from the run's build directory.

## Conventions

- XeMaya commit messages are in English. Commit one logical change at a time, and say in the message what was checked.
- New XeMaya files carry the SPDX header of the root `AGENTS.md` with the holder `2026 Jumbomuffin777 and the XeMaya
  contributors` (earlier files say `2026 the XeMaya contributors`) under the LGPL, version 3 or later. Code
  transcribed from llama.cpp names the commit and its MIT licence.
- Mark anything not run on real hardware `unverified` in STATUS.md. Never report a measurement that was not taken.
- Keep STATUS.md current before ending a session.
