# verl-hardware-plugin

Intel XPU (Arc Pro B-Series / Data Center GPU Max) hardware plugin for
[verl](https://github.com/verl-project/verl), following the external
hardware-plugin pattern documented in
[`verl/plugin/platform/README.md`](https://github.com/verl-project/verl/blob/main/verl/plugin/platform/README.md):
third-party hardware vendors ship a separate package that registers itself
with verl's `PlatformRegistry` / `EngineRegistry` without modifying verl core.

## What's in here

- `verl_xpu/platform_xpu.py` — `PlatformXPU`, verl's `PlatformBase` implementation
  for Intel XPU (device management, RNG, memory, collectives, Ray resource
  mapping, IPC support flag, vLLM executor-backend override, and the
  capability hooks below).
- `verl_xpu/fsdp_engine_xpu.py` — registers the (device-agnostic) FSDP engine
  classes for XPU with verl's `EngineRegistry`.
- `verl_xpu/itt_profile.py` — Intel VTune (ITT) tracing markers and a
  `DistProfiler` implementation, surfaced via `PlatformXPU.profiler_markers()`
  and `PlatformXPU.dist_profiler_cls()`. Select it with `profiler.tool: vtune`
  in a training config, or it's picked up automatically as the tracing-marker
  backend when no `nvtx` package is installed.

All of this registers on import via `verl_xpu/__init__.py`. verl core never
special-cases "xpu"/"intel" anywhere — every one of the above is reached
through a generic `PlatformBase` hook (see
`verl/plugin/platform/platform_base.py`), so this plugin is the only place
Intel-specific code lives.

## Install

```bash
pip install -e /path/to/verl-hardware-plugin
```

Requires `torch` built with XPU support (`torch.xpu.is_available() == True`)
and a `verl` install new enough to expose the platform/engine registries used
here (`verl.plugin.platform`, `verl.workers.engine.EngineRegistry`).

## Usage

```bash
export VERL_USE_EXTERNAL_MODULES=verl_xpu
python3 -m verl.trainer.main_ppo ...
```

This loads `verl_xpu`, which registers `PlatformXPU` (platform name `intel`,
device name `xpu`) and the XPU FSDP engine classes. verl's platform
auto-detection then picks XPU up automatically — no `VERL_PLATFORM=intel`
override needed, though it works too.

To verify the plugin is wired up:

```bash
python3 -c "
import verl_xpu
from verl.plugin.platform import get_platform
p = get_platform()
print(p.device_name, p.vendor_name)
"
```

## Known limitations

- **IPC not supported.** XPU uses SYCL IPC handles; the CUDA 8-element tuple
  format would corrupt data, so `PlatformXPU.is_ipc_supported()` returns
  `False` and verl falls back to the CPU shared-memory weight-sync path.
  Upstream: https://github.com/intel/torch-xpu-ops/issues/1678
- **FSDP2 + oneCCL:** `ReduceOp.AVG` is not supported by XCCL for
  `all_reduce`/`reduce_scatter`. `PlatformXPU.is_reduce_avg_supported()` returns
  `False`, which makes verl core call `model.set_force_sum_reduction_for_comms(True)`
  for FSDP2 (`verl/utils/fsdp_utils.py`) and use SUM + manual divide instead of
  `ReduceOp.AVG` for plain `all_reduce` averaging (`verl/utils/device.py:all_reduce_avg`).
- **No dedicated flash-attention kernel.** `PlatformXPU.attention_utils_module()`
  returns `"verl.utils.npu_flash_attn_utils"` — XPU has no `flash-attn` wheel,
  so it reuses NPU's pure-PyTorch `index_first_axis`/`pad_input`/`rearrange`/
  `unpad_input` (a direct copy of flash-attn's own `bert_padding.py`), the
  same code path already validated end-to-end (GRPO/PPO/SFT) on real
  hardware. Point this hook at a SYCL-TLA-backed module instead once one
  ships with the same four-function interface.
- **SGLang rollout** (as opposed to vLLM) is not covered by this plugin yet —
  see the separate `feat/sglang-xpu` work.
- Tested on Intel Arc Pro B60 (Battlemage, 24 GB VRAM) with driver 26.09+.

## Engine registration, explained

`fsdp_engine_xpu.py` registers `device="xpu"` with no vendor. verl's
`EngineRegistry.get_engine_cls()` falls back to a plain device-string key
lookup when no vendor-specific `(device, vendor)` registration exists (see
`verl/workers/engine/base.py`), so this is picked up with zero changes to
verl core — the same pattern any new hardware vendor can follow.
