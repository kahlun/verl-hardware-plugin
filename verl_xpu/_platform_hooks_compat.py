# Copyright 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Backport shim for the PlatformBase hooks proposed in verl-project/verl#7917.

PlatformXPU implements is_reduce_avg_supported() / attention_utils_module() /
profiler_markers() / dist_profiler_cls() (see platform_xpu.py), but against an
unpatched verl core nothing ever calls them -- those call sites only exist as
part of #7917. This module teaches verl core to ask the active platform for
each of the four, without editing verl core itself. Nothing here is
XPU-specific: it dispatches through get_platform(), so any plugin platform
benefits, not just this one.

Each patch is feature-detected against PlatformBase itself: once #7917 (or an
equivalent) lands upstream and PlatformBase grows the real hook, that hook's
patch function becomes a no-op automatically and verl core's own native
wiring takes over -- so this module doesn't need to be removed the day the
PR merges, and never double-patches.

Safe only because verl_xpu is guaranteed to be imported before any of the
verl modules patched below (verl.utils.attention_utils, verl.utils.profiler,
verl.utils.fsdp_utils, verl.utils.profiler.profile) are themselves imported
by anything else. That ordering already holds today: verl/__init__.py loads
VERL_USE_EXTERNAL_MODULES synchronously, near the top of the module, before
the training entrypoint imports any trainer/worker/profiler code -- the same
guarantee __init__.py already relies on for get_device_name() caching.
"""

import logging

from verl.plugin.platform.platform_base import PlatformBase

logger = logging.getLogger(__name__)


def _hook_missing(name: str) -> bool:
    """True if running against a verl core that doesn't yet define this PlatformBase hook."""
    return not hasattr(PlatformBase, name)


def _patch_attention_utils_module() -> None:
    if not _hook_missing("attention_utils_module"):
        return

    import importlib

    import verl.utils.attention_utils as au
    from verl.plugin.platform import get_platform
    from verl.utils.device import is_torch_npu_available

    _orig_get_attention_functions = au._get_attention_functions

    def _patched_get_attention_functions():
        # NPU keeps priority over any plugin, matching verl core's own precedence.
        if not is_torch_npu_available(check_device=False):
            plugin_module = get_platform().attention_utils_module()
            if plugin_module is not None:
                mod = importlib.import_module(plugin_module)
                funcs = (mod.index_first_axis, mod.pad_input, mod.rearrange, mod.unpad_input)
                au._index_first_axis, au._pad_input, au._rearrange, au._unpad_input = funcs
                return funcs
        return _orig_get_attention_functions()

    # index_first_axis/pad_input/rearrange/unpad_input (attention_utils.py's public wrappers)
    # call _get_attention_functions() by module-global name lookup on every invocation, so
    # rebinding this one name here is enough -- no need to touch the public wrappers, and it
    # works even for callers who already did `from verl.utils.attention_utils import pad_input`.
    au._get_attention_functions = _patched_get_attention_functions
    logger.debug("verl_xpu: backported attention_utils_module dispatch (verl core lacks it natively)")


def _patch_profiler_markers() -> None:
    if not _hook_missing("profiler_markers"):
        return

    import verl.utils.profiler as profiler_pkg
    from verl.plugin.platform import get_platform

    markers = get_platform().profiler_markers()
    if markers is None:
        return
    mark_start_range, mark_end_range, mark_annotate, marked_timer = markers
    # Mainline (pre-#7917) binds these names eagerly at import time -- there is no lazy
    # resolution to patch. Rebinding the module attributes here works only because this
    # runs before verl.utils.profiler (and verl.utils.debug, which re-exports it via
    # `from ..profiler import *`) is imported by anything else in the process.
    profiler_pkg.mark_start_range = mark_start_range
    profiler_pkg.mark_end_range = mark_end_range
    profiler_pkg.mark_annotate = mark_annotate
    profiler_pkg.marked_timer = marked_timer
    logger.debug("verl_xpu: backported profiler_markers dispatch (verl core lacks it natively)")


def _patch_reduce_avg() -> None:
    if not _hook_missing("is_reduce_avg_supported"):
        return

    import torch.distributed as dist

    import verl.utils.fsdp_utils as fsdp_utils
    from verl.plugin.platform import get_platform

    _orig_apply_fsdp2 = fsdp_utils.apply_fsdp2

    def _patched_apply_fsdp2(model, fsdp_kwargs, config):
        _orig_apply_fsdp2(model, fsdp_kwargs, config)
        platform = get_platform()
        if platform.is_reduce_avg_supported():
            return
        from torch.distributed.fsdp import FSDPModule

        if not hasattr(model, "set_force_sum_reduction_for_comms"):
            raise RuntimeError(
                f"FSDP2 on device {platform.device_name!r} requires PyTorch's "
                "set_force_sum_reduction_for_comms() (added in torch 2.8) to avoid unsupported "
                "ReduceOp.AVG reduce_scatter operations on this platform's collective backend."
            )
        # Each fully_shard()'d module (every wrapped layer, plus the root) has independent
        # FSDP state; the flag must be set on each one, not just the root.
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.set_force_sum_reduction_for_comms(True)
        model.set_force_sum_reduction_for_comms(True)

    fsdp_utils.apply_fsdp2 = _patched_apply_fsdp2

    _orig_all_reduce = dist.all_reduce

    def _patched_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
        if op == dist.ReduceOp.AVG and not get_platform().is_reduce_avg_supported():
            if async_op:
                # The caller must call handle.wait() before reading tensor; dividing here,
                # before the collective has actually completed, would silently corrupt the
                # result. Refuse rather than pretend to support this combination.
                raise NotImplementedError(
                    "all_reduce(op=AVG, async_op=True) is not backported on a platform without "
                    "native ReduceOp.AVG support"
                )
            handle = _orig_all_reduce(tensor, op=dist.ReduceOp.SUM, group=group, async_op=False)
            tensor /= dist.get_world_size(group=group)
            return handle
        return _orig_all_reduce(tensor, op=op, group=group, async_op=async_op)

    dist.all_reduce = _patched_all_reduce
    logger.debug("verl_xpu: backported reduce-avg fallback (verl core lacks is_reduce_avg_supported natively)")


def _patch_dist_profiler_cls() -> None:
    if not _hook_missing("dist_profiler_cls"):
        return

    from verl.plugin.platform import get_platform
    from verl.utils.profiler.profile import DistProfiler, _NoOpProfiler

    _orig_init = DistProfiler.__init__

    def _patched_init(self, *args, **kwargs):
        _orig_init(self, *args, **kwargs)
        # Nothing destructive happens inside the original __init__ -- config/tool_config/
        # rank are all still on self -- so fixing up self._impl after the fact is safe here.
        # (The equivalent gates inside the vLLM/SGLang/TRT-LLM rollout servers are NOT safe to
        # patch this way: they null out profiler_config in the same method that consumes it,
        # before this constructor ever runs, so a plugin tool name used only for *rollout*
        # profiling still needs those three servers patched directly, or #7917 itself.)
        if isinstance(self._impl, _NoOpProfiler) and self._tool is not None:
            plugin_cls = get_platform().dist_profiler_cls(self._tool)
            if plugin_cls is not None:
                self._impl = plugin_cls(
                    rank=self.rank,
                    config=self.config,
                    tool_config=self.tool_config,
                    save_file_prefix=self.save_file_prefix,
                )

    DistProfiler.__init__ = _patched_init
    logger.debug("verl_xpu: backported dist_profiler_cls dispatch (verl core lacks it natively)")


def apply() -> None:
    """Apply every backport patch whose PlatformBase hook is missing from this verl core.

    Call once, as early as possible -- see the module docstring for why ordering matters.
    """
    _patch_attention_utils_module()
    _patch_profiler_markers()
    _patch_reduce_avg()
    _patch_dist_profiler_cls()
