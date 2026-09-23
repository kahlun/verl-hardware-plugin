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
"""Intel XPU platform implementation (Arc Pro / Data Center GPU Max)."""

import logging
from contextlib import contextmanager
from types import ModuleType
from typing import Any, Optional

import torch

from verl.plugin.platform.platform_base import PlatformBase
from verl.plugin.platform.platform_manager import PlatformRegistry

logger = logging.getLogger(__name__)


@PlatformRegistry.register(platform="intel")
class PlatformXPU(PlatformBase):
    """Platform backend for Intel XPU (Arc Pro B-Series / Data Center GPU Max).

    Tested on Intel Arc Pro B60 (Battlemage, 24 GB VRAM) with driver 26.09.

    Known limitations (tracked upstream):
    - IPC not supported: XPU uses SYCL IPC handles; the CUDA 8-element tuple
      format would corrupt data. CPU shared memory fallback is used instead.
      Upstream: https://github.com/intel/torch-xpu-ops/issues/1678
    - oneCCL/XCCL does not implement ReduceOp.AVG for all_reduce/reduce_scatter
      (see is_reduce_avg_supported() below).
    """

    # ------------------------------------------------------------------
    # Core device management
    # ------------------------------------------------------------------

    @property
    def device_name(self) -> str:
        return "xpu"

    @property
    def device_module(self) -> ModuleType:
        return torch.xpu

    def is_available(self, use_smi_check=False) -> bool:
        try:
            return hasattr(torch, "xpu") and torch.xpu.is_available()
        except Exception:
            return False

    def current_device(self) -> int:
        return torch.xpu.current_device()

    def device_count(self) -> int:
        return torch.xpu.device_count()

    def set_device(self, device_index: int) -> None:
        torch.xpu.set_device(device_index)

    def synchronize(self, device_index: Optional[int] = None) -> None:
        torch.xpu.synchronize(device_index)

    # ------------------------------------------------------------------
    # Random number generator
    # ------------------------------------------------------------------

    def manual_seed(self, seed: int) -> None:
        torch.xpu.manual_seed(seed)

    def manual_seed_all(self, seed: int) -> None:
        torch.xpu.manual_seed_all(seed)

    # ------------------------------------------------------------------
    # Memory management
    # ------------------------------------------------------------------

    def set_allocator_settings(self, settings: str) -> None:
        # XPU does not expose _set_allocator_settings; no-op.
        logger.debug("XPU does not support allocator settings, ignoring: %s", settings)

    def empty_cache(self) -> None:
        torch.xpu.empty_cache()

    # ------------------------------------------------------------------
    # Device properties
    # ------------------------------------------------------------------

    def get_device_capability(self, device_index: int = 0) -> tuple[Optional[int], Optional[int]]:
        # XPU has no CUDA-style compute capability; return (None, None).
        return (None, None)

    # ------------------------------------------------------------------
    # Distributed communication
    # ------------------------------------------------------------------

    def communication_backend_name(self) -> str:
        return "xccl"

    def visible_devices_envvar(self) -> str:
        # ZE_AFFINITY_MASK accepts bare device indices (0,1,2,...).
        # ONEAPI_DEVICE_SELECTOR needs "level_zero:N" prefix — avoid for device-restriction.
        return "ZE_AFFINITY_MASK"

    @property
    def vendor_name(self) -> str:
        return "intel"

    def ray_resource_name(self) -> str:
        # Ray's IntelGPUAccelerator registers XPU under the "GPU" resource name.
        return "GPU"

    def ray_resource_options(self, num_gpus: float) -> dict[str, Any]:
        return {"num_gpus": num_gpus}

    def ray_noset_envvars(self) -> list[str]:
        return ["RAY_EXPERIMENTAL_NOSET_ONEAPI_DEVICE_SELECTOR"]

    def rollout_env_vars(self) -> dict[str, str]:
        # vLLM on XPU: do not noset CUDA_VISIBLE_DEVICES (not applicable),
        # but disable NCCL NVLS which is CUDA-only.
        return {"NCCL_NVLS_ENABLE": "0"}

    def is_ipc_supported(self) -> bool:
        # XPU IPC (SYCL IPC handles) not yet supported in verl weight sync path.
        # Upstream: https://github.com/intel/torch-xpu-ops/issues/1678
        return False

    def get_collective_module(self):
        # XPU weight sync uses the CPU shared-memory path (IPC=False), not the
        # cupy NCCL communicator path.  Return None so callers fall back cleanly.
        return None

    def apply_model_patches(self, model_type: str) -> None:
        # No model-layer patches needed for XPU currently.
        pass

    # ------------------------------------------------------------------
    # Collective communication quirks
    # ------------------------------------------------------------------

    def is_reduce_avg_supported(self) -> bool:
        # XCCL (oneCCL) does not implement ReduceOp.AVG for all_reduce/reduce_scatter.
        # verl core falls back to SUM + manual divide (all_reduce) and calls
        # model.set_force_sum_reduction_for_comms(True) for FSDP2 when this is False.
        return False

    # ------------------------------------------------------------------
    # Attention kernels
    # ------------------------------------------------------------------

    def attention_utils_module(self) -> Optional[str]:
        # No dedicated flash-attn-equivalent package for XPU yet (Intel's
        # SYCL-TLA flash-attention kernel hasn't landed as an importable module
        # with this interface). Reuse NPU's pure-PyTorch
        # index_first_axis/pad_input/rearrange/unpad_input (a direct copy of
        # flash-attn's own bert_padding.py) rather than attention_utils.py's
        # generic _fallback_* implementations: this is the same code path
        # validated end-to-end (GRPO/PPO/SFT) on real Intel Arc Pro B-series
        # hardware. Revisit once a SYCL-TLA-backed module exposing that same
        # four-function interface ships.
        return "verl.utils.npu_flash_attn_utils"

    # ------------------------------------------------------------------
    # Profiling helpers
    # ------------------------------------------------------------------

    @contextmanager
    def nvtx_range(self, msg: str):
        # XPU does not have an NVTX equivalent; no-op.
        yield

    def profiler_start(self) -> None:
        pass

    def profiler_stop(self) -> None:
        pass

    def profiler_markers(self):
        from . import itt_profile

        return (
            itt_profile.mark_start_range,
            itt_profile.mark_end_range,
            itt_profile.mark_annotate,
            itt_profile.marked_timer,
        )

    def dist_profiler_cls(self, tool: str):
        if tool != "vtune":
            return None
        from .itt_profile import VtuneProfiler

        return VtuneProfiler

    # ------------------------------------------------------------------
    # Low-level runtime API
    # ------------------------------------------------------------------

    def cudart(self) -> Any:
        return None
