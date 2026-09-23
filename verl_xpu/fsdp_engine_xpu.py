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
"""XPU engine registration for veRL EngineRegistry.

Imported by ``verl_xpu/__init__.py``, so ``VERL_USE_EXTERNAL_MODULES=verl_xpu``
registers these classes automatically. EngineRegistry.get_engine_cls() looks
up ``device`` alone when no vendor was given at registration time (see
verl/workers/engine/base.py), so no verl-core changes are needed for this
lookup to succeed.
"""

from verl.workers.engine import EngineRegistry
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead, FSDPEngineWithValueHead


@EngineRegistry.register(model_type="language_model", backend=["fsdp", "fsdp2"], device="xpu")
class FSDPEngineWithLMHeadXPU(FSDPEngineWithLMHead):
    """FSDP language-model engine for Intel XPU.  Pure PyTorch — no XPU-specific overrides needed."""


@EngineRegistry.register(model_type="value_model", backend=["fsdp", "fsdp2"], device="xpu")
class FSDPEngineWithValueHeadXPU(FSDPEngineWithValueHead):
    """FSDP value-model engine for Intel XPU.  Pure PyTorch — no XPU-specific overrides needed."""
