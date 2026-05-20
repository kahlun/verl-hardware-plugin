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
"""Intel XPU hardware plugin for veRL.

Registers PlatformXPU with veRL's PlatformRegistry on import.
Usage:
    VERL_USE_EXTERNAL_MODULES=verl_xpu python3 -m verl.trainer.main_ppo ...
"""

from .platform_xpu import PlatformXPU  # noqa: F401 — triggers @register on import

__all__ = ["PlatformXPU"]
