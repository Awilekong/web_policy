"""基础 Policy 接口定义。

这个文件来自 OpenPI 项目：
https://github.com/physical-intelligence/openpi
位置: packages/openpi-client/src/openpi_client/base_policy.py

保持与 OpenPI 完全一致，确保兼容性。
"""

import abc
from typing import Dict


class BasePolicy(abc.ABC):
    @abc.abstractmethod
    def infer(self, obs: Dict) -> Dict:
        """Infer actions from observations."""

    def reset(self) -> None:
        """Reset the policy to its initial state."""
        pass
