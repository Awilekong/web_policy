"""
Web Policy - 独立的 WebSocket Policy 服务器
==========================================

这是一个独立的 Python 包，用于通过 WebSocket 提供机器人 Policy 的远程推理服务。

核心代码来自 OpenPI 项目（已复制到本地）：
- BasePolicy: Policy 的基础接口
- WebsocketPolicyServer: WebSocket 服务器实现
- msgpack_numpy: NumPy 数组的序列化支持

我们的扩展：
- PolicyWrapper: 用于适配现有 policy 的包装器

快速开始:
---------

1. 实现你的 Policy:

```python
from web_policy import BasePolicy

class MyPolicy(BasePolicy):
    def infer(self, obs):
        # 你的推理逻辑
        actions = self.model(obs)
        return {"actions": actions, "state": obs["state"]}
```

2. 启动服务器:

```python
from web_policy import WebSocketPolicyServer

policy = MyPolicy()
server = WebSocketPolicyServer(policy, host="0.0.0.0", port=8000)
server.serve_forever()
```

3. 如果你已有一个 policy 对象但它没有继承 BasePolicy，使用 PolicyWrapper:

```python
from web_policy import PolicyWrapper, WebSocketPolicyServer

# 假设 my_trained_policy 有一个 predict() 方法
wrapped_policy = PolicyWrapper(
    policy=my_trained_policy,
    infer_method="predict",  # 指定推理方法名
    metadata={"model": "my_model_v1"}
)

server = WebSocketPolicyServer(wrapped_policy, port=8000)
server.serve_forever()
```
"""

# 核心类（来自 OpenPI，已复制到本地）
from .base_policy import BasePolicy
from .websocket_server import WebsocketPolicyServer
from .websocket_client import WebsocketClientPolicy

# 为了保持兼容性，同时提供两种命名
WebSocketPolicyServer = WebsocketPolicyServer
WebSocketClientPolicy = WebsocketClientPolicy

# 我们的扩展
from .policy_wrapper import PolicyWrapper
from .policy_recorder import PolicyRecorder

__all__ = [
    "BasePolicy", 
    "WebSocketPolicyServer", "WebsocketPolicyServer",
    "WebSocketClientPolicy", "WebsocketClientPolicy",
    "PolicyWrapper", 
    "PolicyRecorder"
]
__version__ = "1.0.0"
