# Web Policy

一个独立的 Python 包，用于通过 WebSocket 提供机器人 Policy 的远程推理服务。

**核心代码来自 OpenPI 项目**（已复制到本地，可独立使用）

## ✨ 特性

- 🔥 **经过验证**: 核心代码来自 OpenPI 项目，稳定可靠
- 🚀 **独立部署**: 不依赖 OpenPI 完整安装
- 🔌 **即插即用**: 支持任何机器人 policy
- 📦 **灵活适配**: PolicyWrapper 轻松包装现有 policy
- 🎯 **高性能**: 基于异步 WebSocket
- 📊 **完整客户端**: 包含同步和异步客户端实现

## 📦 安装

```bash
# 进入项目目录
cd /path/to/web_policy

# 以开发模式安装
pip install -e .

# 或者只安装依赖
pip install -r requirements.txt
```

## 🚀 30秒快速开始

### 1. 启动服务器

```python
from web_policy import BasePolicy, WebSocketPolicyServer
import numpy as np

class MyPolicy(BasePolicy):
    def infer(self, obs):
        # 你的推理逻辑
        actions = np.random.randn(7)
        return {"actions": actions}

policy = MyPolicy()
server = WebSocketPolicyServer(policy, port=8000)
server.serve_forever()
```

或者直接运行示例：
```bash
python examples/example_basic.py
```

### 2. 使用客户端查询

```python
from web_policy import WebSocketClientPolicy
import numpy as np

# 创建客户端（自动连接）
client = WebSocketClientPolicy(host="localhost", port=8000)

# 发送观测，获取动作
obs = {
    "images": np.random.rand(3, 224, 224).astype(np.float32),
    "state": np.random.rand(14).astype(np.float32),
}

result = client.infer(obs)
print(f"动作: {result['actions']}")
print(f"耗时: {result['server_timing']['infer_ms']:.2f} ms")
```

或者运行客户端示例：
```bash
# 终端 1
python examples/example_basic.py

# 终端 2
python examples/example_client.py
```

## 📖 核心 API

### BasePolicy - 所有 Policy 的基类

```python
from web_policy import BasePolicy

class MyPolicy(BasePolicy):
    def infer(self, obs: dict) -> dict:
        """推理方法，必须实现"""
        return {"actions": your_actions}
    
    def reset(self) -> None:
        """重置 policy（可选）"""
        pass
    
    @property
    def metadata(self) -> dict:
        """返回元数据（可选）"""
        return {"model": "my_policy"}
```

### WebSocketPolicyServer - WebSocket 服务器

```python
from web_policy import WebSocketPolicyServer

server = WebSocketPolicyServer(
    policy=policy,          # BasePolicy 实例
    host="0.0.0.0",        # 监听地址
    port=8000,              # 监听端口
)
server.serve_forever()
```

**特性**:
- 异步 WebSocket 实现
- 自动序列化 NumPy 数组
- 健康检查: `curl http://localhost:8000/healthz`
- 性能时间统计

### WebSocketClientPolicy - 同步客户端

```python
from web_policy import WebSocketClientPolicy

client = WebSocketClientPolicy(
    host="localhost",
    port=8000,
)

# 获取服务器信息
metadata = client.get_server_metadata()

# 推理
result = client.infer(obs)
```

**特性**:
- 自动连接和等待服务器
- 同步接口，易于使用
- 完全兼容 OpenPI

### PolicyWrapper - 包装现有 Policy

如果你的 policy 没有继承 `BasePolicy`：

```python
from web_policy import PolicyWrapper, WebSocketPolicyServer

# 假设你有一个 policy 对象，推理方法叫 predict()
wrapped = PolicyWrapper(
    policy=my_policy,
    infer_method="predict",              # 指定推理方法名
    input_transform=preprocess_fn,       # 可选：输入预处理
    output_transform=postprocess_fn,     # 可选：输出后处理
    metadata={"model": "v1.0"},         # 可选：元数据
)

server = WebSocketPolicyServer(wrapped, port=8000)
server.serve_forever()
```

### PolicyRecorder - 记录 Policy 行为

用于调试和分析：

```python
from web_policy import PolicyRecorder, WebSocketPolicyServer

# 包装 policy 以记录所有输入输出
recorder = PolicyRecorder(
    policy=policy,
    record_dir="policy_records",
)

server = WebSocketPolicyServer(recorder, port=8000)
server.serve_forever()

# 记录保存为: policy_records/step_000000.npz, step_000001.npz, ...
```

## 📁 项目结构

```
web_policy/
├── README.md                    # 本文件
├── requirements.txt             # 依赖列表
├── setup.py                     # 安装配置
│
├── src/web_policy/              # 核心代码
│   ├── __init__.py              # 包入口
│   ├── base_policy.py           # BasePolicy 接口 (OpenPI)
│   ├── websocket_server.py      # WebSocket 服务器 (OpenPI)
│   ├── websocket_client.py      # WebSocket 客户端 (OpenPI)
│   ├── msgpack_numpy.py         # NumPy 序列化 (OpenPI)
│   ├── policy_wrapper.py        # PolicyWrapper 实现
│   └── policy_recorder.py       # PolicyRecorder 实现
│
├── examples/                    # 示例代码
│   ├── example_basic.py         # 基础服务器示例
│   ├── example_client.py        # 客户端示例 (推荐)
│   ├── example_client_simple.py # 简单客户端示例
│   ├── example_wrapper.py       # PolicyWrapper 示例
│   ├── example_recorder.py      # PolicyRecorder 示例
│   └── example_openpi.py        # OpenPI 集成示例
│
└── tests/                       # 测试代码
    ├── test_functionality.py    # 功能测试
    ├── test_server.py           # 服务器测试
    └── verify_structure.py      # 结构验证
```

## 🔍 完整示例

### 服务器端

查看 `examples/` 目录：

```bash
# 基础使用
python examples/example_basic.py

# 使用 PolicyWrapper 包装现有 policy
python examples/example_wrapper.py

# 记录 policy 行为用于调试
python examples/example_recorder.py

# OpenPI policy 集成
python examples/example_openpi.py
```

### 客户端

```bash
# 运行服务器（终端 1）
python examples/example_basic.py

# 运行客户端（终端 2）
python examples/example_client.py          # 完整示例
# 或
python examples/example_client_simple.py   # 简单示例
```

## 💡 使用场景

### ✅ 适合使用 web_policy

- 需要独立部署，不依赖 OpenPI 完整安装
- 使用自己训练的 policy（非 OpenPI）
- 需要灵活的 policy 适配（PolicyWrapper）
- 需要记录和调试 policy 行为
- 需要简单的 Python API

### ⚡ 与 OpenPI 的关系

- **核心代码来源**: BasePolicy, WebSocketServer, WebSocketClient, msgpack_numpy 直接来自 OpenPI
- **完全兼容**: 与 OpenPI 客户端/服务端完全兼容
- **独立部署**: 已复制必要代码，不需要安装 OpenPI
- **扩展功能**: 额外提供 PolicyWrapper 和 PolicyRecorder

## 🧪 测试

```bash
# 验证项目结构
python tests/verify_structure.py

# 运行功能测试
python tests/test_functionality.py

# 测试服务器
python tests/test_server.py
```

## 📊 数据格式

### 发送的观测数据 (obs)

```python
obs = {
    "images": np.ndarray,      # 图像，shape: (C, H, W) 或 (H, W, C)
    "state": np.ndarray,       # 状态，shape: (state_dim,)
    "prompt": str,             # 可选：任务描述
    # ... 其他自定义字段
}
```

### 接收的动作数据 (result)

```python
result = {
    "actions": np.ndarray,     # 动作，shape: (action_dim,)
    "state": np.ndarray,       # 可选：状态数据
    "server_timing": {
        "infer_ms": float,     # 推理耗时（毫秒）
        "prev_total_ms": float # 上次总耗时（毫秒）
    },
    # ... policy 的其他输出
}
```

## 🆘 常见问题

### Q: 需要安装 OpenPI 吗？
A: **不需要**。web_policy 已包含所有必要代码，可独立使用。

### Q: 能用 OpenPI 的客户端连接吗？
A: **可以**。web_policy 使用 OpenPI 的核心实现，完全兼容。

### Q: 如何包装已有的 policy？
A: 使用 `PolicyWrapper`:
```python
wrapped = PolicyWrapper(my_policy, infer_method="predict")
```

### Q: 如何调试 policy 行为？
A: 使用 `PolicyRecorder` 包装你的 policy，会自动保存所有输入输出。

### Q: 客户端如何连接服务器？
A: 使用 `WebSocketClientPolicy`:
```python
client = WebSocketClientPolicy(host="localhost", port=8000)
result = client.infer(obs)
```

### Q: 支持多客户端并发吗？
A: 支持！WebSocket 服务器支持多个客户端同时连接。

## 📝 代码统计

- **核心代码**: ~587 行
  - OpenPI 核心: ~350 行（已复制）
  - PolicyWrapper: ~120 行
  - PolicyRecorder: ~145 行
- **示例代码**: 7 个完整示例
- **测试代码**: 3 个测试文件

## 📄 许可证

MIT License

---

**快速开始**: 
```bash
# 安装
pip install -e .

# 服务器
python examples/example_basic.py

# 客户端（新终端）
python examples/example_client.py
```

🚀 **立即体验远程 Policy 推理！**
