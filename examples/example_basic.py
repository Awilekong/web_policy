"""基础使用示例：实现一个简单的 policy 并部署为 WebSocket 服务。

注意：本项目已将 OpenPI 核心代码复制到本地，可以独立使用。
"""
import numpy as np
import sys
import os

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from web_policy import BasePolicy, WebSocketPolicyServer


class DummyRobotPolicy(BasePolicy):
    """一个简单的示例 policy，返回随机动作。"""
    
    def __init__(self, action_dim: int = 7):
        self.action_dim = action_dim
        self.step_count = 0
        print(f"✅ DummyRobotPolicy 已初始化 (action_dim={action_dim})")
    
    def infer(self, obs: dict) -> dict:
        """
        根据观测推理动作。
        
        Args:
            obs: 观测数据，例如 {"images": [...], "state": [...]}
            
        Returns:
            包含动作的字典
        """
        self.step_count += 1
        
        # 这里实现你的推理逻辑
        # 为了演示，我们返回随机动作
        actions = np.random.randn(self.action_dim).astype(np.float32)
        
        # 从观测中获取状态（如果有）
        state = obs.get("state", None)
        
        return {
            "actions": actions,
            "state": state,
            "step": self.step_count,
        }
    
    def reset(self) -> None:
        """重置 policy 状态。"""
        self.step_count = 0
        print("🔄 Policy 已重置")
    
    @property
    def metadata(self) -> dict:
        """返回 policy 元数据。"""
        return {
            "model": "DummyRobotPolicy",
            "version": "1.0",
            "action_dim": self.action_dim,
            "description": "一个简单的示例 policy",
        }


def main():
    print("=" * 60)
    print("基础使用示例：部署一个简单的 policy 为 WebSocket 服务")
    print("（核心代码来自 OpenPI，已复制到本地）")
    print("=" * 60)
    
    # 创建 policy
    policy = DummyRobotPolicy(action_dim=7)
    
    # 创建并启动服务器
    server = WebSocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=8000,
    )
    
    print("\n💡 提示：")
    print("   - 服务器已启动在 http://0.0.0.0:8000")
    print("   - 健康检查: curl http://localhost:8000/healthz")
    print("   - 按 Ctrl+C 停止服务器\n")
    
    server.serve_forever()


if __name__ == "__main__":
    main()
