"""OpenPI Policy 集成示例：展示如何集成 OpenPI 训练的 policy。

本示例展示了如何将 web_policy 与 OpenPI 项目集成：
- OpenPI 的 Policy 实现了 BasePolicy 接口
- 可以直接使用 web_policy 的 WebSocketPolicyServer
- 完全兼容

注意：本示例需要安装 OpenPI 项目才能运行。
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from web_policy import WebSocketPolicyServer

def main():
    print("=" * 60)
    print("OpenPI Policy 集成示例")
    print("（web_policy 与 OpenPI 完全兼容）")
    print("=" * 60)
    
    try:
        # 尝试导入 OpenPI
        from openpi.policies import policy_config
        from openpi.training import config
        
        print("\n✅ OpenPI 已安装，正在加载 policy...")
        
        # 加载训练好的 OpenPI policy
        # 这里使用默认的 ALOHA Sim checkpoint
        policy = policy_config.create_trained_policy(
            config.get_config("pi0_aloha_sim"),
            "gs://openpi-assets/checkpoints/pi0_aloha_sim",
            default_prompt="Pick up the object and place it in the bowl"
        )
        
        print(f"✅ Policy 已加载")
        print(f"   元数据: {policy.metadata}")
        
        # OpenPI 的 Policy 类实现了 BasePolicy 接口
        # 可以直接使用 web_policy 的 WebSocketPolicyServer
        # 两者完全兼容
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
        
    except ImportError as e:
        print(f"\n❌ 未找到 OpenPI: {e}")
        print("\n这个示例需要安装 OpenPI。如果你没有安装 OpenPI，可以参考以下代码结构：")
        print("""
# 假设你的 policy 对象是这样的：
from your_project import load_policy

policy = load_policy("path/to/checkpoint")

# 如果 policy 已经实现了 infer(obs) -> dict 接口，直接使用：
from web_policy import WebSocketPolicyServer
server = WebSocketPolicyServer(policy, port=8000)
server.serve_forever()

# 如果 policy 的接口不同，使用 PolicyWrapper：
from web_policy import PolicyWrapper, WebSocketPolicyServer

wrapped_policy = PolicyWrapper(
    policy=policy,
    infer_method="your_infer_method_name",
    metadata={"model": "your_model_name"}
)

server = WebSocketPolicyServer(wrapped_policy, port=8000)
server.serve_forever()
        """)


if __name__ == "__main__":
    main()
