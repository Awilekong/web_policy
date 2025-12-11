"""PolicyRecorder 使用示例：记录 policy 的输入输出用于调试分析。"""
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from web_policy import BasePolicy, PolicyRecorder, WebSocketPolicyServer


class DummyPolicy(BasePolicy):
    """简单的示例 policy。"""
    
    def __init__(self, action_dim: int = 7):
        self.action_dim = action_dim
        self.step_count = 0
    
    def infer(self, obs: dict) -> dict:
        """推理动作。"""
        self.step_count += 1
        actions = np.random.randn(self.action_dim).astype(np.float32)
        
        return {
            "actions": actions,
            "state": obs.get("state", None),
            "step": self.step_count,
        }


def main():
    print("=" * 60)
    print("PolicyRecorder 示例：记录 policy 行为用于调试")
    print("=" * 60)
    
    # 创建 policy
    policy = DummyPolicy(action_dim=7)
    
    # 用 PolicyRecorder 包装，记录所有输入输出
    recorded_policy = PolicyRecorder(
        policy=policy,
        record_dir="policy_records"
    )
    
    print("\n✅ PolicyRecorder 已启用")
    print("   记录保存位置: policy_records/")
    print("   记录格式: step_000000.npz, step_000001.npz, ...")
    
    # 创建服务器
    server = WebSocketPolicyServer(
        policy=recorded_policy,
        host="0.0.0.0",
        port=8000,
    )
    
    print("\n💡 提示：")
    print("   - 服务器已启动在 http://0.0.0.0:8000")
    print("   - 所有推理请求的输入输出都会被记录")
    print("   - 按 Ctrl+C 停止服务器")
    print("\n📝 查看记录：")
    print("   ```python")
    print("   from web_policy.policy_recorder import PolicyRecorder")
    print("   data = PolicyRecorder.load_record('policy_records/step_000000.npz')")
    print("   print(data['inputs'])  # 输入数据")
    print("   print(data['outputs']) # 输出数据")
    print("   ```\n")
    
    server.serve_forever()


if __name__ == "__main__":
    main()
