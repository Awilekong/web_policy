"""PolicyWrapper 使用示例：包装现有的 policy 对象。"""
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from web_policy import PolicyWrapper, WebSocketPolicyServer


# 假设这是你已有的训练好的 policy 类
class ExistingPolicy:
    """模拟一个已存在的 policy，它有自己的接口。"""
    
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.action_dim = 7
        print(f"✅ 已加载模型: {model_path}")
    
    def predict(self, observations: dict) -> np.ndarray:
        """
        这个 policy 的推理方法叫 predict，而不是 infer。
        而且它只返回动作数组，不返回字典。
        """
        # 模拟模型推理
        images = observations.get("images", None)
        state = observations.get("state", None)
        
        # 返回随机动作（实际应该是模型预测）
        actions = np.random.randn(self.action_dim).astype(np.float32)
        return actions
    
    def reset_model(self):
        """这个 policy 的重置方法叫 reset_model，而不是 reset。"""
        print("🔄 模型已重置")


def main():
    print("=" * 60)
    print("PolicyWrapper 示例：包装现有的 policy")
    print("=" * 60)
    
    # 创建你已有的 policy
    existing_policy = ExistingPolicy(model_path="path/to/checkpoint.pth")
    
    # 方式 1: 简单包装（只指定推理方法名）
    print("\n📦 方式 1: 简单包装")
    simple_wrapped = PolicyWrapper(
        policy=existing_policy,
        infer_method="predict",  # 指定推理方法名
        metadata={
            "model": "ExistingPolicy",
            "version": "1.0",
            "action_dim": existing_policy.action_dim,
        }
    )
    
    # 测试
    test_obs = {
        "images": np.random.rand(3, 224, 224).astype(np.float32),
        "state": np.random.rand(14).astype(np.float32),
    }
    result = simple_wrapped.infer(test_obs)
    print(f"✅ 简单包装测试成功，动作形状: {result['actions'].shape}")
    
    # 方式 2: 带输入输出转换的包装
    print("\n📦 方式 2: 带输入输出转换")
    
    def preprocess(obs: dict) -> dict:
        """输入预处理：归一化图像。"""
        if "images" in obs:
            obs["images"] = obs["images"] / 255.0
        return obs
    
    def postprocess(actions: np.ndarray, obs: dict) -> dict:
        """输出后处理：将 numpy 数组转换为标准字典格式。"""
        return {
            "actions": actions,
            "state": obs.get("state", None),
            "info": {"source": "ExistingPolicy"}
        }
    
    # 创建一个闭包来保存 obs
    def create_output_transform(obs_ref: dict):
        def output_transform(actions: np.ndarray) -> dict:
            return postprocess(actions, obs_ref)
        return output_transform
    
    # 注意：这个示例展示了概念，实际使用时可能需要更复杂的状态管理
    advanced_wrapped = PolicyWrapper(
        policy=existing_policy,
        infer_method="predict",
        input_transform=preprocess,
        output_transform=lambda actions: {
            "actions": actions,
            "state": None,  # 实际应用中需要正确处理状态
        },
        metadata={
            "model": "ExistingPolicy",
            "version": "1.0",
            "action_dim": existing_policy.action_dim,
            "preprocessing": "image_normalization",
        }
    )
    
    result = advanced_wrapped.infer(test_obs)
    print(f"✅ 高级包装测试成功，动作形状: {result['actions'].shape}")
    
    # 启动服务器
    print("\n🚀 启动 WebSocket 服务器...")
    server = WebSocketPolicyServer(
        policy=simple_wrapped,  # 可以用 simple_wrapped 或 advanced_wrapped
        host="0.0.0.0",
        port=8001,
    )
    
    print("\n💡 提示：")
    print("   - 服务器已启动在 http://0.0.0.0:8001")
    print("   - 健康检查: curl http://localhost:8001/healthz")
    print("   - 按 Ctrl+C 停止服务器\n")
    
    server.serve_forever()


if __name__ == "__main__":
    main()
