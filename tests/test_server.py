#!/usr/bin/env python3
"""
实际服务器测试：启动一个 WebSocket 服务器并进行简单测试
"""

import sys
import os

# 添加父目录到路径
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from web_policy import BasePolicy, WebSocketPolicyServer
import numpy as np

class TestPolicy(BasePolicy):
    """简单的测试 policy"""
    
    def __init__(self):
        self.counter = 0
        print("✅ TestPolicy 已初始化")
    
    def infer(self, obs):
        """推理"""
        self.counter += 1
        
        # 提取观测数据
        images = obs.get("images", None)
        state = obs.get("state", None)
        
        # 生成随机动作
        actions = np.random.randn(7).astype(np.float32)
        
        # 打印信息
        if self.counter % 10 == 1:
            print(f"📊 已处理 {self.counter} 次推理请求")
            if images is not None:
                print(f"   - images shape: {images.shape}")
            if state is not None:
                print(f"   - state shape: {state.shape}")
            print(f"   - actions shape: {actions.shape}")
        
        return {
            "actions": actions,
            "state": state,
            "step": self.counter,
        }
    
    @property
    def metadata(self):
        return {
            "model": "test_policy",
            "version": "1.0",
            "action_dim": 7,
            "description": "简单的测试 policy",
        }

def main():
    print("=" * 60)
    print("Web Policy 服务器测试")
    print("=" * 60)
    
    # 创建 policy
    policy = TestPolicy()
    
    # 创建服务器
    print("\n🚀 启动 WebSocket 服务器...")
    server = WebSocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=8000,
        metadata=policy.metadata
    )
    
    print("\n✅ 服务器配置:")
    print(f"   - 地址: {server._host}:{server._port}")
    print(f"   - 元数据: {server._metadata}")
    
    print("\n💡 测试方法:")
    print("   1. 健康检查: curl http://localhost:8000/healthz")
    print("   2. 使用 WebSocket 客户端连接并发送观测数据")
    print("   3. 按 Ctrl+C 停止服务器")
    
    print("\n" + "=" * 60)
    print("服务器运行中...")
    print("=" * 60 + "\n")
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n\n⏹️  服务器已停止")

if __name__ == "__main__":
    main()
