#!/usr/bin/env python3
"""
简单的同步客户端示例（适合快速测试）
"""

import numpy as np
import sys
import os

# 添加父目录到路径
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from web_policy import msgpack_numpy
import websockets.sync.client as websocket_client


class SimplePolicyClient:
    """简单的同步客户端（更容易使用）"""
    
    def __init__(self, host: str = "localhost", port: int = 8000):
        self.uri = f"ws://{host}:{port}"
        self.websocket = None
        self.metadata = None
    
    def connect(self):
        """连接到服务器"""
        print(f"🔌 连接到服务器: {self.uri}")
        self.websocket = websocket_client.connect(self.uri)
        
        # 接收元数据
        metadata_msg = self.websocket.recv()
        self.metadata = msgpack_numpy.unpackb(metadata_msg)
        print(f"✅ 已连接！")
        print(f"   服务器元数据: {self.metadata}")
        
        return self.metadata
    
    def infer(self, obs: dict) -> dict:
        """推理"""
        if self.websocket is None:
            raise RuntimeError("请先调用 connect() 连接服务器")
        
        # 发送观测
        obs_packed = msgpack_numpy.packb(obs)
        self.websocket.send(obs_packed)
        
        # 接收动作
        action_packed = self.websocket.recv()
        action = msgpack_numpy.unpackb(action_packed)
        
        return action
    
    def close(self):
        """关闭连接"""
        if self.websocket:
            self.websocket.close()
            print("🔌 连接已关闭")


def main():
    print("=" * 60)
    print("简单同步客户端示例")
    print("=" * 60)
    
    # 创建客户端
    client = SimplePolicyClient(host="localhost", port=8000)
    
    try:
        # 连接
        client.connect()
        
        # 进行几次推理
        print(f"\n进行推理测试...\n")
        
        for i in range(3):
            # 准备观测数据
            obs = {
                "images": np.random.rand(3, 224, 224).astype(np.float32),
                "state": np.random.rand(14).astype(np.float32),
            }
            
            # 推理
            action = client.infer(obs)
            
            # 打印结果
            infer_ms = action.get("server_timing", {}).get("infer_ms", 0)
            print(f"推理 {i+1}:")
            print(f"  - 动作形状: {action['actions'].shape}")
            print(f"  - 推理耗时: {infer_ms:.2f} ms")
        
        print(f"\n✅ 测试完成！")
        
    except ConnectionRefusedError:
        print("\n❌ 无法连接到服务器")
        print("   请先启动服务器: python examples/example_basic.py")
    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        client.close()


if __name__ == "__main__":
    main()
