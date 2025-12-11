#!/usr/bin/env python3
"""
客户端使用示例：连接到 WebSocket 服务器并查询 policy

这个示例展示如何使用 WebSocketClientPolicy（来自 OpenPI）连接服务器。
"""

import sys
import os
import numpy as np
import logging

# 添加父目录到路径
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from web_policy import WebSocketClientPolicy

# 设置日志
logging.basicConfig(level=logging.INFO)


def example_basic_usage():
    """示例 1: 基础使用"""
    print("\n" + "="*60)
    print("示例 1: 基础使用")
    print("="*60)
    
    # 创建客户端（会自动连接服务器）
    print("\n📡 连接到服务器...")
    client = WebSocketClientPolicy(
        host="localhost",
        port=8000
    )
    
    # 获取服务器元数据
    metadata = client.get_server_metadata()
    print(f"\n✅ 连接成功！")
    print(f"服务器元数据: {metadata}")
    
    # 准备观测数据
    obs = {
        "images": np.random.rand(3, 224, 224).astype(np.float32),
        "state": np.random.rand(14).astype(np.float32),
    }
    
    print(f"\n📤 发送观测:")
    print(f"   - images: {obs['images'].shape}, dtype: {obs['images'].dtype}")
    print(f"   - state: {obs['state'].shape}, dtype: {obs['state'].dtype}")
    
    # 执行推理
    result = client.infer(obs)
    
    print(f"\n📥 推理结果:")
    print(f"   - actions shape: {result['actions'].shape}")
    
    if "state" in result and result["state"] is not None:
        print(f"   - state shape: {result['state'].shape}")
    
    if "server_timing" in result:
        timing = result["server_timing"]
        print(f"   - 推理耗时: {timing['infer_ms']:.2f} ms")
    
    print("\n✅ 推理成功！")


def example_multiple_inferences():
    """示例 2: 多次推理"""
    print("\n" + "="*60)
    print("示例 2: 连续多次推理")
    print("="*60)
    
    # 创建客户端
    client = WebSocketClientPolicy(host="localhost", port=8000)
    
    # 进行多次推理
    num_steps = 5
    print(f"\n进行 {num_steps} 次推理...\n")
    
    for i in range(num_steps):
        obs = {
            "images": np.random.rand(3, 224, 224).astype(np.float32),
            "state": np.random.rand(14).astype(np.float32),
        }
        
        result = client.infer(obs)
        
        infer_time = result.get("server_timing", {}).get("infer_ms", 0)
        print(f"Step {i+1}: 推理耗时 {infer_time:.2f} ms, "
              f"动作形状 {result['actions'].shape}")
    
    print("\n✅ 多次推理完成！")


def example_with_prompt():
    """示例 3: 带提示词的推理（如果服务器支持）"""
    print("\n" + "="*60)
    print("示例 3: 带提示词的推理")
    print("="*60)
    
    client = WebSocketClientPolicy(host="localhost", port=8000)
    
    # 包含提示词的观测
    obs = {
        "images": np.random.rand(3, 224, 224).astype(np.float32),
        "state": np.random.rand(14).astype(np.float32),
        "prompt": "pick up the red cube and place it in the box",  # 任务提示词
    }
    
    print(f"\n📤 发送观测（带提示词）:")
    print(f"   - prompt: '{obs['prompt']}'")
    print(f"   - images: {obs['images'].shape}")
    print(f"   - state: {obs['state'].shape}")
    
    result = client.infer(obs)
    
    print(f"\n📥 收到动作:")
    print(f"   - actions: {result['actions'].shape}")
    
    print("\n✅ 带提示词的推理成功！")


def example_error_handling():
    """示例 4: 错误处理"""
    print("\n" + "="*60)
    print("示例 4: 错误处理")
    print("="*60)
    
    client = WebSocketClientPolicy(host="localhost", port=8000)
    
    # 尝试发送不完整的数据
    try:
        obs = {
            "images": np.random.rand(3, 224, 224).astype(np.float32),
            # 故意缺少 state
        }
        
        print(f"\n📤 发送不完整的观测数据...")
        result = client.infer(obs)
        print(f"✅ 服务器成功处理（policy 可能有默认值）")
        print(f"   - actions: {result['actions'].shape}")
        
    except Exception as e:
        print(f"❌ 推理失败: {e}")


def main():
    """运行所有示例"""
    print("╔" + "="*58 + "╗")
    print("║" + " "*10 + "WebSocket 客户端示例 (OpenPI)" + " "*12 + "║")
    print("╚" + "="*58 + "╝")
    
    print("\n⚠️  请确保服务器已启动:")
    print("   python examples/example_basic.py")
    print("   或")
    print("   python test_server.py")
    
    input("\n按 Enter 继续...")
    
    try:
        # 运行示例
        example_basic_usage()
        
        example_multiple_inferences()
        
        example_with_prompt()
        
        example_error_handling()
        
        print("\n" + "="*60)
        print("🎉 所有示例完成！")
        print("="*60)
        
    except ConnectionRefusedError:
        print("\n❌ 无法连接到服务器，请确保:")
        print("   1. 服务器已启动")
        print("   2. 地址和端口正确 (localhost:8000)")
    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
