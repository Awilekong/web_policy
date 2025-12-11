#!/usr/bin/env python3
"""
Web Policy 功能测试脚本
在 robodiff 环境中测试所有核心功能
"""

import sys
import os
import numpy as np
import time
import traceback

# 添加父目录到路径，以便导入 web_policy
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

def test_imports():
    """测试 1: 导入所有模块"""
    print("\n" + "="*60)
    print("测试 1: 导入模块")
    print("="*60)
    
    try:
        from web_policy import BasePolicy, WebSocketPolicyServer, PolicyWrapper, PolicyRecorder
        print("✅ BasePolicy 导入成功")
        print("✅ WebSocketPolicyServer 导入成功")
        print("✅ PolicyWrapper 导入成功")
        print("✅ PolicyRecorder 导入成功")
        return True
    except Exception as e:
        print(f"❌ 导入失败: {e}")
        traceback.print_exc()
        return False


def test_base_policy():
    """测试 2: BasePolicy 基本功能"""
    print("\n" + "="*60)
    print("测试 2: BasePolicy 基本功能")
    print("="*60)
    
    try:
        from web_policy import BasePolicy
        
        class TestPolicy(BasePolicy):
            def __init__(self):
                self.counter = 0
            
            def infer(self, obs):
                self.counter += 1
                actions = np.random.randn(7).astype(np.float32)
                return {
                    "actions": actions,
                    "state": obs.get("state", np.zeros(14)),
                    "step": self.counter
                }
            
            def reset(self):
                self.counter = 0
            
            @property
            def metadata(self):
                return {"model": "test_policy", "version": "1.0"}
        
        # 创建 policy
        policy = TestPolicy()
        print("✅ TestPolicy 创建成功")
        
        # 测试 infer
        obs = {
            "images": np.random.rand(3, 224, 224).astype(np.float32),
            "state": np.random.rand(14).astype(np.float32)
        }
        result = policy.infer(obs)
        assert "actions" in result, "结果缺少 actions"
        assert "state" in result, "结果缺少 state"
        assert result["step"] == 1, "步数不正确"
        print(f"✅ infer() 测试通过 - actions shape: {result['actions'].shape}")
        
        # 测试 reset
        policy.reset()
        assert policy.counter == 0, "reset 未生效"
        print("✅ reset() 测试通过")
        
        # 测试 metadata
        metadata = policy.metadata
        assert metadata["model"] == "test_policy"
        print(f"✅ metadata 测试通过 - {metadata}")
        
        return True
    except Exception as e:
        print(f"❌ BasePolicy 测试失败: {e}")
        traceback.print_exc()
        return False


def test_policy_wrapper():
    """测试 3: PolicyWrapper 功能"""
    print("\n" + "="*60)
    print("测试 3: PolicyWrapper 功能")
    print("="*60)
    
    try:
        from web_policy import PolicyWrapper
        
        # 创建一个不符合 BasePolicy 接口的 policy
        class LegacyPolicy:
            def predict(self, observation):
                # 返回纯 numpy 数组
                return np.random.randn(7).astype(np.float32)
        
        legacy_policy = LegacyPolicy()
        print("✅ LegacyPolicy 创建成功")
        
        # 使用 PolicyWrapper 包装
        wrapped = PolicyWrapper(
            policy=legacy_policy,
            infer_method="predict",
            output_transform=lambda actions: {
                "actions": actions,
                "state": None
            },
            metadata={"model": "legacy_wrapped", "version": "1.0"}
        )
        print("✅ PolicyWrapper 包装成功")
        
        # 测试推理
        obs = {"images": np.random.rand(3, 224, 224).astype(np.float32)}
        result = wrapped.infer(obs)
        assert "actions" in result, "包装后结果缺少 actions"
        print(f"✅ 包装后推理测试通过 - actions shape: {result['actions'].shape}")
        
        # 测试 metadata
        metadata = wrapped.metadata
        assert metadata["model"] == "legacy_wrapped"
        print(f"✅ 包装后 metadata 测试通过 - {metadata}")
        
        return True
    except Exception as e:
        print(f"❌ PolicyWrapper 测试失败: {e}")
        traceback.print_exc()
        return False


def test_policy_recorder():
    """测试 4: PolicyRecorder 功能"""
    print("\n" + "="*60)
    print("测试 4: PolicyRecorder 功能")
    print("="*60)
    
    try:
        from web_policy import BasePolicy, PolicyRecorder
        import tempfile
        import shutil
        
        # 创建临时目录
        temp_dir = tempfile.mkdtemp()
        print(f"✅ 创建临时目录: {temp_dir}")
        
        try:
            # 创建简单的 policy
            class SimplePolicy(BasePolicy):
                def infer(self, obs):
                    return {
                        "actions": np.random.randn(7).astype(np.float32),
                        "state": obs.get("state", None)
                    }
            
            policy = SimplePolicy()
            
            # 用 PolicyRecorder 包装
            recorded = PolicyRecorder(policy, record_dir=temp_dir)
            print("✅ PolicyRecorder 创建成功")
            
            # 进行几次推理
            for i in range(3):
                obs = {
                    "images": np.random.rand(3, 224, 224).astype(np.float32),
                    "state": np.random.rand(14).astype(np.float32)
                }
                result = recorded.infer(obs)
                assert "actions" in result
            
            print(f"✅ 完成 3 次推理并记录")
            
            # 检查记录文件
            record_files = [f for f in os.listdir(temp_dir) if f.endswith('.npz')]
            assert len(record_files) == 3, f"应该有 3 个记录文件，实际有 {len(record_files)}"
            print(f"✅ 记录文件检查通过: {record_files}")
            
            # 加载并验证记录
            record_path = os.path.join(temp_dir, record_files[0])
            data = PolicyRecorder.load_record(record_path)
            assert "inputs" in data, "记录缺少 inputs"
            assert "outputs" in data, "记录缺少 outputs"
            print(f"✅ 记录加载测试通过 - keys: {list(data.keys())}")
            
        finally:
            # 清理临时目录
            shutil.rmtree(temp_dir)
            print(f"✅ 清理临时目录")
        
        return True
    except Exception as e:
        print(f"❌ PolicyRecorder 测试失败: {e}")
        traceback.print_exc()
        return False


def test_msgpack_numpy():
    """测试 5: msgpack_numpy 序列化"""
    print("\n" + "="*60)
    print("测试 5: msgpack_numpy 序列化")
    print("="*60)
    
    try:
        from web_policy import msgpack_numpy
        
        # 测试数据
        test_data = {
            "actions": np.random.randn(7).astype(np.float32),
            "state": np.random.randn(14).astype(np.float32),
            "images": np.random.rand(3, 224, 224).astype(np.float32),
            "metadata": {"step": 1, "name": "test"}
        }
        
        # 序列化
        packed = msgpack_numpy.packb(test_data)
        print(f"✅ 序列化成功 - 大小: {len(packed)} bytes")
        
        # 反序列化
        unpacked = msgpack_numpy.unpackb(packed)
        print(f"✅ 反序列化成功")
        
        # 验证数据
        assert np.allclose(test_data["actions"], unpacked["actions"])
        assert np.allclose(test_data["state"], unpacked["state"])
        assert np.allclose(test_data["images"], unpacked["images"])
        assert test_data["metadata"] == unpacked["metadata"]
        print("✅ 数据验证通过 - 序列化前后一致")
        
        return True
    except Exception as e:
        print(f"❌ msgpack_numpy 测试失败: {e}")
        traceback.print_exc()
        return False


def test_websocket_server_creation():
    """测试 6: WebSocketPolicyServer 创建"""
    print("\n" + "="*60)
    print("测试 6: WebSocketPolicyServer 创建")
    print("="*60)
    
    try:
        from web_policy import BasePolicy, WebSocketPolicyServer
        
        class DummyPolicy(BasePolicy):
            def infer(self, obs):
                return {"actions": np.random.randn(7).astype(np.float32)}
        
        policy = DummyPolicy()
        
        # 创建服务器（不启动）
        server = WebSocketPolicyServer(
            policy=policy,
            host="0.0.0.0",
            port=8888,
            metadata={"test": "metadata"}
        )
        print("✅ WebSocketPolicyServer 创建成功")
        print(f"   - Host: {server._host}")
        print(f"   - Port: {server._port}")
        print(f"   - Metadata: {server._metadata}")
        
        return True
    except Exception as e:
        print(f"❌ WebSocketPolicyServer 创建失败: {e}")
        traceback.print_exc()
        return False


def main():
    """运行所有测试"""
    print("╔" + "="*58 + "╗")
    print("║" + " "*10 + "Web Policy 功能测试 (robodiff 环境)" + " "*10 + "║")
    print("╚" + "="*58 + "╝")
    
    print(f"\n环境信息:")
    print(f"  Python: {sys.version.split()[0]}")
    print(f"  NumPy: {np.__version__}")
    
    try:
        import msgpack
        print(f"  msgpack: {msgpack.version[0]}")
    except:
        print(f"  msgpack: 未安装")
    
    try:
        import websockets
        print(f"  websockets: {websockets.version.version}")
    except:
        print(f"  websockets: 未安装")
    
    # 运行所有测试
    tests = [
        ("导入模块", test_imports),
        ("BasePolicy 基本功能", test_base_policy),
        ("PolicyWrapper 功能", test_policy_wrapper),
        ("PolicyRecorder 功能", test_policy_recorder),
        ("msgpack_numpy 序列化", test_msgpack_numpy),
        ("WebSocketPolicyServer 创建", test_websocket_server_creation),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n❌ 测试 '{name}' 发生异常: {e}")
            traceback.print_exc()
            results.append((name, False))
    
    # 打印总结
    print("\n" + "="*60)
    print("测试总结")
    print("="*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} - {name}")
    
    print("\n" + "="*60)
    print(f"结果: {passed}/{total} 测试通过")
    print("="*60)
    
    if passed == total:
        print("\n🎉 所有测试通过！web_policy 功能正常。")
        return 0
    else:
        print(f"\n⚠️  有 {total - passed} 个测试失败，请检查。")
        return 1


if __name__ == "__main__":
    sys.exit(main())
