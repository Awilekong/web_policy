#!/usr/bin/env python3
"""验证 web_policy 项目的结构和完整性。"""

import os
import sys

def check_file_exists(filepath, base_dir):
    """检查文件是否存在。"""
    full_path = os.path.join(base_dir, filepath)
    exists = os.path.exists(full_path)
    status = "✅" if exists else "❌"
    print(f"{status} {filepath}")
    return exists, full_path

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    print("=" * 60)
    print("Web Policy 项目结构验证")
    print(f"基础目录: {base_dir}")
    print("=" * 60)
    
    print("\n📁 核心代码文件 (src/web_policy/):")
    core_files = [
        "src/web_policy/__init__.py",
        "src/web_policy/base_policy.py",
        "src/web_policy/websocket_server.py",
        "src/web_policy/websocket_client.py",
        "src/web_policy/msgpack_numpy.py",
        "src/web_policy/policy_wrapper.py",
        "src/web_policy/policy_recorder.py",
    ]
    
    all_core_exist = True
    total_lines = 0
    for f in core_files:
        exists, full_path = check_file_exists(f, base_dir)
        if not exists:
            all_core_exist = False
        elif full_path.endswith('.py'):
            try:
                with open(full_path, 'r', encoding='utf-8', errors='ignore') as file:
                    lines = len(file.readlines())
                    total_lines += lines
            except:
                pass
    
    print("\n📚 文档文件 (docs/ 和根目录):")
    doc_files = [
        "README.md",
        "requirements.txt",
        "setup.py",
        "docs/FEATURES_COMPARISON.md",
        "docs/ARCHITECTURE.md",
    ]
    
    for f in doc_files:
        check_file_exists(f, base_dir)
    
    print("\n📝 示例文件 (examples/):")
    example_files = [
        "examples/example_basic.py",
        "examples/example_client.py",
        "examples/example_client_simple.py",
        "examples/example_wrapper.py",
        "examples/example_recorder.py",
        "examples/example_openpi.py",
        "examples/example_serve_policy.py",
    ]
    
    for f in example_files:
        check_file_exists(f, base_dir)
    
    print("\n🧪 测试文件 (tests/):")
    test_files = [
        "tests/test_functionality.py",
        "tests/test_server.py",
        "tests/verify_structure.py",
    ]
    
    for f in test_files:
        check_file_exists(f, base_dir)
    
    print("\n" + "=" * 60)
    
    if all_core_exist:
        print("✅ 所有核心文件都存在！")
        print(f"\n📊 代码统计: 核心代码共 {total_lines} 行")
        print("\n📋 下一步:")
        print("   1. 安装包: pip install -e .")
        print("   2. 运行示例: python examples/example_basic.py")
        print("   3. 运行测试: python tests/test_functionality.py")
        print("   4. 查看文档: cat README.md")
        return 0
    else:
        print("❌ 有核心文件缺失，请检查！")
        return 1

if __name__ == "__main__":
    sys.exit(main())
