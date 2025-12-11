"""
使用 serve_policy.py 的简化示例
===============================

如果你已经熟悉 OpenPI 的 serve_policy.py，可以直接使用它。
本示例展示如何通过命令行使用 OpenPI 的 serve_policy。

命令行使用示例:
-------------

1. 使用默认 checkpoint（ALOHA Sim）:
   python /path/to/openpi/scripts/serve_policy.py --env aloha_sim --port 8000

2. 使用自定义 checkpoint:
   python /path/to/openpi/scripts/serve_policy.py \
       --policy.config pi0_aloha_sim \
       --policy.dir checkpoints/pi0_aloha_sim/exp/10000 \
       --port 8000

3. 带默认提示词:
   python /path/to/openpi/scripts/serve_policy.py \
       --env aloha_sim \
       --default-prompt "Pick up the object" \
       --port 8000

4. 记录 policy 行为:
   python /path/to/openpi/scripts/serve_policy.py \
       --env aloha_sim \
       --record \
       --port 8000

编程方式使用:
-----------

如果你想在代码中使用，推荐使用我们的 web_policy 包装：
"""

import sys
import os

# 添加 OpenPI 到路径（根据你的实际路径修改）
openpi_path = "/home/zpw/ws_zpw/megvii/VLA/openpi/scripts"
sys.path.insert(0, openpi_path)

# 方式 1: 直接导入 OpenPI 的 serve_policy
# from serve_policy import main, Args, EnvMode
# args = Args(env=EnvMode.ALOHA_SIM, port=8000)
# main(args)

# 方式 2: 使用 web_policy 包装（推荐）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from web_policy import WebSocketPolicyServer

def main():
    print("=" * 60)
    print("使用 OpenPI serve_policy 的建议")
    print("=" * 60)
    
    print("\n如果你已经在使用 OpenPI 项目:")
    print("  1. 命令行方式最简单，直接运行 serve_policy.py")
    print("  2. 编程方式推荐使用 web_policy 包装")
    
    print("\n命令行示例:")
    print("  python scripts/serve_policy.py --env aloha_sim --port 8000")
    
    print("\n编程示例:")
    print("  from openpi.policies import policy_config")
    print("  from web_policy import WebSocketPolicyServer")
    print("  ")
    print("  policy = policy_config.create_trained_policy(...)")
    print("  server = WebSocketPolicyServer(policy, port=8000)")
    print("  server.serve_forever()")
    
    print("\n两者的区别:")
    print("  - serve_policy.py: OpenPI 官方脚本，功能完整，支持多种配置")
    print("  - web_policy: 更简洁的封装，适合快速集成到自己的项目")
    print("  - 底层都是用的 OpenPI 的 WebsocketPolicyServer，完全一致")

if __name__ == "__main__":
    main()
