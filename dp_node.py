#!/usr/bin/env python3
"""
Diffusion Policy Node for ROS2
使用 DiffusionPolicyClient 与 Diffusion Policy 服务器通信

Usage:
    # 1. 先启动 Diffusion Policy 服务器
    python serve_diffusion_policy.py -i <checkpoint_path> -p 8000
    
    # 2. 启动此 ROS2 节点
    python dp_node.py --config <config_path>
"""

import sys
import os

# 添加路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from base_node_onestep import OneStepEvalModelBaseNode
from utils import DiffusionPolicyClient


class DPNode(OneStepEvalModelBaseNode):
    """
    Diffusion Policy ROS2 节点
    
    继承 OneStepEvalModelBaseNode，使用 DiffusionPolicyClient 进行推理
    
    关键特性：
    - 不需要 text prompt（Diffusion Policy 是纯视觉+状态）
    - Server 端已处理历史帧队列管理
    - Client 端只需传单帧观测
    - 自动处理动作序列的队列执行
    """
    
    def __init__(self, eval_config_path, robot_model='franka', server_url='http://localhost:8000'):
        """
        Args:
            eval_config_path: 评估配置文件路径
            robot_model: 机器人模型名称（'franka' 等）
            server_url: Diffusion Policy 服务器地址
        """
        # 调用父类初始化
        super().__init__(
            eval_config_path=eval_config_path,
            robot_model=robot_model
        )
        
        # 创建 Diffusion Policy Client
        # 注意：这会替换父类中通过 eval_config 创建的 self.agent
        self.get_logger().info(f'正在连接到 Diffusion Policy 服务器: {server_url}')
        self.agent = DiffusionPolicyClient(base_url=server_url)
        self.get_logger().info('✅ Diffusion Policy Client 初始化成功')
        
        # Diffusion Policy 特定配置
        self.use_text_prompt = False  # Diffusion Policy 不需要文本提示
        
        self.get_logger().info('DPNode 初始化完成')
    
    def get_prompt(self):
        """
        重写 get_prompt 方法
        
        Diffusion Policy 不需要文本提示，返回 None 或空字符串
        
        Returns:
            None: Diffusion Policy 不使用文本提示
        """
        return None
    
    def act(self):
        """
        重写 act 方法以适配 Diffusion Policy
        
        关键改动：
        1. 不需要 text prompt
        2. Server 端已处理历史帧，Client 只传单帧
        3. 返回的是完整动作序列，通过 decode_action 队列执行
        """
        import rclpy
        
        rate = self.create_rate(10)  # 10 Hz
        
        while rclpy.ok():
            # 检查是否有新的观测数据且正在评估
            if self.encoded_img and self.evaluating:
                # 保存视频帧
                self.video_frames.append([self.get_clock().now().nanoseconds / 1e9, self.image])
                
                # 只在没有执行动作时才请求新的动作序列
                if not self.executing_action:
                    # 检查是否超时
                    import time
                    if time.time() - self.start_eval_time > self.max_eval_duration:
                        self.stop_evaluate()
                        continue
                    
                    # 记录状态信息
                    self.get_logger().info(
                        f'查询服务器获取动作... 状态维度: {self.encoded_img["state"].shape if "state" in self.encoded_img else "无"}'
                    )
                    
                    # 调用 Diffusion Policy Client
                    # 注意：
                    # - 不需要传 text prompt（第一个参数传 None）
                    # - encoded_img 包含: image_0, image_1, image_2 (bytes), state (numpy)
                    # - Server 端会自动管理历史帧队列
                    try:
                        output = self.agent.process_frame(None, **self.encoded_img)
                        self.get_logger().info(f'✅ 获取动作序列成功，shape: {output.shape}')
                    except Exception as e:
                        self.get_logger().error(f'❌ 推理失败: {e}')
                        import traceback
                        traceback.print_exc()
                        self.stop_evaluate()
                        continue
                    
                    # 清空当前观测（等待下一帧）
                    self.encoded_img = None
                    
                    # 解码并执行动作序列
                    # decode_action 会将动作加入队列，通过 execute_next_action 逐步执行
                    self.decode_action(output)
            
            rate.sleep()
    
    def reset(self):
        """
        重写 reset 方法
        
        重置 Diffusion Policy 服务器端的历史帧队列
        应在每个 episode 开始时调用
        """
        super().reset() if hasattr(super(), 'reset') else None
        
        # 重置 Diffusion Policy Client（清空服务器端历史队列）
        try:
            self.agent.reset()
            self.get_logger().info('🔄 已重置 Diffusion Policy 历史帧队列')
        except Exception as e:
            self.get_logger().warn(f'重置 Diffusion Policy 失败: {e}')


def main():
    """主函数"""
    import argparse
    import rclpy
    
    parser = argparse.ArgumentParser(description='Diffusion Policy ROS2 Node')
    parser.add_argument(
        '--config', 
        type=str, 
        required=True,
        help='评估配置文件路径'
    )
    parser.add_argument(
        '--robot', 
        type=str, 
        default='franka',
        help='机器人模型 (默认: franka)'
    )
    parser.add_argument(
        '--server', 
        type=str, 
        default='http://localhost:8000',
        help='Diffusion Policy 服务器地址 (默认: http://localhost:8000)'
    )
    
    args = parser.parse_args()
    
    # 初始化 ROS2
    rclpy.init()
    
    try:
        # 创建节点
        node = DPNode(
            eval_config_path=args.config,
            robot_model=args.robot,
            server_url=args.server
        )
        
        # 启动节点
        node.get_logger().info('🚀 DPNode 启动成功')
        node.get_logger().info('按 Ctrl+C 停止节点')
        
        # 运行推理循环
        node.act()
        
    except KeyboardInterrupt:
        node.get_logger().info('用户中断')
    except Exception as e:
        node.get_logger().error(f'节点运行错误: {e}')
        import traceback
        traceback.print_exc()
    finally:
        # 清理
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
