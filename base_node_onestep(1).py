#!/usr/bin/env python3
import numpy as np
import time, cv2, rclpy
from sensor_msgs.msg import JointState
from tf_transformations import quaternion_from_euler
from .base_node import EvalModelBaseNode

class OneStepEvalModelBaseNode(EvalModelBaseNode):
    def __init__(self, eval_config_path, robot_model='franka'):
        super().__init__(eval_config_path=eval_config_path, 
                         robot_model=robot_model, 
                         )
        # super().__init__('eval_model_node')

        # 控制每个轨迹的执行步数
        self.steps_per_trajectory = 10  # 默认每个轨迹执行10步
        self.action_queue = []  # 存储待执行的动作队列
        self.executing_action = False  # 标记是否正在执行动作
        
        # 创建定时器用于执行动作队列
        self.action_timer = self.create_timer(0.1, self.execute_next_action)
        self.get_logger().info('Action execution timer initialized')

    def stop_evaluate(self):
        self.get_logger().info('Stop evaluating')
        self.action_queue = []
        self.evaluating = False
        self.save_video()

    def decode_action(self, actions):
        """
        Decode action data and convert to robot control commands.
        Process action sequences individually and queue them for sequential execution.
        
        This function supports two input formats:
        1. Single action: Execute a single action directly
        2. Multiple actions: Execute multiple actions sequentially with time intervals
        
        Args:
            actions: Can be one of the following formats:
                   - Single action list/array: A numeric list containing robot action parameters
                   - Multiple actions list/array: Each element represents a complete robot action
                   
        Action format description:
            Each action contains 7 parameters: [x, y, z, roll, pitch, yaw, gripper]
            - x, y, z: End-effector position coordinates
            - roll, pitch, yaw: End-effector orientation angles (Euler angles)
            - gripper: Gripper control value (0 or 1, indicating open/close state)
        """
        self.get_logger().info(f'收到动作数据，类型: {type(actions)}')
        
        # 处理多个动作的情况（列表或numpy数组）
        if isinstance(actions, (list, np.ndarray)):
            # 将numpy数组转换为Python列表以便处理
            if isinstance(actions, np.ndarray):
                actions = actions.tolist()
            
            self.get_logger().info(f'收到 {len(actions)} 个动作，将按顺序执行')
            
            # 清空当前动作队列，准备加载新的动作序列
            self.action_queue = []
            
            # 只处理前steps_per_trajectory个动作
            for action in actions[:self.steps_per_trajectory]:
                # 支持numpy.ndarray类型的子动作
                if isinstance(action, np.ndarray):
                    action_values = action.tolist()
                else:
                    action_values = action
                # 将每个动作添加到队列中
                self.action_queue.append([float(value) for value in action_values])
            
            # 如果当前没有正在执行的动作且队列不为空，开始执行第一个动作
            if not self.executing_action and self.action_queue:
                self.execute_next_action()
                
        else:
            # 单个动作的处理
            action_values = actions
            action = [float(value) for value in action_values]
            self.action_queue = [action]
            if not self.executing_action:
                self.execute_next_action()

    def execute_next_action(self):
        """
        从队列中取出下一个动作并执行
        """
        if not self.action_queue or self.executing_action:
            return
        
        self.executing_action = True
        action = self.action_queue.pop(0)
        
        self.get_logger().info(f'Executing action: {action}')
        
        # 处理单个动作，各个参数所代表的涵义请参考：https://arxiv.org/pdf/2402.10329
        if self.action_rep == 'delta':
            action_with_current_pose = np.array(action[:6]) + np.array(self.current_pose[:6])
        elif self.action_rep == 'absolute':
            action_with_current_pose = np.array(action[:6])

        # 限制活动范围
        action_with_current_pose[0] = max(self.min_x_value, action_with_current_pose[0])
        action_with_current_pose[2] = max(self.min_z_value, action_with_current_pose[2])
        
        # 锁定角度
        action_with_current_pose[3] = np.pi
        action_with_current_pose[4] = 0.0
        
        # 创建JointState消息
        pose_msg = JointState()
        # 添加位置 (x, y, z)
        pose_msg.position.append(action_with_current_pose[0])  # x
        pose_msg.position.append(action_with_current_pose[1])  # y 
        pose_msg.position.append(action_with_current_pose[2])

        if self.reverse_gripper_logic:
            action[6] = 1.0 - action[6]

        # 将欧拉角转换为四元数并添加
        quaternion = quaternion_from_euler(action_with_current_pose[3], action_with_current_pose[4], action_with_current_pose[5])
        for value in quaternion:
            pose_msg.position.append(value)
        
        # 添加夹爪控制值（Franka底层：1，开夹爪；-1，关夹爪）
        pose_msg.position.append(1 if action[6] > 0.5 else -1)
        
        self.sended_pose = action_with_current_pose
        
        # 发布动作
        self.pose_publisher.publish(pose_msg)
        
        # 等待动作执行完成的回调会将executing_action设置为False

    def act(self):
        rate = self.create_rate(10) 
        while rclpy.ok():
            if self.encoded_img and self.evaluating:
                self.video_frames.append([time.time(), self.image])
                if not self.executing_action:
                    if time.time() - self.start_eval_time > self.max_eval_duration:
                        self.stop_evaluate()
                    prompt = self.get_prompt()
                    self.get_logger().info(f'Current prompt: {prompt}')
                    self.get_logger().info(f'query the server for action.............{self.encoded_img["state"]}')
                    output = self.agent.process_frame(prompt, **self.encoded_img)
                    self.get_logger().info('get action from the server.')
                    self.encoded_img = None
                    self.decode_action(output)
                    # 不再直接发布动作，而是通过队列和定时器处理
            rate.sleep()

    def save_video(self):
        if self.path and self.video_frames:
            # Get the dimensions of the first frame
            height, width = self.video_frames[0][1].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            
            # Calculate actual framerate
            if len(self.video_frames) > 1:
                # Calculate total time and frame count to determine FPS
                total_time = self.video_frames[-1][0] - self.video_frames[0][0]
                fps = (len(self.video_frames) - 1) / total_time if total_time > 0 else 5
                self.get_logger().info(f'Calculated video framerate: {fps:.2f} FPS')
            else:
                fps = 5  # Default framerate
            
            videowriter = cv2.VideoWriter(self.video_path, fourcc, fps, (width, height))
            
            # Write video frames
            for timestamp, frame in self.video_frames:
                videowriter.write(frame)
                
            videowriter.release()
            self.get_logger().info(f'Video saved to {self.video_path}')
        else:
            self.get_logger().error("Video save error: invalid path or frame data")

    def execute_success_callback(self, msg):
        """
        Callback function for plan and execute success topic.
        Updates current pose if execution was successful.
        """
        execute_success = msg.data
        if execute_success:
            self.current_pose = self.sended_pose
            self.get_logger().warn('Plan and execute succeeded')
        else:
            self.get_logger().warn('Plan and execute failed, pose remains unchanged')
        
        # 标记当前动作执行完成，可以执行下一个动作
        self.executing_action = False
        
        # 如果队列中还有动作，继续执行
        if self.action_queue:
            # 给机器人一点时间稳定
            self.get_clock().sleep_for(rclpy.duration.Duration(seconds=0.2))
            self.execute_next_action()