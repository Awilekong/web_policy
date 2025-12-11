import requests
import numpy as np
import cv2
from .openpi_client import image_tools
from .openpi_client import websocket_client_policy


class DiffusionPolicyClient:
    """
    Diffusion Policy 客户端
    与 serve_diffusion_policy.py 服务器通信
    
    接口格式统一为:
        输入: observation/image, observation/image_1, ..., observation/state
        输出: actions (numpy array)
    """
    def __init__(self, base_url='http://localhost:8000'):
        """
        Args:
            base_url: 服务器地址，例如 'http://localhost:8000' 或 'ws://localhost:8000'
        """
        # 转换 URL 为 WebSocket 格式
        try:
            if base_url.startswith('http://'):
                ws_url = base_url.replace('http://', 'ws://')
            elif base_url.startswith('https://'):
                ws_url = base_url.replace('https://', 'wss://')
            elif base_url.startswith('ws://') or base_url.startswith('wss://'):
                ws_url = base_url
            else:
                ws_url = f'ws://{base_url}'
                
            # 解析 host 和 port
            if ws_url.startswith('ws://'):
                host_port_part = ws_url[5:]
            elif ws_url.startswith('wss://'):
                host_port_part = ws_url[6:]
            else:
                host_port_part = ws_url
                
            if ':' in host_port_part:
                host, port_str = host_port_part.rsplit(':', 1)
                try:
                    port = int(port_str)
                except ValueError:
                    raise RuntimeError(f"Invalid port in URL: {port_str}")
            else:
                host = host_port_part
                port = None
                
        except Exception as e:
            raise RuntimeError(f"Failed to parse base_url '{base_url}': {e}")
            
        # 创建 WebSocket 客户端
        self.client = websocket_client_policy.WebsocketClientPolicy(
            host=host,
            port=port
        )
        print(f"DiffusionPolicyClient initialized, connected to {ws_url}")
        
        # 获取服务器元数据
        metadata = self.client.get_server_metadata()
        print(f"Server metadata: {metadata}")

    def reset(self):
        """重置 policy 状态"""
        self.client.reset()

    def process_frame(self, text=None, **kwargs):
        """
        处理帧并推理
        
        Args:
            text: 忽略（保持接口兼容性）
            **kwargs: 观测数据
                observation/image: numpy array，主相机图像
                observation/image_1: numpy array，第二相机图像
                observation/image_2: numpy array，第三相机图像
                observation/state: numpy array，机器人状态
        
        Returns:
            numpy array: 动作序列，shape (action_horizon, action_dim)
        """
        # 直接转发观测数据，客户端已经使用正确的 key 格式
        observation = kwargs

        # 调用 policy server
        try:
            result = self.client.infer(observation)
            # 返回 actions
            if "actions" in result:
                return result["actions"]
            else:
                raise RuntimeError(f"Server response missing 'actions' key: {result}")
        except Exception as e:
            print(f"DiffusionPolicyClient inference error: {e}")
            raise


class PIClient:
    def __init__(self, base_url='http://localhost:7893', max_frames=6, temperature=0.6):
        # Use openpi_client's websocket client, convert http to ws and https to wss
        # Parse URL and convert protocol for websocket
        try:
            if base_url.startswith('http://'):
                # Convert http:// to ws://
                ws_url = base_url.replace('http://', 'ws://')
            elif base_url.startswith('https://'):
                # Convert https:// to wss://
                ws_url = base_url.replace('https://', 'wss://')
            elif base_url.startswith('ws://') or base_url.startswith('wss://'):
                # Already websocket URL, use directly
                ws_url = base_url
            else:
                # Default to ws protocol for plain host:port format
                ws_url = f'ws://{base_url}'
                
            # Parse the ws_url to extract host and port
            if ws_url.startswith('ws://'):
                host_port_part = ws_url[5:]  # Remove 'ws://'
            elif ws_url.startswith('wss://'):
                host_port_part = ws_url[6:]  # Remove 'wss://'
            else:
                host_port_part = ws_url
                
            # Extract host and port from the remaining part
            if ':' in host_port_part:
                host, port_str = host_port_part.rsplit(':', 1)
                try:
                    port = int(port_str)
                except ValueError:
                    raise RuntimeError(f"Invalid port in URL: {port_str}")
            else:
                host = host_port_part
                port = None
                
        except Exception as e:
            raise RuntimeError(f"Failed to parse base_url '{base_url}': {e}")
            
        # Use public_url parameter for full websocket URL, but also pass host and port separately
        self.client = websocket_client_policy.WebsocketClientPolicy(
            host=host,
            port=port
        )
        self.max_frames = max_frames
        self.temperature = temperature
        print(f"PIClient initialized, connected to {ws_url}, temperature: {temperature}")

    def reset(self):
        # PI0 doesn't need reset operation, maintain interface compatibility
        pass

    def process_frame(self, text, **kwargs):
        # Construct observation data, compatible with LLaVAClient interface
        observation = {
            "prompt": text,
        }

        # Process image data - support multiple cameras
        # Original keys: image_0, image_1, image_2, ...
        # Mapped to observation keys: observation/image, observation/image_1, observation/image_2, ...
        camera_idx = 0
        while True:
            img_key = f'image_{camera_idx}'

            if img_key in kwargs:
                # Image is already in bytes format, convert to numpy array for processing
                img_data = kwargs[img_key]
                # Convert bytes to numpy array
                img_array = np.frombuffer(img_data, dtype=np.uint8)
                img_array = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

                # Convert to uint8 format and resize
                processed_img = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(img_array, 224, 224)
                )

                # Map image_0 to observation/image, others to observation/image_{idx}
                obs_key = "observation/image" if camera_idx == 0 else f"observation/image_{camera_idx}"
                observation[obs_key] = processed_img
                camera_idx += 1
            else:
                # No more cameras
                break

        # Process state data
        if 'state' in kwargs:
            observation["observation/state"] = kwargs['state']

        # Call the policy server
        try:
            result = self.client.infer(observation)
            # Return actions or response, maintain compatibility with LLaVAClient format
            if "actions" in result:
                return result["actions"]
            else:
                return result
        except Exception as e:
            print(f"PIClient inference error: {e}")
            return "Inference failed"

class LLaVAClient:
    def __init__(self, base_url='http://localhost:7893', max_frames=6, temperature=0.6):
        self.base_url = base_url
        self.max_frames = max_frames
        self.temperature = temperature
        print(f"Current temperature value is: {temperature}.")

    def reset(self):
        requests.post(self.base_url+"/reset")

    def process_frame(self, text, **kwargs):
        # Support multiple cameras
        # Original keys: image_0, image_1, image_2, ... (and depth_0, depth_1, depth_2, ...)
        # Mapped to server keys: image, image_1, image_2, ... (and depth, depth_1, depth_2, ...)
        files = {}
        data = {"text": text, "temperature": self.temperature}

        # Process all camera images
        camera_idx = 0
        while True:
            img_key = f'image_{camera_idx}'

            if img_key in kwargs:
                # Map image_0 to 'image', others keep as image_{idx}
                server_key = 'image' if camera_idx == 0 else img_key
                files[server_key] = kwargs[img_key]
                camera_idx += 1
            else:
                # No more cameras
                break

        # Process all depth images (if available)
        depth_idx = 0
        while True:
            depth_key = f'depth_{depth_idx}'

            if depth_key in kwargs:
                # Map depth_0 to 'depth', others keep as depth_{idx}
                server_key = 'depth' if depth_idx == 0 else depth_key
                files[server_key] = kwargs[depth_key]
                depth_idx += 1
            else:
                # No more depth images
                break

        # Process state data
        if 'state' in kwargs:
            files['state'] = str(kwargs['state'])

        # Process eval flag
        if 'eval_flag' in kwargs:
            data['eval_flag'] = str(kwargs['eval_flag'])

        ret = requests.post(
            self.base_url + "/process_frame",
            data=data,
            files=files,
        )

        return ret.json().get('response')

# Collision behavior configurations for Franka robot
# These values are based on the default settings from franka_example_controllers

# 碰撞行为配置字典
COLLISION_BEHAVIORS = {
    # 默认碰撞行为设置
    "default": {
        "lower_torque_thresholds_nominal": [25.0, 25.0, 22.0, 20.0, 19.0, 17.0, 14.0],
        "upper_torque_thresholds_nominal": [25.0, 25.0, 22.0, 20.0, 19.0, 17.0, 14.0],
        "lower_torque_thresholds_acceleration": [25.0, 25.0, 22.0, 20.0, 19.0, 17.0, 14.0],
        "upper_torque_thresholds_acceleration": [35.0, 35.0, 32.0, 30.0, 29.0, 27.0, 24.0],
        "lower_force_thresholds_nominal": [30.0, 30.0, 30.0, 25.0, 25.0, 25.0],
        "upper_force_thresholds_nominal": [40.0, 40.0, 40.0, 35.0, 35.0, 35.0],
        "lower_force_thresholds_acceleration": [30.0, 30.0, 30.0, 25.0, 25.0, 25.0],
        "upper_force_thresholds_acceleration": [40.0, 40.0, 40.0, 35.0, 35.0, 35.0]
    },
    
    # 敏感碰撞行为设置（降低阈值以提高碰撞检测敏感度）
    "sensitive": {
    },
    
    # 强健碰撞行为设置（提高阈值以降低碰撞检测敏感度）
    "robust": {
        "lower_torque_thresholds_nominal": [50.0, 50.0, 44.0, 40.0, 38.0, 34.0, 28.0],
        "upper_torque_thresholds_nominal": [50.0, 50.0, 44.0, 40.0, 38.0, 34.0, 28.0],
        "lower_torque_thresholds_acceleration": [50.0, 50.0, 44.0, 40.0, 38.0, 34.0, 28.0],
        "upper_torque_thresholds_acceleration": [70.0, 70.0, 64.0, 60.0, 58.0, 54.0, 48.0],
        "lower_force_thresholds_nominal": [60.0, 60.0, 60.0, 50.0, 50.0, 50.0],
        "upper_force_thresholds_nominal": [80.0, 80.0, 80.0, 70.0, 70.0, 70.0],
        "lower_force_thresholds_acceleration": [60.0, 60.0, 60.0, 50.0, 50.0, 50.0],
        "upper_force_thresholds_acceleration": [80.0, 80.0, 80.0, 70.0, 70.0, 70.0]
    },
    
    # 精确操作任务设置（适用于需要精确操作的任务）
    "precise": {
    },
    
    # 力量任务设置（适用于需要更大力量的任务，如推动物体）
    "force": {
        # ref: https://github.com/frankaemika/franka_ros/issues/286
        "lower_torque_thresholds_nominal": [104.0, 104.0, 96.0, 96.0, 84.0, 72.0, 64.0],
        "upper_torque_thresholds_nominal": [104.0, 104.0, 96.0, 96.0, 84.0, 72.0, 64.0],
        "lower_torque_thresholds_acceleration": [104.0, 104.0, 96.0, 96.0, 84.0, 72.0, 64.0],
        "upper_torque_thresholds_acceleration": [104.0, 104.0, 96.0, 96.0, 84.0, 72.0, 64.0],
        "lower_force_thresholds_nominal": [80.0, 80.0, 80.0, 100.0, 100.0, 100.0],
        "upper_force_thresholds_nominal": [80.0, 80.0, 80.0, 100.0, 100.0, 100.0],
        "lower_force_thresholds_acceleration": [80.0, 80.0, 80.0, 100.0, 100.0, 100.0],
        "upper_force_thresholds_acceleration": [80.0, 80.0, 80.0, 100.0, 100.0, 100.0]
    }
}

def get_collision_behavior(behavior_type="default"):
    """
    获取指定类型的碰撞行为配置
    
    Args:
        behavior_type (str): 碰撞行为类型 ('default', 'sensitive', 'robust', 'precise', 'force')
        
    Returns:
        dict: 碰撞行为配置字典
    """
    if behavior_type in COLLISION_BEHAVIORS:
        return COLLISION_BEHAVIORS[behavior_type]
    else:
        # 如果指定的类型不存在，返回默认配置
        return COLLISION_BEHAVIORS["default"]