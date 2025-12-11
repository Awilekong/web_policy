"""Policy 记录器，用于调试和分析。

这个功能参考自 OpenPI 项目的 PolicyRecorder。
简化实现，不依赖 flax。
"""

import logging
import pathlib
from typing import Dict

import numpy as np

from .base_policy import BasePolicy

logger = logging.getLogger(__name__)


class PolicyRecorder(BasePolicy):
    """记录 policy 的输入输出行为到磁盘，用于调试和分析。
    
    使用示例:
        ```python
        from web_policy import PolicyRecorder, WebSocketPolicyServer
        
        policy = MyPolicy()
        recorded_policy = PolicyRecorder(policy, record_dir="policy_records")
        
        server = WebSocketPolicyServer(recorded_policy, port=8000)
        server.serve_forever()
        ```
    
    每次调用 infer() 时，会将输入和输出保存为 .npz 文件。
    """
    
    def __init__(self, policy: BasePolicy, record_dir: str):
        """
        初始化 PolicyRecorder。
        
        Args:
            policy: 要记录的 policy 对象
            record_dir: 记录文件保存目录
        """
        self._policy = policy
        
        logger.info(f"📝 Policy 记录器已启用，保存到: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0
    
    def infer(self, obs: Dict) -> Dict:
        """
        执行推理并记录输入输出。
        
        Args:
            obs: 观测数据
            
        Returns:
            推理结果
        """
        # 执行推理
        results = self._policy.infer(obs)
        
        # 保存输入输出
        try:
            output_path = self._record_dir / f"step_{self._record_step:06d}.npz"
            
            # 准备保存的数据
            save_data = {
                "inputs": obs,
                "outputs": results,
            }
            
            # 使用 npz 格式保存（支持嵌套字典）
            np.savez(output_path, **self._flatten_dict(save_data))
            
            self._record_step += 1
            
            if self._record_step % 100 == 0:
                logger.info(f"📊 已记录 {self._record_step} 步")
                
        except Exception as e:
            logger.warning(f"⚠️  记录失败 (step {self._record_step}): {e}")
        
        return results
    
    def reset(self) -> None:
        """重置 policy。"""
        if hasattr(self._policy, "reset"):
            self._policy.reset()
    
    @property
    def metadata(self) -> Dict:
        """返回 policy 元数据。"""
        if hasattr(self._policy, "metadata"):
            return self._policy.metadata
        return {}
    
    @staticmethod
    def _flatten_dict(d: Dict, parent_key: str = "", sep: str = "/") -> Dict:
        """
        展平嵌套字典，用于保存到 npz 文件。
        
        Args:
            d: 要展平的字典
            parent_key: 父键名
            sep: 键名分隔符
            
        Returns:
            展平后的字典
        """
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(PolicyRecorder._flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)
    
    @staticmethod
    def load_record(record_path: str) -> Dict:
        """
        加载保存的记录文件。
        
        Args:
            record_path: 记录文件路径
            
        Returns:
            包含 inputs 和 outputs 的字典
        """
        data = np.load(record_path, allow_pickle=True)
        
        # 重建嵌套结构
        result = {}
        for key, value in data.items():
            keys = key.split("/")
            current = result
            for k in keys[:-1]:
                if k not in current:
                    current[k] = {}
                current = current[k]
            current[keys[-1]] = value
        
        return result
