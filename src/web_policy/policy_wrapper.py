"""Policy 包装器，用于适配现有的 policy 对象。"""
import logging
from typing import Any, Callable, Dict, Optional

from .base_policy import BasePolicy

logger = logging.getLogger(__name__)


class PolicyWrapper(BasePolicy):
    """
    包装现有的 policy 对象，使其符合 BasePolicy 接口。
    
    适用场景：
    - 你已有一个训练好的 policy，但它没有继承 BasePolicy
    - policy 的推理方法不叫 infer，而是其他名字如 predict, forward 等
    - 需要对输入输出进行转换
    
    使用示例:
        ```python
        # 场景1: 简单包装
        wrapped = PolicyWrapper(my_policy, infer_method="predict")
        
        # 场景2: 带输入输出转换
        def preprocess(obs):
            obs["images"] = obs["images"] / 255.0  # 归一化
            return obs
        
        def postprocess(output):
            return {"actions": output["action"], "state": output["state"]}
        
        wrapped = PolicyWrapper(
            policy=my_policy,
            infer_method="forward",
            input_transform=preprocess,
            output_transform=postprocess,
            metadata={"model": "my_model_v1", "version": "1.0"}
        )
        ```
    """
    
    def __init__(
        self,
        policy: Any,
        infer_method: str = "infer",
        input_transform: Optional[Callable[[Dict], Dict]] = None,
        output_transform: Optional[Callable[[Any], Dict]] = None,
        metadata: Optional[Dict] = None,
    ):
        """
        初始化 PolicyWrapper。
        
        Args:
            policy: 要包装的 policy 对象
            infer_method: policy 的推理方法名，默认 "infer"
            input_transform: 输入预处理函数，接收观测字典并返回处理后的观测
            output_transform: 输出后处理函数，接收推理结果并返回标准格式的字典
            metadata: Policy 的元数据信息
        """
        self._policy = policy
        self._infer_method_name = infer_method
        self._input_transform = input_transform
        self._output_transform = output_transform
        self._metadata = metadata or {}
        
        # 获取推理方法
        if not hasattr(policy, infer_method):
            raise AttributeError(
                f"Policy 对象没有 '{infer_method}' 方法。"
                f"可用方法: {[m for m in dir(policy) if not m.startswith('_')]}"
            )
        
        self._infer_fn = getattr(policy, infer_method)
        logger.info(f"✅ PolicyWrapper 已创建，使用推理方法: {infer_method}")
    
    def infer(self, obs: Dict) -> Dict:
        """
        执行推理。
        
        Args:
            obs: 观测数据字典
            
        Returns:
            包含动作的字典
        """
        # 输入转换
        if self._input_transform:
            obs = self._input_transform(obs)
        
        # 执行推理
        output = self._infer_fn(obs)
        
        # 输出转换
        if self._output_transform:
            output = self._output_transform(output)
        
        # 确保输出包含必要的字段
        if not isinstance(output, dict):
            raise TypeError(
                f"推理输出必须是字典类型，但得到 {type(output)}。"
                "请提供 output_transform 函数来转换输出格式。"
            )
        
        if "actions" not in output:
            logger.warning("推理输出中没有 'actions' 字段，这可能导致客户端无法正常工作。")
        
        return output
    
    def reset(self) -> None:
        """重置 policy 状态。"""
        if hasattr(self._policy, "reset"):
            self._policy.reset()
    
    @property
    def metadata(self) -> Dict:
        """返回 policy 元数据。"""
        return self._metadata
