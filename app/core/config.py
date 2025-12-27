"""
应用配置文件
"""
import os
import platform
from pathlib import Path
from typing import Optional

# 项目根目录
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# 模型配置
class ModelConfig:
    """模型配置"""
    # 自动判断操作系统，设置模型路径
    if platform.system().lower().startswith("win"):
        MODEL_PATH = os.getenv("BGE_RERANK_MODEL_PATH", r"D:\backup\models\BAAI\bge-reranker-base\model.onnx")
        TOKENIZER_PATH = os.getenv("BGE_RERANK_TOKENIZER_PATH", r"D:\backup\models\BAAI\bge-reranker-base")
    else:
        MODEL_PATH = os.getenv(
            "BGE_RERANK_MODEL_PATH",
            "/app/models/bge-reranker-base/model.onnx"
        )
        TOKENIZER_PATH = os.getenv(
            "BGE_RERANK_TOKENIZER_PATH",
            "/app/models/bge-reranker-base"
        )


# 服务配置
class ServiceConfig:
    """服务配置"""
    # 模型推理配置
    MAX_SEQUENCE_LENGTH = int(os.getenv("BGE_RERANK_MAX_SEQUENCE_LENGTH", "512"))
    
    # ONNX Runtime配置
    ONNX_INTER_OP_NUM_THREADS = int(os.getenv("BGE_RERANK_ONNX_INTER_OP_THREADS", "1"))
    ONNX_LOG_SEVERITY_LEVEL = int(os.getenv("BGE_RERANK_ONNX_LOG_LEVEL", "3"))
    
    # HIP索引（用于ROCM GPU）
    HIP_INDEX = int(os.getenv("BGE_RERANK_HIP_INDEX", "0"))


# 服务器配置
class ServerConfig:
    """服务器配置"""
    HOST = os.getenv("BGE_RERANK_HOST", "0.0.0.0")
    PORT = int(os.getenv("BGE_RERANK_PORT", "7860"))
    RELOAD = os.getenv("BGE_RERANK_RELOAD", "false").lower() == "true"
    WORKERS = int(os.getenv("BGE_RERANK_WORKERS", "1"))
    TIMEOUT_KEEP_ALIVE = int(os.getenv("BGE_RERANK_TIMEOUT_KEEP_ALIVE", "300"))
    LOG_LEVEL = os.getenv("BGE_RERANK_LOG_LEVEL", "INFO")


# ONNX Runtime Provider配置
class ProviderConfig:
    """ONNX Runtime Provider配置"""
    @staticmethod
    def get_providers(hip_index: int = 0):
        """获取可用的执行提供者"""
        try:
            import onnxruntime as ort
        except ImportError:
            # 如果onnxruntime未安装，返回空列表（会在运行时处理）
            return ['CPUExecutionProvider']
        available_providers = ort.get_available_providers()
        
        # 优先使用ROCM（AMD GPU），否则使用CPU
        if 'ROCMExecutionProvider' in available_providers:
            return [('ROCMExecutionProvider', {'device_id': hip_index})]
        elif 'CUDAExecutionProvider' in available_providers:
            return [('CUDAExecutionProvider', {'device_id': hip_index})]
        else:
            return ['CPUExecutionProvider']

