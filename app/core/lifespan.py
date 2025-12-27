"""
应用生命周期管理
"""
import time
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.core.config import ModelConfig, ServiceConfig, ProviderConfig
from app.services.rerank_service import RerankModel

logger = logging.getLogger(__name__)

# 全局变量存储模型
rerank_model = None


def get_rerank_model():
    """获取rerank模型实例"""
    global rerank_model
    return rerank_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global rerank_model
    
    logger.info("Initializing rerank model...")
    start_time = time.time()
    
    try:
        rerank_model = RerankModel(
            model_path=ModelConfig.MODEL_PATH,
            tokenizer_path=ModelConfig.TOKENIZER_PATH,
            providers=ProviderConfig.get_providers(ServiceConfig.HIP_INDEX),
            inter_op_num_threads=ServiceConfig.ONNX_INTER_OP_NUM_THREADS,
            log_severity_level=ServiceConfig.ONNX_LOG_SEVERITY_LEVEL
        )
        logger.info(f"Model loaded in {time.time() - start_time:.2f}s")
    except Exception as e:
        logger.exception(f"Model initialization failed: {str(e)}")
        raise
    
    yield
    
    # 清理资源
    if rerank_model is not None:
        del rerank_model
        rerank_model = None
        logger.info("Model resources released")

