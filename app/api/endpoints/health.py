"""
健康检查端点
"""
import logging
from fastapi import HTTPException
from app.core.lifespan import get_rerank_model

logger = logging.getLogger(__name__)


async def root():
    """根端点"""
    return {
        "message": "BGE Reranker API",
        "version": "2.0",
        "endpoints": [
            "/rerank",
            "/v2/rerank",
            "/health"
        ]
    }


async def health_check():
    """健康检查端点"""
    rerank_model = get_rerank_model()
    if rerank_model is None:
        raise HTTPException(503, "Model not initialized")
    return {"status": "healthy", "model": "bge-reranker-base"}

