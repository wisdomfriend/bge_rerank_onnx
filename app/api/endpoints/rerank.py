"""
Rerank端点
"""
import time
import uuid
import asyncio
import logging
from fastapi import HTTPException
from app.core.lifespan import get_rerank_model
from app.models.schemas import (
    RerankRequest,
    CohereRerankRequest
)
from app.core.config import ServiceConfig

logger = logging.getLogger(__name__)


def _process_rerank_request(query: str, docs: list, top_k: int):
    """处理重排序请求的通用函数"""
    start_time = time.time()
    rerank_model = get_rerank_model()

    if not docs or not query:
        raise HTTPException(400, "Query and docs must not be empty.")

    if rerank_model is None:
        raise HTTPException(500, "Model not initialized")

    try:
        logits = rerank_model.rerank(query, docs, max_length=ServiceConfig.MAX_SEQUENCE_LENGTH)
        reranked = sorted(zip(docs, logits), key=lambda x: x[1], reverse=True)
        results = [
            {"doc": doc, "score": float(score)}
            for doc, score in reranked[:top_k]
        ]
    except Exception as e:
        logger.error(f"Inference error: {str(e)}")
        raise HTTPException(500, f"Inference error: {str(e)}")

    total_time = time.time() - start_time
    logger.info(
        f"Rerank done | 耗时: {total_time:.3f}s | 批量: {len(docs)} | top_k: {top_k}"
    )
    return results, total_time


async def rerank_endpoint_v2(request: RerankRequest):
    """V2 rerank endpoint"""
    results, total_time = await asyncio.to_thread(
        _process_rerank_request,
        request.query,
        request.docs,
        request.top_k
    )
    return {"results": results, "processing_time": round(total_time, 4)}

async def rerank_endpoint_v1(request: CohereRerankRequest):
    """V1 rerank endpoint (Cohere兼容)"""
    # 处理 top_n
    n = request.top_n if request.top_n is not None else len(request.documents)
    
    # 将同步阻塞操作放到线程池中执行
    results, total_time = await asyncio.to_thread(
        _process_rerank_request,
        request.query,
        request.documents,
        n
    )
    
    # 构建 Cohere 风格响应（这部分是轻量级操作，不需要异步）
    cohere_results = []
    for i, result in enumerate(results):
        cohere_results.append({
            "index": request.documents.index(result["doc"]),
            "relevance_score": result["score"]
        })
    
    response = {
        "results": cohere_results,
        "id": f"rerank-{uuid.uuid4().hex}",
        "meta": {
            "api_version": {"version": "2", "is_experimental": False},
            "billed_units": {"search_units": 1}
        }
    }
    return response


