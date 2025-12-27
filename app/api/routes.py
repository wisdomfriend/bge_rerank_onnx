"""
API路由注册
"""
from fastapi import APIRouter
from app.api.endpoints import health, rerank

# 创建路由
api_router = APIRouter()

# 注册健康检查路由
api_router.add_api_route("/", health.root, methods=["GET"], tags=["health"])
api_router.add_api_route("/health", health.health_check, methods=["GET"], tags=["health"])

# 注册Rerank路由
api_router.add_api_route("/v2/rerank", rerank.rerank_endpoint_v2, methods=["POST"], tags=["rerank"])
# cohere风格接口
api_router.add_api_route("/rerank", rerank.rerank_endpoint_v1, methods=["POST"], tags=["rerank"])

