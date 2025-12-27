"""
异常处理
"""
import logging
from fastapi import Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


async def not_found_handler(request: Request, exc):
    """404异常处理"""
    logger.warning(f"404 错误 | {request.method} {request.url.path} | IP: {request.client.host if request.client else 'unknown'}")
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND,
        content={
            "error": "Not Found",
            "message": f"Path '{request.url.path}' not found",
            "available_endpoints": [
                "/",
                "/health",
                "/rerank",
                "/v2/rerank"
            ]
        }
    )


async def global_exception_handler(request: Request, exc: Exception):
    """全局异常处理"""
    logger.error(f"未处理异常 | {request.method} {request.url.path} | IP: {request.client.host if request.client else 'unknown'} | 错误: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal Server Error",
            "message": "An unexpected error occurred",
            "path": request.url.path
        }
    )


async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """请求验证异常处理"""
    try:
        body = await request.body()
        logger.error(f"422 请求体: {body.decode('utf-8')}")
    except Exception as e:
        logger.error(f"无法获取请求体: {e}")
    logger.error(f"422 校验失败: {exc}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": exc.errors(), "body": exc.body}
    )

