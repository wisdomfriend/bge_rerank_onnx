# BGE Reranker ONNX FastAPI Service

基于 BGE (BAAI General Embedding) Reranker 模型构建的高性能文本重排序服务，使用 FastAPI 提供 RESTful 接口，支持 ONNX 模型的推理加速。

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115.7-green.svg)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.20.1-orange.svg)

![swagger](images/swagger.png)

## 项目结构

```
bge_rerank_onnx/
├── app/                    # 应用主目录
│   ├── api/               # API路由
│   │   ├── endpoints/    # API端点
│   │   └── routes.py      # 路由注册
│   ├── core/              # 核心模块
│   │   ├── config.py      # 配置管理
│   │   ├── exceptions.py  # 异常处理
│   │   ├── lifespan.py    # 生命周期管理
│   │   ├── logging_config.py  # 日志配置
│   │   └── middleware.py  # 中间件
│   ├── models/            # 数据模型
│   │   └── schemas.py     # Pydantic模型
│   ├── services/          # 业务逻辑
│   │   └── rerank_service.py  # Rerank服务
│   └── main.py            # FastAPI应用入口
├── scripts/               # 脚本目录
├── docs/                  # 文档目录
├── logs/                  # 日志目录
├── Dockerfile             # Docker镜像构建文件
├── docker-compose.yml     # Docker Compose配置
├── docker-entrypoint.sh   # Docker入口脚本
├── requirements.txt       # Python依赖
├── run.py                 # 启动脚本
└── README.md              # 项目文档
```

## 快速开始

### 1. 环境要求

- Python 3.11+
- ONNX Runtime 1.20.1+
- 模型文件（ONNX格式）和 Tokenizer 文件

### 2. 安装依赖

```bash
# 创建虚拟环境（推荐）
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 安装依赖
pip install -r requirements.txt
```

### 3. 模型准备

确保模型文件位于以下路径：
- ONNX模型文件：`D:\backup\models\BAAI\bge-reranker-base\model.onnx`
- Tokenizer目录：`D:\backup\models\BAAI\bge-reranker-base`

或者通过环境变量配置模型路径。

**模型下载地址：**
- 魔搭社区（ModelScope）：https://www.modelscope.cn/models/BAAI/bge-reranker-base/summary
- Hugging Face：https://huggingface.co/BAAI/bge-reranker-base

### 4. 配置环境变量

```bash
# 模型配置
BGE_RERANK_MODEL_PATH=D:\backup\models\BAAI\bge-reranker-base\model.onnx
BGE_RERANK_TOKENIZER_PATH=D:\backup\models\BAAI\bge-reranker-base

# 服务配置
BGE_RERANK_HOST=0.0.0.0
BGE_RERANK_PORT=7860
BGE_RERANK_LOG_LEVEL=INFO

# ONNX配置
BGE_RERANK_MAX_SEQUENCE_LENGTH=512
BGE_RERANK_HIP_INDEX=0
```

### 5. 启动服务

#### 开发环境（使用 uvicorn）

```bash
python run.py
```

#### 生产环境（使用 gunicorn）

```bash
gunicorn -w 4 -k uvicorn.workers.UvicornWorker \
    --bind 0.0.0.0:7860 \
    --timeout 300 \
    app.main:app
```

### 6. 测试服务

```bash
# 访问Swagger文档
http://localhost:7860/docs

# 健康检查
curl http://localhost:7860/health
```

## Docker 部署

### 1. 构建镜像

```bash
docker build -t bge-reranker:latest .
```

### 2. 运行容器

```bash
docker run -d \
    -p 7860:7860 \
    -v $(pwd)/models:/app/models:ro \
    -v $(pwd)/logs:/app/logs \
    -e BGE_RERANK_MODEL_PATH=/app/models/bge-reranker-base/model.onnx \
    -e BGE_RERANK_TOKENIZER_PATH=/app/models/bge-reranker-base \
    bge-reranker:latest
```

### 3. 使用 Docker Compose

```bash
# 确保模型文件在 ./models 目录下
docker-compose up -d
```

## API 文档

### 1. 健康检查

```bash
GET /health
```

响应示例：
```json
{
  "status": "healthy",
  "model": "bge-reranker-base"
}
```

### 2. Rerank接口（Cohere兼容）

> **注意**：此接口兼容 [Cohere Rerank API](https://docs.cohere.com/api-reference/rerank) 的请求和响应格式。

```bash
POST /rerank
```

**请求参数：**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `model` | `string` | 是 | 模型标识符 |
| `query` | `string` | 是 | 查询文本 |
| `documents` | `array of strings` | 是 | 要重排序的文档列表 |
| `top_n` | `integer` | 否 | 返回前N个结果，默认返回全部 |

**请求示例：**

```json
{
  "model": "bge-reranker-base",
  "query": "什么是人工智能？",
  "documents": [
    "AI是机器学习的分支",
    "人工智能是计算机科学领域",
    "AI可以模拟人类智能"
  ],
  "top_n": 2
}
```

**响应示例：**

```json
{
  "results": [
    {
      "index": 1,
      "relevance_score": 0.9876
    },
    {
      "index": 0,
      "relevance_score": 0.9234
    }
  ],
  "id": "rerank-abc123...",
  "meta": {
    "api_version": {"version": "2", "is_experimental": false},
    "billed_units": {"search_units": 1}
  }
}
```

## 使用示例

### Python 示例

```python
import requests

# Rerank接口（Cohere兼容）
response = requests.post(
    "http://localhost:7860/rerank",
    json={
        "model": "bge-reranker-base",
        "query": "介绍一下北京",
        "documents": [
            "北京是中国的首都，历史悠久。",
            "南京是江苏省省会。",
            "这是一句话测试。",
            "我喜欢北京这个城市。"
        ],
        "top_n": 3
    }
)
result = response.json()
for item in result["results"]:
    print(f"索引: {item['index']} 分数: {item['relevance_score']:.4f}")
```

### JavaScript 示例

```javascript
// 使用fetch API
async function rerank(query, documents, topN = 5) {
    const response = await fetch('http://localhost:7860/rerank', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            model: "bge-reranker-base",
            query: query,
            documents: documents,
            top_n: topN
        })
    });
    
    const result = await response.json();
    return result.results;
}
```

## 配置说明

### 环境变量

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `BGE_RERANK_MODEL_PATH` | ONNX模型文件路径 | `D:\backup\models\BAAI\bge-reranker-base\model.onnx` (Windows) |
| `BGE_RERANK_TOKENIZER_PATH` | Tokenizer目录路径 | `D:\backup\models\BAAI\bge-reranker-base` (Windows) |
| `BGE_RERANK_HOST` | 服务监听地址 | `0.0.0.0` |
| `BGE_RERANK_PORT` | 服务端口 | `7860` |
| `BGE_RERANK_MAX_SEQUENCE_LENGTH` | 最大序列长度 | `512` |
| `BGE_RERANK_LOG_LEVEL` | 日志级别 | `INFO` |
| `BGE_RERANK_HIP_INDEX` | ROCM GPU设备索引 | `0` |
| `BGE_RERANK_WORKERS` | Gunicorn工作进程数 | `1` |

## 性能优化

### GPU 加速

如果系统支持 GPU，ONNX Runtime 会自动使用 GPU 加速：

- **CUDA**: 自动检测并使用 `CUDAExecutionProvider`
- **ROCM**: 自动检测并使用 `ROCMExecutionProvider`

### 批量处理优化

- 支持批量文档重排序，提高处理效率
- 建议单次请求文档数量不超过100个

## 故障排除

### 常见问题

1. **模型加载失败**
   - 检查模型文件路径是否正确
   - 确认 tokenizer 目录存在且包含必要文件
   - 查看日志获取详细错误信息

2. **GPU 不可用**
   - 确认 GPU 驱动正确安装
   - 查看日志中的 providers 信息

3. **内存不足**
   - 减少批量处理的文档数量
   - 减少 `BGE_RERANK_WORKERS` 数量

## 许可证

本项目基于 MIT 许可证开源。

## 贡献

欢迎提交 Issue 和 Pull Request 来改进这个项目。

## 相关文档

- [关于 Cohere](docs/cohere.md) - 了解 Cohere 公司及其 Rerank API

## 参考资源

- [BGE Model](https://github.com/FlagOpen/FlagEmbedding)
- [BGE Reranker Base - 魔搭社区](https://www.modelscope.cn/models/BAAI/bge-reranker-base/summary)
- [BGE Reranker Base - Hugging Face](https://huggingface.co/BAAI/bge-reranker-base)
- [Cohere API 文档](https://docs.cohere.com/api-reference)
- [Cohere Rerank API 接口文档](https://docs.cohere.com/api-reference/rerank)
- [ONNX Runtime](https://onnxruntime.ai/)
- [FastAPI](https://fastapi.tiangolo.com/)

