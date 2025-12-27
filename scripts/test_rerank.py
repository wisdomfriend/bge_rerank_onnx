"""
测试Rerank服务脚本
"""
import requests

def test_v2_rerank():
    """测试V2接口"""
    url = "http://localhost:7860/v2/rerank"
    data = {
        "query": "介绍一下北京",
        "docs": [
            "北京是中国的首都，历史悠久。",
            "南京是江苏省省会。",
            "这是一句话测试。",
            "我喜欢北京这个城市。"
        ],
        "top_k": 3
    }
    
    print("=" * 50)
    print("测试 V2 Rerank 接口")
    print(f"查询: {data['query']}")
    print("=" * 50)
    
    response = requests.post(url, json=data)
    response.raise_for_status()
    results = response.json()["results"]
    
    print(f"\n返回了 {len(results)} 个结果:\n")
    for i, item in enumerate(results, 1):
        print(f"{i}. 分数: {item['score']:.4f}")
        print(f"   内容: {item['doc']}\n")
    
    print(f"处理时间: {response.json().get('processing_time', 'N/A')}s")


def test_v1_rerank():
    """测试V1接口（Cohere兼容）"""
    url = "http://localhost:7860/v1/rerank"
    data = {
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
    
    print("=" * 50)
    print("测试 V1 Rerank 接口（Cohere兼容）")
    print(f"查询: {data['query']}")
    print("=" * 50)
    
    response = requests.post(url, json=data)
    response.raise_for_status()
    result = response.json()
    
    print(f"\n返回了 {len(result['results'])} 个结果:\n")
    for i, item in enumerate(result['results'], 1):
        doc_index = item['index']
        print(f"{i}. 索引: {doc_index} | 分数: {item['relevance_score']:.4f}")
        print(f"   内容: {data['documents'][doc_index]}\n")
    
    print(f"请求ID: {result['id']}")


def test_health():
    """测试健康检查"""
    url = "http://localhost:7860/health"
    
    print("=" * 50)
    print("测试健康检查接口")
    print("=" * 50)
    
    response = requests.get(url)
    response.raise_for_status()
    result = response.json()
    
    print(f"状态: {result['status']}")
    print(f"模型: {result['model']}")


if __name__ == "__main__":
    try:
        test_health()
        print("\n")
        test_v2_rerank()
        print("\n")
        test_v1_rerank()
    except requests.exceptions.RequestException as e:
        print(f"请求失败: {e}")
        print("请确保服务已启动并运行在 http://localhost:7860")

