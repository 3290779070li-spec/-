"""测试搜索功能"""
import requests
import json

print("=" * 50)
print("测试 SearXNG 搜索（指定国内引擎）")
print("=" * 50)
try:
    resp = requests.get(
        "http://localhost:8888/search",
        params={
            "q": "今天新闻",
            "format": "json",
            "engines": "baidu,bing,sogou,360search",
        },
        timeout=30,
    )
    data = resp.json()
    results = data.get("results", [])
    print(f"SearXNG 搜索结果数: {len(results)}")
    for r in results[:5]:
        print(f"  - [{r.get('engine','?')}] {r.get('title', '无标题')[:60]}")
except Exception as e:
    print(f"SearXNG 搜索失败: {e}")

print()
print("=" * 50)
print("测试后端 API 聊天接口（新闻搜索）")
print("=" * 50)
try:
    payload = {
        "message": "今天有什么科技新闻？",
        "session_id": "test123",
        "model_type": "ollama",
        "model_name": "qwen3:8b",
    }
    resp3 = requests.post("http://localhost:8000/api/chat", json=payload, timeout=120)
    if resp3.status_code == 200:
        data3 = resp3.json()
        response = data3.get("response", "")
        sources = data3.get("sources", [])
        thinking = data3.get("thinking_steps", [])
        print(f"响应长度: {len(response)} 字符")
        print(f"来源: {sources}")
        print(f"思考步骤: {thinking}")
        print()
        print("响应内容:")
        print(response[:500])
    else:
        print(f"错误 {resp3.status_code}: {resp3.text}")
except Exception as e:
    print(f"聊天接口失败: {e}")

print()
print("=" * 50)
print("测试后端 API 聊天接口（普通搜索）")
print("=" * 50)
try:
    payload = {
        "message": "搜索一下什么是量子计算",
        "session_id": "test456",
        "model_type": "ollama",
        "model_name": "qwen3:8b",
    }
    resp4 = requests.post("http://localhost:8000/api/chat", json=payload, timeout=120)
    if resp4.status_code == 200:
        data4 = resp4.json()
        response = data4.get("response", "")
        sources = data4.get("sources", [])
        print(f"响应长度: {len(response)} 字符")
        print(f"来源: {sources}")
        print()
        print("响应内容:")
        print(response[:500])
    else:
        print(f"错误 {resp4.status_code}: {resp4.text}")
except Exception as e:
    print(f"聊天接口失败: {e}")
