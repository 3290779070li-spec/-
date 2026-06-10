"""Test SearXNG categories."""
import requests

# Test 1: SearXNG with categories=news
print("=== Test 1: categories=news ===")
resp = requests.get(
    "http://localhost:8888/search",
    params={"q": "中国", "format": "json", "categories": "news"},
    headers={"User-Agent": "Test/1.0"},
    timeout=15,
)
data = resp.json()
print(f"Results: {len(data.get('results', []))}")
print(f"Categories: {data.get('categories', [])}")

print()

# Test 2: SearXNG without categories (general search)
print("=== Test 2: general search ===")
resp = requests.get(
    "http://localhost:8888/search",
    params={"q": "中国 新闻 2026", "format": "json"},
    headers={"User-Agent": "Test/1.0"},
    timeout=15,
)
data = resp.json()
results = data.get("results", [])
print(f"Results: {len(results)}")
for r in results[:5]:
    print(f"  - {r.get('title', '')[:60]} | engine: {r.get('engine', '')} | cat: {r.get('category', '')}")

print()

# Test 3: Check what engines are available
print("=== Test 3: Check engines config ===")
resp = requests.get(
    "http://localhost:8888/search",
    params={"q": "test", "format": "json"},
    headers={"User-Agent": "Test/1.0"},
    timeout=15,
)
data = resp.json()
print(f"Engines used: {data.get('engines', [])}")
print(f"Engine errors: {data.get('engine_errors', [])}")
