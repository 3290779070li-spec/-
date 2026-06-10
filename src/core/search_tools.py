"""
Search tools for the chatbot.
Provides web search, news search, scientific paper search, article content
fetching, calculator, and other utility tools.

Each search function records which engine(s) were actually used,
so the frontend can display engine usage status.
"""
import logging
import json
import os
import re
import html
from typing import Optional, Type, List
from urllib.parse import urlparse
from langchain_core.tools import Tool
from langchain_community.tools import DuckDuckGoSearchRun
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ========== Configuration ==========

SEARXNG_BASE_URL = os.getenv("SEARXNG_BASE_URL", "http://localhost:8888")
SEARXNG_TIMEOUT = int(os.getenv("SEARXNG_TIMEOUT", "10"))
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "")

# ========== Engine Tracking ==========
# Module-level variable. chat() runs in a single thread via loop.run_in_executor,
# so this is safe. LangChain tool calls happen within the same thread.
_used_engines_set: set[str] = set()


def _reset_used_engines():
    """Reset the engine tracking list."""
    global _used_engines_set
    _used_engines_set = set()


def _mark_engine(engine_name: str):
    """Record that a specific engine was used."""
    _used_engines_set.add(engine_name)


def get_used_engines() -> list[str]:
    """Get the list of engines that were used in the last search."""
    return sorted(_used_engines_set)


# ========== All Available Engines (for frontend display) ==========

ALL_ENGINES = [
    {"id": "DuckDuckGo", "name": "DuckDuckGo", "icon": "🦆", "type": "通用搜索", "free": True},
    {"id": "SearXNG", "name": "SearXNG", "icon": "🔍", "type": "元搜索(本地)", "free": True},
    {"id": "NewsAPI", "name": "NewsAPI", "icon": "📰", "type": "新闻API", "free": False},
    {"id": "GoogleNewsRSS", "name": "Google News RSS", "icon": "📡", "type": "新闻RSS", "free": True},
    {"id": "SemanticScholar", "name": "Semantic Scholar", "icon": "🎓", "type": "学术搜索", "free": True},
    {"id": "arXiv", "name": "arXiv", "icon": "📐", "type": "预印本", "free": True},
    {"id": "CrossRef", "name": "CrossRef", "icon": "📖", "type": "学术引用", "free": True},
    {"id": "DirectFetch", "name": "网页抓取", "icon": "🌐", "type": "内容提取", "free": True},
    {"id": "Calculator", "name": "计算器", "icon": "🧮", "type": "工具", "free": True},
    {"id": "SystemClock", "name": "系统时钟", "icon": "🕐", "type": "工具", "free": True},
]


class SearchInput(BaseModel):
    query: str = Field(description="搜索查询关键词")

class FetchInput(BaseModel):
    url: str = Field(description="要获取内容的网页URL")


# ========== DuckDuckGo ==========

def _search_duckduckgo(query: str, max_results: int = 5) -> Optional[str]:
    """Search using DuckDuckGo (fast, no API key required)."""
    try:
        search = DuckDuckGoSearchRun()
        result = search.run(query)
        if result:
            _mark_engine("DuckDuckGo")
            return result[:3000]
        return f"未找到关于「{query}」的结果。"
    except Exception as e:
        logger.warning(f"DuckDuckGo search failed: {e}")
        return None


# ========== NewsAPI ==========

def _search_newsapi(query: str, max_results: int = 5) -> Optional[str]:
    """Search news using NewsAPI."""
    if not NEWSAPI_KEY:
        return None
    try:
        import requests
        for lang in ("zh", "en"):
            resp = requests.get(
                "https://newsapi.org/v2/everything",
                params={"q": query, "pageSize": max_results, "language": lang,
                        "sortBy": "publishedAt", "apiKey": NEWSAPI_KEY},
                timeout=10,
            )
            if resp.status_code == 200:
                articles = resp.json().get("articles", [])
                if articles:
                    _mark_engine("NewsAPI")
                    output = []
                    for i, a in enumerate(articles[:max_results], 1):
                        title = a.get("title", "无标题")
                        source = a.get("source", {}).get("name", "未知来源")
                        url = a.get("url", "")
                        description = a.get("description", "")
                        published = a.get("publishedAt", "")[:10]
                        output.append(
                            f"{i}. {title}\n"
                            f"   来源: {source} | 日期: {published}\n"
                            f"   链接: {url}\n"
                            f"   摘要: {description[:200]}"
                        )
                    return "\n\n".join(output)
    except Exception as e:
        logger.warning(f"NewsAPI search failed: {e}")
    return None


# ========== Google News RSS ==========

def _search_rss_news(query: str, max_results: int = 5) -> Optional[str]:
    """Search news using Google News RSS (fast, no API key, global sources)."""
    try:
        import feedparser
        from urllib.parse import quote_plus
    except ImportError:
        return None

    try:
        rss_urls = [
            f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=zh-CN&gl=CN&ceid=CN:zh-Hans",
            f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en",
        ]
        all_entries = []
        seen_titles = set()
        for rss_url in rss_urls:
            try:
                feed = feedparser.parse(rss_url)
                for entry in feed.entries[:max_results]:
                    title = entry.get("title", "")
                    if title and title not in seen_titles:
                        seen_titles.add(title)
                        link = entry.get("link", "")
                        published = entry.get("published", "")[:16]
                        summary = entry.get("summary", "")[:200]
                        summary = re.sub(r'<[^>]+>', '', summary)
                        source_name = entry.get("source", {}).get("title", "") or \
                                      urlparse(link).netloc.replace("www.", "")
                        all_entries.append({"title": title, "source": source_name,
                                           "date": published, "link": link, "summary": summary.strip()})
            except Exception:
                continue
        if not all_entries:
            return None
        _mark_engine("GoogleNewsRSS")
        output = []
        for i, e in enumerate(all_entries[:max_results], 1):
            date_str = f" | 日期: {e['date']}" if e['date'] else ""
            output.append(
                f"{i}. {e['title']}\n"
                f"   来源: {e['source']}{date_str}\n"
                f"   链接: {e['link']}\n"
                f"   摘要: {e['summary']}"
            )
        return "\n\n".join(output)
    except Exception as e:
        logger.warning(f"RSS news search failed: {e}")
        return None


# ========== SearXNG ==========

def _search_searxng(query: str, max_results: int = 5, category: str = "") -> Optional[str]:
    """Search using self-hosted SearXNG instance (LOCAL, SLOW). Only used as last resort."""
    try:
        import requests
        headers = {"User-Agent": "SearchChatbot/1.0"}
        params = {"q": query, "format": "json", "engines": "baidu,bing,sogou,360search"}
        if category:
            params["categories"] = category
            if category == "news":
                params["language"] = "zh-CN"
        resp = requests.get(f"{SEARXNG_BASE_URL}/search", params=params, headers=headers,
                           timeout=SEARXNG_TIMEOUT)
        if resp.status_code != 200:
            return None
        results = resp.json().get("results", [])
        if not results:
            return None
        _mark_engine("SearXNG")
        output = []
        for i, r in enumerate(results[:max_results], 1):
            title = r.get("title", "无标题")
            url = r.get("url", "")
            content = r.get("content", "")
            engine = r.get("engine", "")
            published = r.get("publishedDate", "")[:10] if category == "news" else ""
            date_str = f" | 日期: {published}" if published else ""
            output.append(f"{i}. {title}\n   来源: {engine}{date_str}\n   链接: {url}\n   摘要: {content[:200]}")
        return "\n\n".join(output)
    except Exception as e:
        logger.warning(f"SearXNG search failed: {e}")
        return None


# ========== Semantic Scholar ==========

def _search_semanticscholar(query: str, max_results: int = 5, sort_by_date: bool = False) -> Optional[str]:
    """Search via Semantic Scholar API. Free, no key, all disciplines, supports Chinese."""
    try:
        import requests
        params = {
            "query": query,
            "limit": max_results,
            "fields": "title,authors,year,externalIds,url,abstract,venue,publicationDate",
        }
        if sort_by_date:
            params["sort"] = "publicationDate:desc"
        resp = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params=params,
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        papers = resp.json().get("data", [])
        if not papers:
            return None
        _mark_engine("SemanticScholar")
        output = []
        for i, paper in enumerate(papers[:max_results], 1):
            title = paper.get("title", "无标题")
            authors_list = paper.get("authors", [])
            authors = ", ".join(a.get("name", "") for a in authors_list[:3])
            if len(authors_list) > 3:
                authors += " et al."
            year = paper.get("year", "")
            year_str = f" | 年份: {year}" if year else ""
            venue = paper.get("venue", "")
            venue_str = f" | 期刊/会议: {venue}" if venue else ""
            ext_ids = paper.get("externalIds", {})
            doi = ext_ids.get("DOI", "")
            arxiv_id = ext_ids.get("ArXiv", "")
            doi_str = f" | DOI: {doi}" if doi else ""
            arxiv_str = f" | arXiv: {arxiv_id}" if arxiv_id else ""
            paper_url = paper.get("url", "")
            abstract = (paper.get("abstract") or "")[:500]
            abstract_str = f"\n   摘要: {abstract.strip()}" if abstract.strip() else ""
            output.append(
                f"{i}. {title}\n   作者: {authors}{year_str}{venue_str}{doi_str}{arxiv_str}\n"
                f"   链接: {paper_url}{abstract_str}"
            )
        return "\n\n".join(output)
    except Exception as e:
        logger.warning(f"Semantic Scholar search failed: {e}")
        return None


# ========== arXiv ==========

def _search_arxiv(query: str, max_results: int = 5) -> Optional[str]:
    """Search papers on arXiv API."""
    try:
        import arxiv
    except ImportError:
        return None
    try:
        search = arxiv.Search(query=query, max_results=max_results, sort_by=arxiv.SortCriterion.Relevance)
        results = list(search.results())
        if not results:
            return None
        _mark_engine("arXiv")
        output = []
        for i, paper in enumerate(results[:max_results], 1):
            authors = ", ".join(a.name for a in paper.authors[:3])
            if len(paper.authors) > 3:
                authors += " et al."
            output.append(
                f"{i}. {paper.title}\n   作者: {authors}\n"
                f"   发表: {paper.published.strftime('%Y-%m-%d')}\n"
                f"   分类: {', '.join(paper.categories[:3])}\n"
                f"   链接: {paper.entry_id}\n   摘要: {paper.summary[:500].strip()}"
            )
        return "\n\n".join(output)
    except Exception as e:
        logger.warning(f"arXiv search failed: {e}")
        return None


# ========== CrossRef ==========

def _search_crossref(query: str, max_results: int = 5, sort_by_date: bool = False) -> Optional[str]:
    """Search papers via CrossRef API (all academic disciplines)."""
    try:
        import requests
        sort_mode = "published" if sort_by_date else "relevance"
        resp = requests.get(
            "https://api.crossref.org/works",
            params={"query": query, "rows": max_results, "sort": sort_mode, "order": "desc"},
            headers={"User-Agent": "SearchChatbot/1.0"},
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        items = resp.json().get("message", {}).get("items", [])
        if not items:
            return None
        _mark_engine("CrossRef")
        output = []
        for i, item in enumerate(items[:max_results], 1):
            title = item.get("title", ["无标题"])[0]
            authors_list = item.get("author", [])
            authors = ", ".join(f"{a.get('given', '')} {a.get('family', '')}" for a in authors_list[:3]) if authors_list else "未知"
            if len(authors_list) > 3:
                authors += " et al."
            published = item.get("published-print", {}).get("date-parts", [[None]])[0]
            pub_date = f"{published[0]}" if published and published[0] else ""
            pub_year = f" | 年份: {pub_date}" if pub_date else ""
            container = item.get("container-title", [""])[0] if item.get("container-title") else ""
            journal = f" | 期刊: {container}" if container else ""
            doi = item.get("DOI", "")
            doi_str = f" | DOI: {doi}" if doi else ""
            url = f"https://doi.org/{doi}" if doi else ""
            output.append(f"{i}. {title}\n   作者: {authors}{pub_year}{journal}{doi_str}\n   链接: {url}")
        return "\n\n".join(output)
    except Exception as e:
        logger.warning(f"CrossRef search failed: {e}")
        return None


# ========== Web Page Content Fetcher ==========

def _fetch_page_content(url: str, max_length: int = 5000) -> str:
    """Fetch and extract readable text content from a web page."""
    try:
        import requests
        from bs4 import BeautifulSoup
    except ImportError:
        return f"需要安装 beautifulsoup4: uv add beautifulsoup4"
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }
        resp = requests.get(url, headers=headers, timeout=15)
        resp.encoding = resp.apparent_encoding or 'utf-8'
        if resp.status_code != 200:
            return f"无法访问页面 (HTTP {resp.status_code})"
        soup = BeautifulSoup(resp.text, 'lxml')
        for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'aside', 'iframe', 'noscript', 'form']):
            tag.decompose()
        content = None
        for selector in ['article', 'main', '[role="main"]', '.post-content',
                         '.article-content', '.entry-content', '.content',
                         '#content', '#article', '#main-content']:
            content = soup.select_one(selector)
            if content and len(content.get_text(strip=True)) > 200:
                break
        if not content:
            content = soup.find('body') or soup
        text = content.get_text(separator='\n', strip=True)
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        text = '\n'.join(lines)
        title = soup.title.string if soup.title and soup.title.string else ""
        if len(text) > max_length:
            text = text[:max_length] + "\n\n...[内容已截断]"
        _mark_engine("DirectFetch")
        return (title + "\n\n" + text) if title else text
    except requests.exceptions.Timeout:
        return "获取页面内容超时（15秒）"
    except requests.exceptions.ConnectionError:
        return f"无法连接到 {urlparse(url).netloc}"
    except Exception as e:
        return f"获取页面内容失败: {str(e)}"


# ========== High-level Search Functions ==========

def web_search(query: str, max_results: int = 5) -> str:
    """Web search: DuckDuckGo (fast) -> SearXNG (slow fallback)"""
    logger.info(f"web_search: {query}")
    result = _search_duckduckgo(query, max_results)
    if result:
        return result
    result = _search_searxng(query, max_results)
    if result:
        return result
    return f"[搜索服务暂时不可用] 无法获取关于「{query}」的信息。"


def news_search(query: str, max_results: int = 5) -> str:
    """
    News search with global coverage.
    Priority: NewsAPI -> Google News RSS -> DuckDuckGo -> SearXNG
    """
    logger.info(f"news_search: {query}")
    result = _search_newsapi(query, max_results)
    if result:
        return result
    result = _search_rss_news(query, max_results)
    if result:
        return result
    result = _search_duckduckgo(f"{query} 新闻 最新", max_results)
    if result:
        return result
    result = _search_searxng(query, max_results, category="news")
    if result:
        return result
    result = _search_searxng(f"{query} 新闻 最新", max_results)
    if result:
        return result
    return f"[新闻搜索服务暂时不可用] 无法获取关于「{query}」的最新新闻。"


def paper_search(query: str, max_results: int = 5) -> str:
    """
    Scientific paper search.
    Priority: Semantic Scholar -> arXiv -> CrossRef -> SearXNG
    If query contains "最新" or "latest", returns newest papers first.
    """
    logger.info(f"paper_search: {query}")

    # Detect if user wants latest papers
    wants_latest = bool(re.search(r'最新|latest|最近|最新论文', query, re.I))

    # 1. Semantic Scholar
    result = _search_semanticscholar(query, max_results, sort_by_date=wants_latest)
    if result:
        return result

    # 2. arXiv
    result = _search_arxiv(query, max_results)
    if result:
        return result

    # 3. CrossRef
    result = _search_crossref(query, max_results, sort_by_date=wants_latest)
    if result:
        return result

    # 4. SearXNG
    result = _search_searxng(f"{query} scientific paper", max_results)
    if result:
        return result

    return f"[论文搜索失败] 无法获取关于「{query}」的学术论文。"


def fetch_content(url: str, max_length: int = 5000) -> str:
    """Fetch and extract readable text content from a URL."""
    logger.info(f"fetch_content: {url}")
    return _fetch_page_content(url, max_length)


def calculator(expression: str) -> str:
    """Evaluate a mathematical expression safely."""
    try:
        allowed_names = {"abs": abs, "round": round, "min": min, "max": max,
                        "sum": sum, "pow": pow, "int": int, "float": float}
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        _mark_engine("Calculator")
        return f"计算结果: {result}"
    except Exception as e:
        return f"计算错误: {e}"


def get_current_time(format_str: str = "%Y-%m-%d %H:%M:%S") -> str:
    """Get the current date and time."""
    from datetime import datetime
    now = datetime.now()
    _mark_engine("SystemClock")
    return now.strftime(format_str)


# ========== Define LangChain Tools ==========

search_tool = Tool(
    name="web_search",
    func=web_search,
    description="搜索互联网信息。输入搜索关键词，返回相关网页摘要。适用于通用的信息查寻。注意：你必须使用这个工具才能获取真实信息，不要自己编造。",
    args_schema=SearchInput,
)

news_tool = Tool(
    name="news_search",
    func=news_search,
    description="搜索最新国内外新闻资讯。输入新闻关键词，返回最新的相关新闻报道（标题、来源、链接、摘要）。覆盖中文和国际新闻源。注意：你必须使用这个工具才能获取真实的新闻，不要自己编造。",
    args_schema=SearchInput,
)

paper_tool = Tool(
    name="paper_search",
    func=paper_search,
    description="搜索学术论文、科学研究文献。输入研究主题关键词，返回相关学术论文（标题、作者、发表时间、DOI/链接、摘要）。覆盖计算机科学、物理学、数学、生物学、医学、工程学等多个学科领域。注意：你必须使用这个工具才能获取真实的学术论文信息，不要自己编造论文。",
    args_schema=SearchInput,
)

fetch_tool = Tool(
    name="fetch_content",
    func=fetch_content,
    description="获取指定网页的完整文字内容。输入一个URL链接，返回网页的标题和正文内容。适用于阅读完整的新闻文章、博客文章、技术文档等。",
    args_schema=FetchInput,
)

calculator_tool = Tool(
    name="calculator",
    func=calculator,
    description="执行数学计算。输入数学表达式，返回计算结果。支持 + - * / 和函数。",
)

time_tool = Tool(
    name="current_time",
    func=get_current_time,
    description="获取当前日期和时间。",
)


def get_all_tools() -> list[Tool]:
    """Return all available tools."""
    return [search_tool, news_tool, paper_tool, fetch_tool, calculator_tool, time_tool]