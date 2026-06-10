"""
LangChain Agent with memory and tool execution capabilities.
LangChain 1.3.x compatible — uses create_agent (CompiledStateGraph).
"""
import logging
import re
from typing import Optional
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from src.core.llm_factory import create_llm
from src.core.search_tools import get_all_tools, get_used_engines, _reset_used_engines
from src.core.history_manager import save_history, load_history

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "你是一个智能搜索助手，可以帮助用户搜索信息、回答问题、执行计算等。\n\n"
    "请遵循以下规则：\n"
    "1. 如果用户的问题需要搜索最新信息，请使用 web_search 工具。\n"
    "2. 如果用户问的是新闻、热点事件、实时资讯，请使用 news_search 工具（专门搜索新闻）。\n"
    "3. 如果用户需要查找学术论文、科学研究文献，请使用 paper_search 工具。\n"
    "4. 如果用户提供一个URL链接，想要获取其内容，请使用 fetch_content 工具。\n"
    "5. 如果用户问数学问题，请使用 calculator 工具。\n"
    "6. 如果用户问时间日期，请使用 current_time 工具。\n"
    "7. 对于其他问题，使用你自己的知识回答。\n"
    "8. 始终用中文回答。\n"
    "9. 如果使用了搜索工具，请在回答中引用信息来源。\n"
    "10. 重要：对于任何涉及时间、日期、新闻、事件的问题，你必须使用相应的工具获取真实信息，"
    "不要根据训练数据编造虚假内容。默认情况下，优先使用 web_search 或 news_search 获取最新信息。"
)


class SearchAgent:
    """Main agent that orchestrates LLM, tools, and memory."""

    def __init__(
        self,
        model_type: str = "ollama",
        model_name: Optional[str] = None,
        temperature: float = 0.7,
        session_id: str = "default",
    ):
        self.session_id = session_id
        self.model_type = model_type
        self.model_name = model_name
        # Load history from disk on initialization
        self._history: list[dict] = load_history(session_id)

        # Create LLM
        self.llm = create_llm(
            model_type=model_type,
            model_name=model_name,
            temperature=temperature,
            streaming=True,
        )

        # Create tools
        self.tools = get_all_tools()

        # Create agent graph (new 1.3.x API)
        self.graph = create_agent(
            model=self.llm,
            tools=self.tools,
            system_prompt=SYSTEM_PROMPT,
        )

        self.thinking_steps: list[str] = []

    def chat(self, message: str) -> dict:
        """
        Process a user message and return response.
        """
        self.thinking_steps = []

        # Reset engine tracking before each chat
        _reset_used_engines()

        try:
            # Build full message history with new message
            messages = list(self._history)
            messages.append({"role": "user", "content": message})

            # Invoke the agent graph
            result = self.graph.invoke({"messages": messages})

            # Extract the last assistant message from result['messages']
            response_messages = result.get("messages", [])
            response = ""
            for msg in reversed(response_messages):
                if isinstance(msg, AIMessage) or (
                    isinstance(msg, dict) and msg.get("role") == "assistant"
                ):
                    response = (
                        msg.content if hasattr(msg, "content") else msg.get("content", "")
                    )
                    break

            if not response:
                response = "抱歉，我无法处理这个请求。"

            # Update history
            self._history.append({"role": "user", "content": message})
            self._history.append({"role": "assistant", "content": response})

            # Persist to disk
            save_history(self.session_id, self._history)

            # Extract sources
            sources = self._extract_sources(response)

            # Get which engines were actually used
            used_engines = get_used_engines()

            return {
                "response": response,
                "session_id": self.session_id,
                "sources": sources,
                "thinking_steps": self.thinking_steps,
                "used_engines": used_engines,
            }

        except Exception as e:
            logger.error(f"Agent chat error: {e}", exc_info=True)
            return {
                "response": f"处理请求时出错: {str(e)}",
                "session_id": self.session_id,
                "sources": [],
                "thinking_steps": [f"错误: {str(e)}"],
            }

    @staticmethod
    def _extract_sources(text: str) -> list:
        """Extract URLs from the response text."""
        urls = re.findall(r'https?://[^\s\)\]>"]+', text)
        return list(set(urls))

    def get_history(self) -> list:
        """Get conversation history."""
        return self._history

    def clear_history(self):
        """Clear conversation memory (in-memory + disk)."""
        self._history = []
        from src.core.history_manager import delete_history
        delete_history(self.session_id)
