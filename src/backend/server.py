"""
FastAPI backend server for the Search Chatbot.
Provides REST API for chat, model listing, and session management.
"""
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

# 将项目根目录添加到 sys.path，确保直接运行脚本时也能正确导入
project_root = Path(__file__).parent.parent.parent  # src/backend/ -> src/ -> 项目根目录
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.core.agent import SearchAgent
from src.core.llm_factory import get_ollama_models, get_available_api_providers
from src.core.history_manager import list_sessions, delete_history, delete_all_history, save_history, load_history
from src.core.search_tools import ALL_ENGINES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Store active agents per session
agents: dict[str, SearchAgent] = {}


# ========== Request/Response Models ==========

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    model_type: str = "ollama"
    model_name: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    session_id: str
    sources: list = []
    thinking_steps: list = []
    used_engines: list = []


# ========== App Lifespan ==========

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Search Chatbot Backend starting...")
    yield
    logger.info("🛑 Shutting down...")


app = FastAPI(
    title="Search Chatbot API",
    description="基于 LangChain 的线上内容搜索聊天机器人",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS - allow frontend from any origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ========== Helper Functions ==========

def get_or_create_agent(session_id: str, model_type: str, model_name: Optional[str]) -> SearchAgent:
    """Get existing agent for session or create a new one."""
    if session_id not in agents:
        logger.info(f"Creating new agent for session: {session_id}")
        agents[session_id] = SearchAgent(
            model_type=model_type,
            model_name=model_name,
            session_id=session_id,
        )
    else:
        # Update model if changed
        agent = agents[session_id]
        if agent.model_type != model_type or agent.model_name != model_name:
            logger.info(f"Updating agent model for session {session_id}: {model_type}/{model_name}")
            agents[session_id] = SearchAgent(
                model_type=model_type,
                model_name=model_name,
                session_id=session_id,
            )
    return agents[session_id]


# ========== API Endpoints ==========

@app.get("/")
async def root():
    return {"service": "Search Chatbot API", "version": "1.0.0", "status": "running"}


@app.get("/api/models")
async def list_models():
    """Get available models from Ollama and API providers."""
    ollama_models = get_ollama_models()
    api_providers = get_available_api_providers()

    # Flatten API models
    api_models = []
    for provider in api_providers:
        for model in provider["models"]:
            api_models.append({
                "name": model,
                "provider": provider["provider"],
            })

    return {
        "ollama_models": ollama_models,
        "api_models": api_models,
        "providers": api_providers,
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Non-streaming chat endpoint."""
    try:
        agent = get_or_create_agent(
            session_id=request.session_id,
            model_type=request.model_type,
            model_name=request.model_name,
        )
        # Run the potentially slow agent.chat in a thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        result = await asyncio.wait_for(
            loop.run_in_executor(None, agent.chat, request.message),
            timeout=300,  # 5 minute max timeout for the whole chain
        )
        return ChatResponse(**result)
    except asyncio.TimeoutError:
        logger.error(f"Chat timeout for session {request.session_id}")
        raise HTTPException(status_code=504, detail="请求超时，请稍后重试或简化您的问题")
    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest):
    """Streaming chat endpoint using SSE."""
    agent = get_or_create_agent(
        session_id=request.session_id,
        model_type=request.model_type,
        model_name=request.model_name,
    )

    async def event_generator():
        try:
            # For streaming, we use a simpler approach without agent for now
            # The full streaming agent requires callback handlers
            result = agent.chat(request.message)
            response_text = result["response"]

            # Simulate streaming by splitting into words
            words = response_text.split(" ")
            for word in words:
                yield f"data: {json.dumps({'token': word + ' '})}\n\n"
                await asyncio.sleep(0.05)

            yield f"data: {json.dumps({'done': True})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.get("/api/engines")
async def get_engines():
    """Get all available engines with their metadata."""
    return {"engines": ALL_ENGINES}


@app.get("/api/sessions")
async def get_sessions():
    """List all sessions with metadata (message count, last update, preview)."""
    sessions = list_sessions()
    return {"sessions": sessions}


@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    """Get conversation history for a session."""
    # Try in-memory first, then disk
    if session_id in agents:
        history = agents[session_id].get_history()
    else:
        history = load_history(session_id)
    return {"session_id": session_id, "history": history}


@app.delete("/api/history/{session_id}")
async def clear_history(session_id: str):
    """Clear conversation history for a session."""
    if session_id in agents:
        agents[session_id].clear_history()
    # Also delete from disk directly
    delete_history(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.delete("/api/history")
async def clear_all_history():
    """Delete ALL conversation history for all sessions."""
    # Clear in-memory agents
    for agent in agents.values():
        agent._history = []
    agents.clear()
    # Delete all history files on disk
    count = delete_all_history()
    return {"status": "cleared_all", "deleted_sessions": count}


# ========== Main Entry ==========

def main():
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    uvicorn.run("src.backend.server:app", host=host, port=port, reload=True)


if __name__ == "__main__":
    import os
    main()