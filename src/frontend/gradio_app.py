"""
Gradio frontend for the Search Chatbot.
Provides chat interface with model selection, history management,
and search engine status display.
"""
import os
import json
import logging
import requests
import gradio as gr

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

current_session_id = "default"
_all_engines = []
_used_engines = []


def get_available_models():
    """Fetch available models from backend."""
    try:
        resp = requests.get(f"{BACKEND_URL}/api/models", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            ollama_models = data.get("ollama_models", [])
            api_models = [m["name"] for m in data.get("api_models", [])]
            choices = []
            default_value = None
            if ollama_models:
                choices.append(("--- Ollama 本地模型 ---", "__separator__"))
                for m in ollama_models:
                    choices.append((f"🦙 {m} (本地)", f"ollama::{m}"))
                default_value = f"ollama::{ollama_models[0]}"
            if api_models:
                choices.append(("--- API 远程模型 ---", "__separator__"))
                for m in api_models:
                    choices.append((f"☁️ {m} (API)", f"api::{m}"))
            if choices:
                return choices, default_value
    except Exception as e:
        logger.warning(f"Failed to fetch models: {e}")
    return (
        [("🦙 qwen2 (本地)", "ollama::qwen2"), ("☁️ deepseek-chat (API)", "api::deepseek-chat")],
        "ollama::qwen2",
    )


def fetch_engines():
    """Fetch all available engines from backend."""
    global _all_engines
    try:
        resp = requests.get(f"{BACKEND_URL}/api/engines", timeout=5)
        if resp.status_code == 200:
            _all_engines = resp.json().get("engines", [])
            return _all_engines
    except Exception as e:
        logger.warning(f"Failed to fetch engines: {e}")
    _all_engines = []
    return []


def make_engine_html(used_ids=None):
    """
    Generate HTML for engine status indicators.
    Used engines = yellow icon, unused = gray icon.
    Click to see engine name via tooltip.
    """
    global _all_engines
    if not _all_engines:
        fetch_engines()
    if used_ids is None:
        used_ids = []
    used_set = set(used_ids)
    cards = []
    for eng in _all_engines:
        eid = eng["id"]
        icon = eng.get("icon", "🔌")
        name = eng.get("name", eid)
        etype = eng.get("type", "")
        is_used = eid in used_set
        # Yellow if used, gray if not
        opacity = "1.0" if is_used else "0.35"
        bg = "#fff3cd" if is_used else "#f0f0f0"
        border = "#ffc107" if is_used else "#ddd"
        glow = "box-shadow: 0 0 8px rgba(255,193,7,0.5);" if is_used else ""
        cards.append(
            f'<div title="{name} ({etype})" style="display:inline-flex;align-items:center;'
            f'gap:4px;padding:4px 10px;margin:3px;border-radius:12px;'
            f'background:{bg};border:1.5px solid {border};opacity:{opacity};{glow}'
            f'cursor:help;font-size:14px;font-weight:{600 if is_used else 400};">'
            f'<span>{icon}</span>'
            f'</div>'
        )
    html = "<div style='display:flex;flex-wrap:wrap;align-items:center;'>" + "".join(cards) + "</div>"
    return html


def fetch_sessions():
    """Fetch session list from backend."""
    try:
        resp = requests.get(f"{BACKEND_URL}/api/sessions", timeout=5)
        if resp.status_code == 200:
            return resp.json().get("sessions", [])
    except Exception as e:
        logger.warning(f"Failed to fetch sessions: {e}")
    return []


def format_session_list():
    sessions = fetch_sessions()
    if not sessions:
        return [], "(无历史会话)"
    choices = []
    for s in sessions:
        label = f"[{s['message_count']}条] {s['last_update_str']} — {s['preview']}"
        choices.append((label, s["session_id"]))
    summary = f"共 {len(sessions)} 个会话"
    return choices, summary


def chat_fn(message, history, model_choice):
    """Handle chat interaction with backend."""
    global current_session_id, _used_engines

    if not message.strip():
        return "", history, "", "", make_engine_html()

    if "::" in model_choice:
        model_type, model_name = model_choice.split("::", 1)
    else:
        model_type, model_name = "ollama", model_choice

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": "⏳ 正在搜索和分析，请稍候..."})

    try:
        payload = {
            "message": message,
            "session_id": current_session_id,
            "model_type": model_type,
            "model_name": model_name,
        }
        resp = requests.post(f"{BACKEND_URL}/api/chat", json=payload, timeout=180)
        history.pop()

        if resp.status_code == 200:
            data = resp.json()
            response = data.get("response", "无响应")
            sources = data.get("sources", [])
            thinking_steps = data.get("thinking_steps", [])
            _used_engines = data.get("used_engines", [])

            full_response = response
            if sources:
                full_response += "\n\n**📚 来源:**\n"
                for s in sources:
                    full_response += f"- {s}\n"
            if thinking_steps:
                full_response += "\n\n**💭 思考过程:**\n"
                for step in thinking_steps:
                    full_response += f"- {step}\n"

            history.append({"role": "assistant", "content": full_response})
        else:
            _used_engines = []
            history.append({"role": "assistant", "content": f"⚠️ 错误 {resp.status_code}: {resp.text}"})

    except requests.exceptions.ConnectionError:
        history.pop()
        _used_engines = []
        history.append({"role": "assistant", "content": "❌ 无法连接到后端服务。请确保后端已启动。"})
    except Exception as e:
        history.pop()
        _used_engines = []
        history.append({"role": "assistant", "content": f"❌ 请求失败: {str(e)}"})

    session_choices, session_summary = format_session_list()
    engine_html = make_engine_html(_used_engines)
    return "", history, session_choices, session_summary, engine_html


def new_session():
    global current_session_id
    import uuid
    current_session_id = str(uuid.uuid4())[:8]
    session_choices, session_summary = format_session_list()
    return [], f"新会话: {current_session_id}", session_choices, session_summary, make_engine_html()


def clear_current_session():
    try:
        requests.delete(f"{BACKEND_URL}/api/history/{current_session_id}", timeout=5)
    except:
        pass
    session_choices, session_summary = format_session_list()
    return [], "会话已清除", session_choices, session_summary, make_engine_html()


def delete_session(session_id_to_delete):
    global current_session_id
    try:
        requests.delete(f"{BACKEND_URL}/api/history/{session_id_to_delete}", timeout=5)
    except:
        pass
    if session_id_to_delete == current_session_id:
        history = []
    else:
        history = None
    session_choices, session_summary = format_session_list()
    return history, session_choices, session_summary, "已删除会话", make_engine_html()


def delete_all_sessions():
    global current_session_id
    try:
        requests.delete(f"{BACKEND_URL}/api/history", timeout=5)
    except:
        pass
    import uuid
    current_session_id = str(uuid.uuid4())[:8]
    session_choices, session_summary = format_session_list()
    return [], f"新会话: {current_session_id}", session_choices, session_summary, "已清除所有会话", make_engine_html()


def load_session_click(session_id_to_load):
    global current_session_id
    if not session_id_to_load:
        return [], ""
    try:
        resp = requests.get(f"{BACKEND_URL}/api/history/{session_id_to_load}", timeout=5)
        if resp.status_code == 200:
            history = resp.json().get("history", [])
            current_session_id = session_id_to_load
            return history, f"加载会话: {session_id_to_load}"
    except:
        pass
    return [], "加载失败"


def create_ui():
    initial_choices, initial_default = get_available_models()
    session_choices, session_summary = format_session_list()
    fetch_engines()
    engine_html = make_engine_html()

    with gr.Blocks(title="🔍 智能搜索聊天机器人", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🔍 智能搜索聊天机器人
        基于 LangChain + LLM 的线上内容搜索助手
        """)

        # Engine status bar (always visible at top)
        with gr.Row():
            engine_status = gr.HTML(
                value=engine_html,
                label="搜索引擎状态",
            )

        with gr.Row():
            # Left sidebar
            with gr.Column(scale=1, min_width=280):
                gr.Markdown("### 📋 会话管理")
                session_dropdown = gr.Dropdown(
                    label="选择历史会话",
                    choices=session_choices,
                    value=None,
                    interactive=True,
                    allow_custom_value=False,
                )
                with gr.Row():
                    load_session_btn = gr.Button("📂 加载", size="sm", scale=1)
                    delete_session_btn = gr.Button("🗑️ 删除选中", size="sm", scale=1, variant="stop")
                with gr.Row():
                    new_session_btn = gr.Button("🆕 新会话", size="sm", scale=1, variant="primary")
                    clear_current_btn = gr.Button("🧹 清除当前", size="sm", scale=1)
                delete_all_btn = gr.Button("⚠️ 删除全部历史", size="sm", variant="stop")
                session_status = gr.Textbox(
                    label="会话状态",
                    value=session_summary if session_choices else "(无历史会话)",
                    interactive=False,
                )
                gr.Markdown("---")
                model_choice = gr.Dropdown(
                    label="🤖 选择模型",
                    choices=initial_choices,
                    value=initial_default,
                    interactive=True,
                    allow_custom_value=True,
                )
                refresh_btn = gr.Button("🔄 刷新模型列表", size="sm")

            # Right: Chat area
            with gr.Column(scale=3):
                session_id_display = gr.Textbox(
                    label="当前会话 ID",
                    value=f"会话: {current_session_id}",
                    interactive=False,
                )
                chatbot = gr.Chatbot(
                    label="对话",
                    height=450,
                    avatar_images=(None, "🤖"),
                )
                with gr.Row():
                    msg = gr.Textbox(
                        label="输入您的问题",
                        placeholder="例如：今天有什么热门新闻？",
                        scale=8,
                        container=False,
                    )
                    send_btn = gr.Button("发送", variant="primary", scale=1, min_width=80)
                status = gr.Markdown("💡 输入问题开始对话")

        # Event handlers
        send_event = msg.submit(
            chat_fn,
            inputs=[msg, chatbot, model_choice],
            outputs=[msg, chatbot, session_dropdown, session_status, engine_status],
        )
        send_btn.click(
            chat_fn,
            inputs=[msg, chatbot, model_choice],
            outputs=[msg, chatbot, session_dropdown, session_status, engine_status],
        )

        def refresh_models():
            choices, default = get_available_models()
            return gr.update(choices=choices, value=default)

        refresh_btn.click(refresh_models, outputs=model_choice)

        new_session_btn.click(
            new_session,
            outputs=[chatbot, session_id_display, session_dropdown, session_status, engine_status],
        )

        clear_current_btn.click(
            clear_current_session,
            outputs=[chatbot, session_status, session_dropdown, session_status, engine_status],
        )

        def delete_selected_session(session_id_to_delete):
            h, choices, summary, status_text, eng = delete_session(session_id_to_delete)
            if h is None:
                return gr.skip(), choices, summary, status_text, eng
            return h, choices, summary, status_text, eng

        delete_session_btn.click(
            delete_selected_session,
            inputs=[session_dropdown],
            outputs=[chatbot, session_dropdown, session_status, session_status, engine_status],
        )

        def on_delete_all():
            h, sid_text, choices, summary, status_text, eng = delete_all_sessions()
            return h, sid_text, choices, summary, status_text, eng

        delete_all_btn.click(
            on_delete_all,
            outputs=[chatbot, session_id_display, session_dropdown, session_status, session_status, engine_status],
        )

        load_session_btn.click(
            load_session_click,
            inputs=[session_dropdown],
            outputs=[chatbot, session_id_display],
        )

    return demo


def main():
    demo = create_ui()
    port = int(os.getenv("GRADIO_PORT", 7860))
    logger.info(f"🚀 Starting Gradio frontend on http://localhost:{port}")
    demo.launch(server_name="0.0.0.0", server_port=port, share=False)


if __name__ == "__main__":
    main()