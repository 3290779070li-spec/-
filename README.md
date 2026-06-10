# 🔍 智能搜索聊天机器人

基于 **LangChain** + **大语言模型** 的线上内容搜索聊天机器人。

## ✨ 特性

- 🧠 **多模型支持**: 本地 Ollama + DeepSeek / Kimi / MiniMax / 通义千问 / 智谱 GLM
- 🔧 **工具调用**: 自动使用搜索、计算等工具
- 💬 **多轮记忆**: 保持对话上下文
- ⚡ **流式输出**: 实时返回结果
- 🖥️ **简洁前端**: 基于 Gradio 的友好界面
- 📦 **零配置启动**: 使用 uv 一键运行

## 🚀 快速开始

```bash
# 1. 安装依赖
uv sync

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env 填入你的 API Key

# 3. 启动后端
uv run python -m src.backend.server

# 4. 新终端，启动前端
uv run python -m src.frontend.gradio_app
```

访问 http://localhost:7860 开始使用！

## 📚 文档

- [需求文档](read/需求文档.md)
- [接口文档](read/接口文档.md)
- [使用说明](read/使用说明.md)

## 🏗️ 项目结构

```
search-chatbot/
├── pyproject.toml          # 项目配置与依赖
├── .env.example            # 环境变量模板
├── README.md               # 本文件
├── read/                   # 文档目录
│   ├── 需求文档.md
│   ├── 接口文档.md
│   └── 使用说明.md
├── src/
│   ├── core/               # 核心模块
│   │   ├── llm_factory.py  # LLM 工厂（多模型支持）
│   │   ├── search_tools.py # 搜索工具集
│   │   └── agent.py        # LangChain Agent
│   ├── backend/            # 后端
│   │   └── server.py       # FastAPI 服务器
│   └── frontend/           # 前端
│       └── gradio_app.py   # Gradio 界面
└── uv.lock                 # 依赖锁文件（由 uv 自动生成）
```