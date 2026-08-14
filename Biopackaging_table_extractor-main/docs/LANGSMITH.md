# LangSmith tracing

View the biopackaging agentic pipeline in the [LangSmith UI](https://smith.langchain.com/).

## Setup

1. Create an account at https://smith.langchain.com/
2. **Settings → API Keys → Create API Key**
3. In the repo-root `.env` (or project `.env`), set:

```env
LANGSMITH_API_KEY=lsv2_pt_xxxxxxxx
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=biopackaging-agentic
```

4. Smoke test:

```powershell
cd Biopackaging_table_extractor-main
..\venv\Scripts\python.exe scripts\smoke_langsmith.py
# OpenRouter comparison projects:
..\venv\Scripts\python.exe scripts\smoke_langsmith.py --project biopackaging-luna
..\venv\Scripts\python.exe scripts\smoke_langsmith.py --project biopackaging-deepseek
```

5. Open https://smith.langchain.com/

## Projects (model comparison)

| Provider | Model alias | LangSmith project |
|---|---|---|
| NVIDIA | `llama-70b` | `biopackaging-agentic` |
| OpenRouter | `luna` → `openai/gpt-5.6-luna-pro` | `biopackaging-luna` |
| OpenRouter | `deepseek` → `deepseek/deepseek-v4-flash` | `biopackaging-deepseek` |

Luna / DeepSeek runs auto-select their LangSmith project unless you pass `--langsmith-project`.

## What is traced

| Run | Source |
|---|---|
| `biopackaging_agentic_pipeline` | Orchestrator (`langchain_agentic_pipeline.py`) |
| LangChain `@tool` agents | literature / extraction / prediction / xai |
| OpenAI-compatible chat | `wrap_openai` in `agentfusion.create_client` (NVIDIA or OpenRouter) |

## Run pipeline with traces

NVIDIA Llama (project `biopackaging-agentic`):

```powershell
..\venv\Scripts\python.exe .\langchain_agentic_pipeline.py --model llama-70b --skip-literature --fresh
```

OpenRouter GPT Luna Pro (project `biopackaging-luna`):

```powershell
..\venv\Scripts\python.exe .\langchain_agentic_pipeline.py --model luna --skip-literature --fresh
```

Or extraction only:

```powershell
cd extraction
..\..\venv\Scripts\python.exe agentfusion.py --model luna --fresh
..\..\venv\Scripts\python.exe agentfusion.py --model llama-70b --fresh
```

`.env` also needs:

```env
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxx
```
