# StudyPilot

A study assistant agent for university courses. You give it a goal in plain
language ("help me prepare for the Intelligent Autonomous Systems quiz in 3
days, 2 hours a day") and it decides what to do: it searches the course
material, builds a day-by-day plan, works out grade scenarios, and shows where
every fact came from.

Built with **LangChain**, a **RAG** pipeline over the real course PDFs, four
custom tools and an **MCP** server for the two stateless ones.

```
> Help me prepare for the Intelligent Autonomous Systems quiz in 3 days, I can study 2 hours a day.

[01] ACT      search_course_material({"query": "prepare for the IAS quiz in 3 days...", "k": 4})
[01] OBSERVE  4 passages from IAS_Lec8.pdf, IAS_Lec4.pdf, IAS_Lec3.pdf ...
[02] ACT      make_study_plan({"course": "Intelligent Autonomous Systems", "topics": [...], "days": 3, "hours_per_day": 2.0})
[02] OBSERVE  plan with 3 days x 120 minutes
[03] PLAN     model answered without tools
[03] MEMORY   turn stored
```

## Requirements coverage

| Course requirement | Where it lives |
|---|---|
| LLM agent with LangChain | `studypilot/agent.py` (model access, message types, `bind_tools`) |
| Visible lifecycle: goal, plan, act, observe, memory, stop | `studypilot/trace.py`, printed on every run and saved to `runs/*.json` |
| Stop condition + iteration limit | `AGENT_MAX_STEPS` (default 8), `stop_reason` in every result |
| Short-term memory | `studypilot/memory.py` (sliding window + key/value state) |
| Graceful failure: bad args, tool errors, empty results, model errors | `StudyPilotAgent._execute`, `_call_model`, retry + clear message |
| 3+ tools, 2+ custom, typed schemas | `studypilot/tools/` (4 custom + 1 ready-made) |
| Side-effect tool needs confirmation | `save_study_plan` asks before writing |
| MCP server + client at runtime | `studypilot/mcp_server/server.py`, `client.py` (stdio transport) |
| Prompts in separate files | `prompts/system_prompt.md` |
| Pydantic structured output | `studypilot/schemas.py` (tool inputs, tool outputs, `ReviewSummary`) |
| Keys in env vars only | `.env.example`, `studypilot/config.py` |
| RAG: 10+ docs, load/clean/chunk/embed/store/retrieve | `studypilot/rag/` (15 PDFs -> 324 pages -> 381 chunks) |
| Retrieval as a tool, sources shown | `search_course_material`, citations like `(IAS_Lec4.pdf p.15)` |
| Chunk size / embedding / k justified | below, and in `docs/REPORT.md` |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # then put your API key in .env
python -m studypilot.rag.build_index      # builds chroma_db/ from knowledge_base/

python main.py --ask "What is the A* evaluation function?"
python main.py                            # interactive, keeps memory between turns
python main.py --demo                     # 4 scripted scenarios, no API key needed
```

The agent runs without any API key in **offline mode**: `LLM_PROVIDER=fake` uses a
deterministic scripted model so the loop, the tools, the RAG pipeline, the tests
and the evaluation harness all work on a fresh machine. Real answers need a real
model - set `LLM_PROVIDER=openai` (or `groq`, `openrouter`, `together`,
`ollama`) and the matching key in `.env`.

### Supported providers

| `LLM_PROVIDER` | Model default | Key |
|---|---|---|
| `openai` | `gpt-4o-mini` | `OPENAI_API_KEY` |
| `groq` | `llama-3.3-70b-versatile` | `GROQ_API_KEY` |
| `openrouter` | `openai/gpt-4o-mini` | `OPENROUTER_API_KEY` |
| `together` | `meta-llama/Llama-3.3-70B-Instruct-Turbo` | `TOGETHER_API_KEY` |
| `ollama` | `llama3.1` | none (local) |
| `fake` | scripted, offline | none |

## MCP

The MCP server exposes the two stateless tools over **stdio**:

```bash
python -m studypilot.mcp_server.server          # run the server
python -m studypilot.mcp_server.client --list   # client: list tools
python -m studypilot.mcp_server.client --call make_study_plan '{"course":"IAS","days":2,"hours_per_day":1}'
python main.py --ask "plan 2 days for PID" --use-mcp   # agent uses the MCP versions at runtime
```

## Project layout

```
main.py                      CLI: chat, --ask, --demo, --build-index, --use-mcp
prompts/system_prompt.md     the only place prompts live
studypilot/
  config.py                  env-driven settings
  schemas.py                 Pydantic: tool inputs, tool outputs, lifecycle steps
  llm.py                     provider factory + offline scripted model
  agent.py                   the lifecycle loop, error handling, memory updates
  trace.py                   visible PERCEIVE/PLAN/ACT/OBSERVE/MEMORY/STOP trace
  memory.py                  short-term window + state
  tools/                     course_search, study_plan, grade_calculator, save_plan, web_search
  rag/                       loader (load/clean/chunk), embeddings, store (Chroma), build_index
  mcp_server/                FastMCP server + stdio client bridge
knowledge_base/ias/          15 course PDFs (10 lectures + 5 problem sheets)
tests/                       24 pytest tests
eval/                        15-task evaluation set + harness
docs/                        architecture, evaluation, report
```

## Design decisions (and why)

**Chunk size 800 / overlap 100 characters.** The knowledge base is lecture
slides: short, dense, one idea per line. 800 characters holds roughly one slide,
so a chunk is usually one self-contained idea and still fits 4 of them in the
context for retrieval. 100 characters of overlap keeps a definition that starts
at the end of a slide from being cut in half. Chunks are cut on sentence
boundaries when one is available in the last 45% of the window.

**Top k = 4.** Each chunk is ~200 tokens, so k = 4 gives ~800 tokens of evidence,
enough for a definition or a worked example without burying the model. k is a
tool argument (`RETRIEVAL_K`), so the model can ask for more when a question
spans lectures.

**Embeddings.** `EMBEDDING_BACKEND=auto`: OpenAI `text-embedding-3-small` when a
key exists, otherwise a deterministic hashed bag-of-words model. The fallback is
weaker on paraphrases but exact on technical vocabulary, which is what course
questions use, and it keeps the project runnable offline. Swapping backends
rebuilds the collection under a new name (`course_material-<model>`), so indexes
never mix.

**Chroma** as the vector store: embedded, persistent in one folder, no server to
run during the demo.

**8 agent steps.** The plan flow needs 2-3 calls, a question needs 1-2. 8 leaves
room for a correction without allowing a loop; the limit is enforced in the loop,
not by the model's good will.

## Publishing to GitHub

The project is already a git repository with one commit. To publish it:

```bash
git remote add origin https://github.com/<your-user>/<repo>.git
git push -u origin main
```

`.env`, `chroma_db/`, `runs/` and `saved_plans/` are git-ignored, so no key and no
local index ever goes up.

## Evaluation

`python eval/run_eval.py --write` runs 15 tasks and scores tool choice,
grounding, answer shape and stopping. See `docs/evaluation.md` for the table.
The numbers committed there were produced with the offline scripted model, so
they validate the pipeline and the harness, not the language model. Re-run the
same command with a real provider to get the number that matters.

## Limitations

- Answers are only as good as the retrieved chunks; there is no re-ranking and no
  query rewriting, so a badly worded question can retrieve the wrong lecture.
- The hashing embedding backend cannot match paraphrases ("how do robots find
  their way" vs "path planning"). With an OpenAI key this is much better.
- Plans are a time-allocation heuristic (50-minute blocks, rotate
  read/practice/recall), not a model of the student's actual knowledge.
- `grade_calculator` assumes a simple weighted-percentage scheme, not letter
  grades, GPAs or dropped-lowest rules.
- `web_search` needs the `ddgs` package and network access; when it fails the
  agent says so and continues with course material only.
- The demo mode uses a scripted model. It shows the lifecycle, not the quality of
  a real LLM.

## Team

| Name | Code | Role |
|---|---|---|
| Ahmed Abdel Nasser Khairy El-Bary | 23013451 | agent, orchestration, tools, MCP |
| Ahmed Ayman Hassan Gomaa | 23018511 | RAG, knowledge base, evaluation, report |

AI assistance was used while building this project (code scaffolding, wording of
the report). Every part of it is understood and can be explained by both members.
