---
title: "StudyPilot: a study assistant agent for university courses"
subtitle: "AIM414 Autonomous Intelligent Systems - final project report"
---

**Team**

| Name | Code |
|---|---|
| Ahmed Abdel Nasser Khairy El-Bary | 23013451 |
| Ahmed Ayman Hassan Gomaa | 23018511 |

## Abstract

StudyPilot is an LLM agent that turns a study goal into concrete work: it searches
the course material, builds a day-by-day study plan, answers questions with
citations from the lecture PDFs, and works out what grade a student needs on the
remaining assessments. It is built with LangChain, uses four custom tools with
typed schemas, exposes two of them through an MCP server over stdio, and grounds
every course-related answer in a retrieval-augmented generation pipeline over the
fifteen PDFs of the Intelligent Autonomous Systems course (324 pages, 381
chunks). The agent loop is written out explicitly so the full lifecycle -
perceive, plan, act, observe, memory, stop - is visible in a trace for every run,
with a hard limit of eight steps and graceful handling of tool and model
failures.

## 1. Problem and scope

Students do not lack material; they lack a way to turn "I have a quiz in three
days" into what to do tonight. The work has three parts that a plain chatbot does
badly: finding the right slide among hundreds of pages, doing the time and grade
arithmetic correctly, and remembering what was already agreed so a follow-up
("make it five days instead") does not restart the conversation.

StudyPilot covers that loop for one course. It deliberately does not:

- generate new course content or answer from general knowledge about the course;
- grade assignments or replace the student's judgement about priorities;
- store personal data beyond the current conversation.

## 2. System architecture

![Architecture](architecture.png)

Four layers:

1. **Interface** - a terminal CLI (`main.py`) with chat, one-shot, demo and index
   build modes.
2. **Agent** - the lifecycle loop, memory, trace and error handling
   (`studypilot/agent.py`).
3. **Tools** - four custom tools plus one ready-made LangChain tool, each with a
   Pydantic input schema and a validated output model.
4. **Knowledge and protocol** - the RAG pipeline over the course PDFs
   (`studypilot/rag/`) and the MCP server that re-exposes two tools over stdio
   (`studypilot/mcp_server/`).

Prompts live only in `prompts/system_prompt.md`; no prompt text is scattered
through the code. Configuration is read from environment variables in
`studypilot/config.py`, so no key or machine-specific path is ever committed.

## 3. The agent and its lifecycle

### 3.1 The loop

For every goal the agent records one trace event per phase:

```
[00] PERCEIVE  goal: "prepare for the IAS quiz in 3 days, 2 hours a day"
[01] PLAN      model chose 1 tool call: search_course_material
[01] ACT       search_course_material({"query": "...", "k": 4})
[01] OBSERVE   4 passages from IAS_Lec8.pdf p.7, IAS_Lec4.pdf p.1, IAS_Lec3.pdf p.1 ...
[02] PLAN      model chose 1 tool call: make_study_plan
[02] ACT       make_study_plan({"course": "Intelligent Autonomous Systems", "topics": [...], "days": 3, "hours_per_day": 2.0})
[02] OBSERVE   plan: 3 days x 120 minutes, 6.0 hours total
[03] PLAN      model answered without tools
[03] MEMORY    turn stored | stop reason: final_answer
```

Each run writes the full trace to `runs/<timestamp>-<tag>.json`, which is what we
show during the demo.

### 3.2 Stop conditions

| Condition | Handling |
|---|---|
| Model answers with no tool call | normal termination, `stop_reason = final_answer` |
| `AGENT_MAX_STEPS` reached (default 8) | loop ends, the agent says what it gathered and offers to continue |
| Model call fails | two retries with backoff, then a clear message; nothing is written |
| Tool raises | the exception becomes a `ToolMessage` the model can react to |
| Tool arguments fail validation | the schema error is returned to the model, which can fix the call |
| Empty retrieval | the tool says no passages matched and suggests different keywords |

### 3.3 Memory

Short-term memory has two parts. A sliding window keeps the last six turns
verbatim, so pronouns and ellipses resolve. A small key/value state records the
course, the last plan's topics and the hours per day. That state is injected into
the system prompt as one line, which is what lets "make the plan 5 days instead"
reuse the same topics without a second retrieval - visible in the demo as a
one-tool-call run instead of two.

## 4. Tools

| Tool | Type | Input (Pydantic) | Output | Failure handling |
|---|---|---|---|---|
| `search_course_material` | custom (RAG) | `query`, `k` | passages with source, page, title, score | empty result message; index-not-built message |
| `make_study_plan` | custom | `course`, `topics`, `days`, `hours_per_day`, `start_date` | `StudyPlan` with per-day blocks | validation errors returned as text |
| `grade_calculator` | custom | `components[]`, `target_percent` | `GradeResult` (current %, remaining weight, required average) | rejects weights over 100% |
| `save_study_plan` | custom, side effect | `filename`, `plan_text` | `SavePlanResult` | **requires confirmation**; refuses without it; sanitises the file name |
| `web_search` | LangChain built-in | `query` | text | failure message telling the agent to continue with course material |

The three stateless tools are pure functions in `studypilot/tools/`, which is why
the MCP server can expose them unchanged. `save_study_plan` is the only tool that
writes, so it is the only one behind a confirmation prompt (`AUTO_CONFIRM=1` only
for demos and tests).

## 5. MCP

- **Transport:** stdio. The client launches `python -m studypilot.mcp_server.server`
  as a subprocess.
- **Server:** FastMCP, exposing `make_study_plan` and `grade_calculator`, plus one
  resource (`studypilot://knowledge-base`) listing the indexed documents.
- **Client:** `MCPToolBridge` keeps one session open on a background thread with
  its own event loop, converts each MCP tool's JSON schema into a Pydantic model,
  and wraps it as a LangChain `StructuredTool` named `mcp_<tool>`.
- **At runtime:** `python main.py --use-mcp` attaches those tools to the same
  agent next to the local ones, and the trace shows which version was called.

```
$ python -m studypilot.mcp_server.client --list
connected to MCP server - tools: ['make_study_plan', 'grade_calculator']
```

## 6. RAG pipeline

### 6.1 Corpus

The knowledge base is the actual course material: ten lecture PDFs and five
problem sheets from the Intelligent Autonomous Systems folder (324 pages). The
files are in `knowledge_base/ias/`; `scripts/check_kb.py` prints the corpus
statistics.

### 6.2 Pipeline

1. **Load** - `pypdf` per page, so every chunk keeps its page number. Pages with
   fewer than 40 characters (image-only slides) are skipped.
2. **Clean** - join hyphenated line breaks, collapse whitespace, drop bare page
   numbers, normalise the slide text into one stream per page.
3. **Chunk** - 800 characters with 100 overlap, cut on a sentence boundary when
   one falls in the last 45% of the window.
4. **Embed** - OpenAI `text-embedding-3-small` when a key is present, otherwise a
   deterministic hashed bag-of-words model (word unigrams + bigrams, signed
   hashing, L2-normalised).
5. **Store** - Chroma, persistent in `chroma_db/`, cosine distance, one collection
   per embedding model so indexes never mix.
6. **Retrieve** - top 4 chunks by cosine similarity; the tool returns text,
   source file, page, chunk index and score.

### 6.3 Why these numbers

**Chunk size 800.** The corpus is slides: short, dense lines, one idea per slide.
800 characters is about one slide, so a chunk is usually a single self-contained
idea and four of them still fit comfortably in the model context. Smaller chunks
(300-400) split worked examples away from their formula; larger ones (1500+) pull
two unrelated slides into the same vector.

**Overlap 100.** A definition that begins at the bottom of a slide would otherwise
be cut in half and unretrievable from either side. 100 characters is roughly one
sentence, which is enough to keep the phrase intact without duplicating content
that would then occupy two of the four retrieval slots.

**Embedding model.** `text-embedding-3-small` is the best quality per cost here
(1536 dimensions, cheap, no local GPU). The hashing fallback exists so the project
runs and is testable on any machine with no key; it matches technical vocabulary
well but not paraphrases, and the limitation is stated in section 8.

**k = 4.** Each chunk averages ~380 characters, so four chunks give about 1,500
characters of evidence - enough for a definition, a formula and a worked example
from the same lecture. k is an argument of the tool, so the model can raise it
when a question spans several lectures.

### 6.4 Sources

`search_course_material` returns the source file and page for every passage, and
the agent is instructed to cite them as `(IAS_Lec4.pdf p.15)`. The trace also
collects the sources of the run, so the CLI can report them even when the model
forgets to.

## 7. Evaluation

Fifteen tasks (`eval/questions.yaml`) cover ten content questions, three planning
tasks and two grade tasks. `eval/run_eval.py` scores four things per task: whether
the expected tools were called, whether content answers cite a source, whether the
answer has the right shape (a plan with days and blocks, or grade numbers), and
whether the run stopped with a final answer inside the step limit.

Results are in `docs/evaluation.md`. The committed run used the offline scripted
model: 15/15 on all four metrics, 1.13 tool steps on average. That number
validates the pipeline, the tool contracts and the harness - it is not a measure
of language-model quality, because the scripted model is deterministic by design.
To measure the real thing, run the same command with a provider key:

```bash
LLM_PROVIDER=openai python eval/run_eval.py --write
```

The interesting failures to look for with a real model are: calling
`make_study_plan` before searching (so the plan has no real topics), citing a
source it did not retrieve, and stopping after one tool when the question spans
two lectures.

## 8. Limitations and failure modes

1. **Retrieval quality without a key.** The hashing fallback cannot match
   paraphrases. A question phrased as "how do robots find their way" may miss the
   path-planning lectures, while "A* search" hits them immediately.
2. **No re-ranking, no query rewriting.** One similarity pass, top four. A vague
   question can fill all four slots from one lecture.
3. **Slide text is noisy.** Formulas come out of the PDF as Unicode fragments
   (`𝑓 𝑛 = 𝑔 𝑛 + ℎ 𝑛`), so a chunk can look broken to a human reader even though
   the model reads it correctly.
4. **Plans are a heuristic.** Fifty-minute blocks with rotating
   read/practice/recall activities, spread evenly over the topics. It does not
   model what the student already knows.
5. **Grade arithmetic is one scheme.** Weighted percentages only - no letter
   grades, no GPAs, no dropped-lowest rules.
6. **Step limit.** With eight steps a very long request (five lectures, five
   plans) can be cut off; the agent then says what it gathered.
7. **Language.** The agent answers in the language it was asked in, but the
   knowledge base is English, so Arabic answers quote English slides.

## 9. Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add the provider key
python -m studypilot.rag.build_index
python main.py --demo           # works with no key (offline scripted model)
python main.py --ask "What is the A* evaluation function?"
python -m pytest tests -q       # 24 tests
python eval/run_eval.py         # 15 evaluation tasks
```

## 10. Declaration of AI assistance

AI assistants were used during this project: for code scaffolding and refactoring,
for wording of this report, and for the offline scripted model used in tests. The
design decisions (chunking, retrieval, tool boundaries, memory shape, MCP
transport), the evaluation set, and the reading of the course material were made
and checked by the team, and both members can explain and modify any part of the
code.

## Appendix A - environment variables

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `openai`, `groq`, `openrouter`, `together`, `ollama`, `fake` |
| `LLM_MODEL` | provider default | model name |
| `LLM_TEMPERATURE` | `0` | sampling temperature |
| `AGENT_MAX_STEPS` | `8` | iteration limit |
| `MEMORY_TURNS` | `6` | verbatim turns kept |
| `EMBEDDING_BACKEND` | `auto` | `openai`, `st`, `hashing` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `100` | chunking |
| `RETRIEVAL_K` | `4` | chunks per search |
| `AUTO_CONFIRM` | `0` | skip the confirmation prompt for side-effect tools |

## Appendix B - project files

```
main.py                       CLI entry point
prompts/system_prompt.md      agent instructions
studypilot/agent.py           lifecycle loop, error handling
studypilot/trace.py           lifecycle recording and printing
studypilot/memory.py          sliding window + state
studypilot/llm.py             providers + offline scripted model
studypilot/schemas.py         Pydantic models
studypilot/tools/             the five tools + registry
studypilot/rag/               loader, embeddings, Chroma store, index builder
studypilot/mcp_server/        FastMCP server + stdio client bridge
knowledge_base/ias/           15 course PDFs
tests/                        24 tests
eval/                         15-task evaluation set and harness
docs/                         this report, architecture, evaluation
```
