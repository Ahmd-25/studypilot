# Demo script and defence notes

Ten minutes in front of the doctor. Everything below runs offline except the
last item, which needs an API key.

## Before the session

```bash
python -m studypilot.rag.build_index     # ~3 seconds, prints 15 docs / 324 pages / 381 chunks
python -m pytest tests -q                # 24 passed
```

## The run, step by step

| # | Run | Say this |
|---|---|---|
| 1 | `python scripts/check_kb.py` | "The knowledge base is the doctor's own 15 PDFs - 324 pages, 381 chunks of 800 characters." |
| 2 | `python main.py --demo` | "Four scenarios in one process: a plan from a goal, a cited question, a grade calculation, and a follow-up that reuses memory." |
| 3 | point at the trace | "This is the lifecycle: PERCEIVE, PLAN, ACT, OBSERVE, MEMORY, STOP. It is saved to runs/*.json for every run." |
| 4 | `python main.py --ask "What is the A* evaluation function?"` | "No plan here - it decided this is a question, searched, and cited IAS_Lec5.pdf page 2." |
| 5 | `python main.py --ask "plan 2 days for PID" --use-mcp` | "These two tools now come from our MCP server over stdio, not from the local code." |
| 6 | `python -m studypilot.mcp_server.client --list` | "The server lists its tools; the client turns each JSON schema into a Pydantic model." |
| 7 | `python eval/run_eval.py` | "15 tasks scored on tool choice, grounding, answer shape and stopping." |
| 8 | `python main.py --ask "..."` with a key in .env | "And this is the same agent with a real model behind it." |

Arabic one-liners if the explanation slips into Arabic:

- "ده الـ lifecycle كامل: الـ agent بيستقبل الهدف، يخطط، ينفّذ tool، يشوف النتيجة، يحفظها في الذاكرة، ويقف."
- "كل إجابة من المحاضرات مكتوب مصدرها بالملف والصفحة."
- "الأدوات التانية شغالة من خلال MCP server على stdio."

## Questions the doctor will probably ask

**"Why 800 characters and 100 overlap?"**
The corpus is slides: 800 characters is about one slide, so one chunk is one
idea. Overlap 100 keeps a definition that starts at the bottom of a slide from
being cut. I tried smaller chunks and they separated worked examples from their
formulas.

**"Why k = 4?"**
Four chunks of ~380 characters give about 1,500 characters of evidence, enough
for a definition plus an example without burying the model. k is a tool
argument, so the model can raise it.

**"What embedding model?"**
`text-embedding-3-small` when there is a key. Without a key the project falls
back to a deterministic hashed bag-of-words embedding so the whole pipeline runs
and is testable offline - weaker on paraphrases, exact on technical terms.

**"How does the agent decide to stop?"**
Either it answers with no tool call, or it hits `AGENT_MAX_STEPS` (8). Both are
recorded as `stop_reason`. The loop enforces it, not the model.

**"Where is the memory?"**
`studypilot/memory.py`: the last six turns verbatim plus a key/value state
(course, last topics, hours per day). The state is injected into the system
prompt, which is why "make it 5 days" needs one tool call instead of two.

**"What happens if a tool fails?"**
Three cases, all tested: unknown tool, invalid arguments (Pydantic error text),
and a tool that raises. Each becomes a `ToolMessage` the model can read and
recover from; nothing crashes.

**"Is the MCP part real?"**
Yes: FastMCP server over stdio, launched as a subprocess by our client, tools
listed and called at runtime, and `--use-mcp` attaches them to the same agent.
The two exposed tools are pure functions, which is why they can live in a server.

**"What did the LLM do, and what did you write?"**
The model chooses tools, arguments and the final wording. The tools are ours:
retrieval, the plan algorithm, the grade math, the file write with confirmation.
The loop, the schemas, the trace, the MCP layer and the evaluation are ours.

**"What are the weaknesses?"**
No re-ranking or query rewriting, so a vague question can fill all four slots
from one lecture. Plans are a time heuristic, not a model of what the student
knows. Grade math covers weighted percentages only. Slide formulas come out of
the PDF as Unicode fragments.

**"Why not just use `create_agent`?"**
LangChain 1.x ships it and it would run this loop internally. We wrote the loop
out because the requirement is that the lifecycle is visible and documented; one
explicit loop gives one place for the trace, the step limit and the error
handling. Model access, message types and tool binding are still LangChain.

## Honest note to keep ready

The evaluation numbers in `docs/evaluation.md` were produced with the offline
scripted model, so they validate the pipeline, not the language model. Say that
before the doctor asks; then run the same command with a key to show real numbers.
