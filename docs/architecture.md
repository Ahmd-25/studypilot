# Architecture

![StudyPilot architecture](architecture.png)

Source of the diagram: `docs/architecture.dot` (Graphviz, `dot -Tpng`).

## Components

| Component | File | Responsibility |
|---|---|---|
| CLI | `main.py` | chat, `--ask`, `--demo`, `--build-index`, `--use-mcp` |
| Agent loop | `studypilot/agent.py` | perceive -> plan -> act -> observe -> memory -> stop; tool validation, retries, step limit |
| Trace | `studypilot/trace.py` | records every phase, prints it, saves `runs/*.json` |
| Memory | `studypilot/memory.py` | last 6 turns verbatim + key/value state (course, topics, hours) |
| Model access | `studypilot/llm.py` | OpenAI-compatible providers + offline scripted model |
| Tools | `studypilot/tools/` | 4 custom tools + 1 built-in, all with Pydantic schemas |
| RAG | `studypilot/rag/` | loader, cleaner, chunker, embeddings, Chroma store, retriever |
| MCP | `studypilot/mcp_server/` | FastMCP stdio server + threaded client bridge |
| Prompts | `prompts/system_prompt.md` | the single source of the agent's instructions |

## One request, end to end

1. `main.py` builds the tool set and the agent, then calls `agent.run(goal)`.
2. **PERCEIVE** - the goal, the memory window and the remembered state go into
   the message list, with the system prompt.
3. **PLAN** - the model is called with `bind_tools(tools)`. It answers either
   with tool calls or with a final answer.
4. **ACT** - each tool call is validated against its Pydantic schema, then
   invoked. A missing tool, bad arguments or an exception becomes a `ToolMessage`
   the model can read, never a crash.
5. **OBSERVE** - the result is appended as a `ToolMessage`. Passages are parsed
   so their `(file.pdf p.N)` references can be cited.
6. **MEMORY** - the turn is stored in the sliding window; plan runs also update
   the state (`course`, `last_topics`, `hours_per_day`) so follow-ups such as
   "make it 5 days instead" reuse what was already planned.
7. **STOP** - a final answer, the step limit (`AGENT_MAX_STEPS`, default 8), a
   model error, or an unrecoverable tool error. Every run reports `stop_reason`.

## Why the loop is written out

LangChain 1.x ships `create_agent`, which runs this loop internally. We drive the
loop explicitly for one reason: the course requires the lifecycle to be *visible*
and documented. Writing it out gives one place where every phase is logged, where
the iteration limit is enforced, and where a failure becomes an observation the
model can recover from instead of an exception. Model access, message types,
prompt templates and tool binding are still LangChain.
