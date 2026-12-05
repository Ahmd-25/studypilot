"""Build the presentation deck (16:9) with python-pptx.

    python scripts/make_slides.py
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "StudyPilot_Slides.pptx"
ARCH = ROOT / "docs" / "architecture.png"

NAVY = RGBColor(0x1F, 0x35, 0x4E)
ACCENT = RGBColor(0x2E, 0x6D, 0xA4)
LIGHT = RGBColor(0xEE, 0xF2, 0xF7)
GREY = RGBColor(0x44, 0x4A, 0x52)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def new_deck() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def blank(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[6])


def title_bar(slide, text: str, sub: str = "") -> None:
    bar = slide.shapes.add_shape(1, 0, 0, prs_width(slide), Inches(1.25))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    tf = bar.text_frame
    tf.margin_left = Inches(0.55)
    tf.margin_top = Inches(0.12)
    tf.vertical_anchor = 1
    p = tf.paragraphs[0]
    p.text = text
    p.alignment = PP_ALIGN.LEFT
    p.font.size = Pt(30)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.font.name = "Calibri"
    if sub:
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.LEFT
        p2.text = sub
        p2.font.size = Pt(14)
        p2.font.color.rgb = RGBColor(0xC9, 0xD6, 0xE3)


def prs_width(slide):
    return slide.part.package.presentation_part.presentation.slide_width


def bullets(slide, items: list[str], left=0.6, top=1.5, width=12.1, height=5.3, size=18) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for item in items:
        level = 0
        if item.startswith("  "):
            level, item = 1, item.strip()
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = ("• " if level == 0 else "– ") + item
        p.level = level
        p.font.size = Pt(size if level == 0 else size - 2)
        p.font.color.rgb = GREY if level == 0 else RGBColor(0x6B, 0x72, 0x7B)
        p.font.name = "Calibri"
        p.space_after = Pt(10)


def code_block(slide, text: str, left=0.6, top=1.6, width=12.1, height=4.8, size=13) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = RGBColor(0xF7, 0xF8, 0xFA)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(text.splitlines()):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(size)
        p.font.name = "Consolas"
        p.font.color.rgb = RGBColor(0x24, 0x2B, 0x33)


def table(slide, rows: list[list[str]], widths: list[float], top=1.6, size=13) -> None:
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(0.6), Inches(top),
                                   Inches(sum(widths)), Inches(0.42 * len(rows)))
    tbl = shape.table
    for i, w in enumerate(widths):
        tbl.columns[i].width = Inches(w)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.text = value
            cell.text_frame.paragraphs[0].font.size = Pt(size)
            cell.text_frame.paragraphs[0].font.name = "Calibri"
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r == 0 else (LIGHT if r % 2 else WHITE)
            cell.text_frame.paragraphs[0].font.color.rgb = WHITE if r == 0 else GREY
            cell.text_frame.paragraphs[0].font.bold = r == 0


def footer(slide, text: str) -> None:
    box = slide.shapes.add_textbox(Inches(0.6), Inches(6.9), Inches(12), Inches(0.4))
    p = box.text_frame.paragraphs[0]
    p.text = text
    p.font.size = Pt(11)
    p.font.color.rgb = RGBColor(0x8A, 0x92, 0x9B)
    p.alignment = PP_ALIGN.LEFT


def main() -> int:
    prs = new_deck()

    # 1 - title
    s = blank(prs)
    bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    box = s.shapes.add_textbox(Inches(0.9), Inches(2.3), Inches(11.5), Inches(2.2))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "StudyPilot"
    p.font.size = Pt(60)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p2 = tf.add_paragraph()
    p2.text = "a study assistant agent for university courses"
    p2.font.size = Pt(26)
    p2.font.color.rgb = RGBColor(0xC9, 0xD6, 0xE3)
    box2 = s.shapes.add_textbox(Inches(0.9), Inches(5.2), Inches(11.5), Inches(1.4))
    tf2 = box2.text_frame
    p = tf2.paragraphs[0]
    p.text = "AIM414 Autonomous Intelligent Systems  |  final project"
    p.font.size = Pt(16)
    p.font.color.rgb = RGBColor(0xC9, 0xD6, 0xE3)
    p = tf2.add_paragraph()
    p.text = "Ahmed Abdel Nasser Khairy El-Bary 23013451   ·   Ahmed Ayman Hassan Gomaa 23018511"
    p.font.size = Pt(16)
    p.font.color.rgb = WHITE

    # 2 - problem
    s = blank(prs)
    title_bar(s, "The problem", "why a chatbot is not enough")
    bullets(s, [
        "A student says: \"I have the IAS quiz in 3 days, 2 hours a day\".",
        "The work behind that sentence is not chat:",
        "  find the right slides among 324 pages of lecture PDFs",
        "  do the time and grade arithmetic correctly",
        "  remember what was already agreed, so \"make it 5 days\" does not restart",
        "StudyPilot does that loop for one course, and shows where every fact came from.",
    ])
    footer(s, "StudyPilot  |  AIM414")

    # 3 - what it does
    s = blank(prs)
    title_bar(s, "One request, end to end", "the agent decides, we do not script it")
    code_block(s, """student: help me prepare for the IAS quiz in 3 days, 2 hours a day

[01] PLAN     search_course_material({"query": "...", "k": 4})
[01] OBSERVE  IAS_Lec8.pdf p.7, IAS_Lec4.pdf p.1, IAS_Lec3.pdf p.1
[02] PLAN     make_study_plan({"course": "IAS", "topics": [...], "days": 3, "hours_per_day": 2.0})
[02] OBSERVE  3 days x 120 min, 6.0 h total
[03] PLAN     final answer with sources
[03] MEMORY   turn stored  |  stop reason: final_answer""")
    footer(s, "StudyPilot  |  AIM414")

    # 4 - architecture
    s = blank(prs)
    title_bar(s, "Architecture", "LangChain · RAG over the course PDFs · 4 custom tools · MCP")
    s.shapes.add_picture(str(ARCH), Inches(1.95), Inches(1.45), height=Inches(5.45))
    footer(s, "StudyPilot  |  AIM414")

    # 5 - lifecycle
    s = blank(prs)
    title_bar(s, "Agent lifecycle", "visible in every run, saved to runs/*.json")
    bullets(s, [
        "PERCEIVE  goal + memory window + state",
        "PLAN  the model chooses the next action (bind_tools)",
        "ACT  the tool call is validated against its Pydantic schema",
        "OBSERVE  the result comes back as a ToolMessage the model can read",
        "MEMORY  turn stored, state updated (course, topics, hours)",
        "STOP  final answer, 8-step limit, model error, or unrecoverable tool error",
    ])
    footer(s, "no crash path: bad args, tool exceptions and empty results become observations")

    # 6 - tools
    s = blank(prs)
    title_bar(s, "Four custom tools + one built-in", "typed inputs, validated outputs")
    table(s, [
        ["Tool", "Type", "What it does"],
        ["search_course_material", "custom · RAG", "top-4 passages with file + page"],
        ["make_study_plan", "custom", "day-by-day blocks, 50-min units"],
        ["grade_calculator", "custom", "current %, remaining weight, needed average"],
        ["save_study_plan", "custom · writes", "saves a file, asks for confirmation first"],
        ["web_search", "LangChain built-in", "public info only, never course content"],
    ], [3.6, 2.6, 5.9])
    footer(s, "StudyPilot  |  AIM414")

    # 7 - MCP
    s = blank(prs)
    title_bar(s, "MCP: the same tools, over a protocol", "stdio transport")
    bullets(s, [
        "Server: FastMCP exposes make_study_plan and grade_calculator (+ one resource).",
        "Client: keeps one stdio session open on a background thread.",
        "Each MCP tool's JSON schema becomes a Pydantic model, then a LangChain StructuredTool (mcp_*).",
        "python main.py --use-mcp attaches them next to the local tools at runtime.",
        "The trace shows which version the agent called.",
    ], size=19)
    footer(s, "$ python -m studypilot.mcp_server.client --list  ->  ['make_study_plan', 'grade_calculator']")

    # 8 - RAG
    s = blank(prs)
    title_bar(s, "RAG over the real course material", "15 PDFs · 324 pages · 381 chunks")
    bullets(s, [
        "load (pypdf, page by page) → clean → chunk → embed → Chroma → retrieve top 4",
        "Chunk 800 / overlap 100: the corpus is slides, 800 chars ≈ one slide = one idea",
        "Overlap 100 keeps a definition that starts at the bottom of a slide intact",
        "Embeddings: text-embedding-3-small, or a hashed bag-of-words model so it runs with no key",
        "k = 4: about 1,500 characters of evidence, and the model can raise it",
        "Every passage carries file + page, and answers cite (IAS_Lec4.pdf p.15)",
    ], size=17)
    footer(s, "StudyPilot  |  AIM414")

    # 9 - memory
    s = blank(prs)
    title_bar(s, "Memory: follow-ups do not restart", "sliding window + key/value state")
    code_block(s, """turn 1  "plan 3 days for the IAS quiz, 2 hours a day"
        -> search + make_study_plan            (2 tool calls)

turn 2  "make the plan 5 days instead"
        -> make_study_plan, topics reused      (1 tool call)
        state: course=Intelligent Autonomous Systems
               last_topics=PID Control | Workspace Decomposition | Sensors
               hours_per_day=2.0""", top=1.5, height=4.2, size=14)
    footer(s, "StudyPilot  |  AIM414")

    # 10 - evaluation
    s = blank(prs)
    title_bar(s, "Evaluation", "15 tasks: 10 content, 3 planning, 2 grades")
    table(s, [
        ["Metric", "Result", "What it checks"],
        ["tool choice", "15/15", "expected tools appear in the trace"],
        ["grounding", "15/15", "content answers cite a file and page"],
        ["answer shape", "15/15", "plans have days + blocks, grades have numbers"],
        ["stopped cleanly", "15/15", "final answer inside the step limit"],
        ["avg tool steps", "1.13", "no wandering"],
    ], [3.0, 1.8, 7.3])
    box = s.shapes.add_textbox(Inches(0.6), Inches(4.6), Inches(12.1), Inches(1.4))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = ("These numbers come from the offline scripted model, so they validate the pipeline, "
              "the tool contracts and the harness - not the LLM. Re-run with a key for the real number:")
    p.font.size = Pt(15)
    p.font.color.rgb = GREY
    p2 = tf.add_paragraph()
    p2.text = "LLM_PROVIDER=openai python eval/run_eval.py --write"
    p2.font.size = Pt(14)
    p2.font.name = "Consolas"
    p2.font.color.rgb = ACCENT
    footer(s, "StudyPilot  |  AIM414")

    # 11 - limitations
    s = blank(prs)
    title_bar(s, "What breaks, and what we would do next")
    bullets(s, [
        "Hashing embeddings miss paraphrases - fixed by an OpenAI key (or a local sentence-transformer)",
        "No re-ranking and no query rewriting: a vague question can fill all 4 slots from one lecture",
        "Slide formulas come out of the PDF as Unicode fragments - readable, not pretty",
        "Plans are a time heuristic, not a model of what the student already knows",
        "Grade tool handles weighted percentages only (no GPA, no dropped-lowest rules)",
        "Next: a re-ranker, per-topic mastery from the problem sheets, and Arabic retrieval",
    ], size=17)
    footer(s, "StudyPilot  |  AIM414")

    # 12 - demo
    s = blank(prs)
    title_bar(s, "Live demo", "what we will run in front of you")
    bullets(s, [
        "python main.py --demo  - four scenarios, offline, no key",
        "python main.py --ask \"What is the A* evaluation function?\"  - RAG answer with sources",
        "python main.py --ask \"plan 2 days for PID\" --use-mcp  - the MCP tools at runtime",
        "python -m pytest tests -q  - 24 tests: chunking, retrieval, tools, agent, MCP",
        "A trace file from runs/ showing the full lifecycle",
    ], size=18)
    footer(s, "StudyPilot  |  AIM414")

    prs.save(OUT)
    print(f"saved {OUT} ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
