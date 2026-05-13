"""
GRASP Conference Presentation Generator
Creates a 10-slide PowerPoint for a 10-minute conference talk.
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
import os

# ── Paths ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(SCRIPT_DIR, "python", "outputs")
PAPER_FIG_DIR = os.path.join(SCRIPT_DIR, "GRASP_Multi_LLM", "figures")
PAPER_DIR = os.path.join(SCRIPT_DIR, "GRASP_Multi_LLM")
OUT_PATH = os.path.join(SCRIPT_DIR, "GRASP_Presentation.pptx")

# ── Colors ──
BG = RGBColor(0x0A, 0x0F, 0x1E)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xC8, 0xD0, 0xE0)
MUTED = RGBColor(0x80, 0x88, 0xA0)
ACCENT_BLUE = RGBColor(0x00, 0xD4, 0xFF)
ACCENT_GREEN = RGBColor(0x00, 0xFF, 0x88)
ACCENT_AMBER = RGBColor(0xFF, 0xAA, 0x00)
ACCENT_RED = RGBColor(0xFF, 0x47, 0x57)
ACCENT_PURPLE = RGBColor(0x7C, 0x3A, 0xED)
DARK_CARD = RGBColor(0x12, 0x18, 0x2E)

# ── Pipeline layer colors (match Mermaid diagram) ──
C_INPUT  = RGBColor(0x4A, 0x90, 0xD9)
C_KNOW   = RGBColor(0x93, 0x70, 0xDB)
C_REASON = RGBColor(0xD4, 0x7A, 0x00)
C_SAFETY = RGBColor(0xCC, 0x33, 0x33)
C_ACTION = RGBColor(0x2E, 0x9E, 0x5E)
C_OPTIM  = RGBColor(0x7B, 0x68, 0xEE)
C_GOLD   = RGBColor(0xB8, 0x86, 0x0B)


def set_slide_bg(slide, color=BG):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_text_box(slide, left, top, width, height, text, font_size=18,
                 color=WHITE, bold=False, alignment=PP_ALIGN.LEFT, font_name="Calibri"):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.font.name = font_name
    p.alignment = alignment
    return txBox


def add_bullet_slide(slide, bullets, left=0.8, top=2.0, width=8.5, font_size=16, color=LIGHT):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(5.0))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, bullet in enumerate(bullets):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = bullet
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.font.name = "Calibri"
        p.space_after = Pt(8)
        p.level = 0
    return txBox


def add_card(slide, left, top, width, height, fill_color=DARK_CARD):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top),
                                    Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def add_section_title(slide, title, subtitle=None):
    add_text_box(slide, 0.5, 0.3, 9.0, 0.6, title, font_size=28, color=ACCENT_BLUE, bold=True)
    if subtitle:
        add_text_box(slide, 0.5, 0.85, 9.0, 0.5, subtitle, font_size=14, color=MUTED)


def add_image_safe(slide, path, left, top, width=None, height=None):
    if os.path.exists(path):
        kwargs = {"image_file": path, "left": Inches(left), "top": Inches(top)}
        if width:
            kwargs["width"] = Inches(width)
        if height:
            kwargs["height"] = Inches(height)
        slide.shapes.add_picture(**kwargs)
        return True
    return False


def add_grasp_pipeline_slide(prs, blank):
    """Visual recreation of the Mermaid flowchart — the centrepiece slide."""
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide)

    add_text_box(slide, 0.3, 0.05, 9.4, 0.55,
                 "GRASP Decision-Making Pipeline — Full Architecture",
                 font_size=24, color=ACCENT_BLUE, bold=True, alignment=PP_ALIGN.CENTER)
    add_text_box(slide, 0.3, 0.62, 9.4, 0.26,
                 "Inputs  →  RAG-enhanced CoT reasoning  →  3-layer safety validation  →  V2V action  →  DSPy optimisation  |  all within 200 ms",
                 font_size=10, color=MUTED, alignment=PP_ALIGN.CENTER)

    LANE_X = 0.10
    LANE_W = 0.85
    COMP_X = 1.0
    COMP_MAX = 9.70

    lanes = [
        (0.92, 0.90, C_INPUT,  "① INPUT"),
        (2.05, 0.75, C_REASON, "② CONTEXT"),
        (2.95, 0.75, C_SAFETY, "③ SAFETY"),
        (3.87, 0.75, C_ACTION, "④ ACTION"),
        (4.79, 0.95, C_OPTIM,  "⑤ OPTIMIZE"),
    ]
    for ly, lh, lc, llbl in lanes:
        sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                    Inches(LANE_X), Inches(ly), Inches(LANE_W), Inches(lh))
        sh.fill.solid(); sh.fill.fore_color.rgb = lc; sh.line.fill.background()
        tf = sh.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]; p.text = llbl
        p.font.size = Pt(9); p.font.bold = True
        p.font.color.rgb = WHITE; p.alignment = PP_ALIGN.CENTER

    def cbox(left, top, width, height, text, fill, tsize=10):
        sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                    Inches(left), Inches(top), Inches(width), Inches(height))
        sh.fill.solid(); sh.fill.fore_color.rgb = fill
        sh.line.color.rgb = WHITE; sh.line.width = Pt(0.5)
        tf = sh.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]; p.text = text
        p.font.size = Pt(tsize); p.font.bold = True
        p.font.color.rgb = WHITE; p.font.name = "Calibri"
        p.alignment = PP_ALIGN.CENTER

    def rarr(x, cy):
        add_text_box(slide, x, cy - 0.13, 0.28, 0.26, "▶",
                     font_size=11, color=MUTED, alignment=PP_ALIGN.CENTER)

    def darr(cx, y, lbl=None):
        add_text_box(slide, cx - 0.13, y, 0.26, 0.22, "▼",
                     font_size=11, color=MUTED, alignment=PP_ALIGN.CENTER)
        if lbl:
            add_text_box(slide, cx + 0.05, y, 0.75, 0.20, lbl,
                         font_size=8, color=ACCENT_GREEN, alignment=PP_ALIGN.LEFT)

    # ── ROW 1: Inputs ──
    BW = 2.75; GAP1 = 0.225
    R1Y = 0.92; R1H = 0.90
    cbox(COMP_X,                  R1Y, BW, R1H, "🔍 Sensors\n→ Perception Module", C_INPUT)
    cbox(COMP_X + BW + GAP1,      R1Y, BW, R1H, "📚 Knowledge Bases\n→ RAG Engine",    C_KNOW)
    cbox(COMP_X + 2*(BW + GAP1),  R1Y, BW, R1H, "🚗 Vehicle Resources\n→ MCP Interface", C_KNOW)
    for ix in [COMP_X + BW/2,
               COMP_X + BW + GAP1 + BW/2,
               COMP_X + 2*(BW + GAP1) + BW/2]:
        darr(ix, R1Y + R1H)

    # ── ROW 2: Context & Reasoning ──
    R2Y = 2.05; R2H = 0.75; R2CY = R2Y + R2H/2
    CB_W = 4.0; COT_W = COMP_MAX - (COMP_X + CB_W + 0.30)
    cbox(COMP_X, R2Y, CB_W, R2H, "Context Builder", C_REASON)
    rarr(COMP_X + CB_W + 0.02, R2CY)
    cbox(COMP_X + CB_W + 0.30, R2Y, COT_W, R2H, "Chain of Thought\nReasoning", C_REASON)
    darr(COMP_X + CB_W + 0.30 + COT_W/2, R2Y + R2H)

    # ── ROW 3: Safety ──
    R3Y = 2.95; R3H = 0.75; R3CY = R3Y + R3H/2
    GA_W = 4.5; RT_W = COMP_MAX - (COMP_X + GA_W + 0.30)
    cbox(COMP_X, R3Y, GA_W, R3H, "⚠️ Guardrails & Assertions", C_SAFETY)
    add_text_box(slide, COMP_X + GA_W + 0.02, R3CY - 0.30, 0.28, 0.22,
                 "✗", font_size=9, color=ACCENT_RED, alignment=PP_ALIGN.CENTER)
    rarr(COMP_X + GA_W + 0.02, R3CY)
    cbox(COMP_X + GA_W + 0.30, R3Y, RT_W, R3H,
         "🔄 Retry / Self-Correct\n↩ loops back to CoT", C_SAFETY)
    darr(COMP_X + GA_W/2, R3Y + R3H, "✓ Pass")

    # ── ROW 4: Action ──
    R4Y = 3.87; R4H = 0.75; R4CY = R4Y + R4H/2
    AD_W = 1.8; IS_W = 2.5; EX_W = 1.5; GAP4 = 0.25
    V2V_W = COMP_MAX - (COMP_X + AD_W + GAP4 + IS_W + GAP4 + EX_W + GAP4)
    x = COMP_X
    cbox(x, R4Y, AD_W, R4H, "Action\nDecision", C_ACTION)
    x += AD_W; rarr(x + 0.02, R4CY); x += GAP4
    cbox(x, R4Y, IS_W, R4H, "📡 Intention Sharing\nProtocol", C_ACTION)
    x += IS_W; rarr(x + 0.02, R4CY); x += GAP4
    cbox(x, R4Y, EX_W, R4H, "⚡ Execution", C_ACTION)
    x += EX_W; rarr(x + 0.02, R4CY); x += GAP4
    v2v_left = x
    cbox(x, R4Y, V2V_W, R4H, "🌐 V2V\nNetwork", C_ACTION)
    darr(v2v_left + V2V_W/2, R4Y + R4H)

    # ── ROW 5: Optimization ──
    R5Y = 4.79; R5H = 0.95; R5CY = R5Y + R5H/2
    SL_W = 2.0; ME_W = 2.0; DT_W = 2.2; GAP5 = 0.25
    OW_W = COMP_MAX - (COMP_X + SL_W + GAP5 + ME_W + GAP5 + DT_W + GAP5)
    ox = COMP_X
    cbox(ox, R5Y, SL_W, R5H, "📋 Scenario\nLogs", C_OPTIM)
    ox += SL_W; rarr(ox + 0.02, R5CY); ox += GAP5
    cbox(ox, R5Y, ME_W, R5H, "📊 Metric\nEvaluator", C_OPTIM)
    ox += ME_W; rarr(ox + 0.02, R5CY); ox += GAP5
    cbox(ox, R5Y, DT_W, R5H, "🔧 DSPy Teleprompter\n(MIPRO / Bootstrap)", C_OPTIM)
    ox += DT_W; rarr(ox + 0.02, R5CY); ox += GAP5
    cbox(ox, R5Y, OW_W, R5H, "⭐ Optimized\nPrompt Weights", C_GOLD)

    # Feedback loop label
    add_text_box(slide, 0.3, R5Y + R5H + 0.08, 9.4, 0.26,
                 "⭐ Optimized Weights  ⤶  feed back into Context Builder  —  every fleet trip improves the next decision",
                 font_size=10, color=ACCENT_PURPLE, bold=True, alignment=PP_ALIGN.CENTER)

    # Legend strip
    legend_data = [
        (C_INPUT, "Sensors/Perception"), (C_KNOW, "Knowledge/MCP"),
        (C_REASON, "Context & CoT"),      (C_SAFETY, "Safety"),
        (C_ACTION, "Action & V2V"),        (C_OPTIM, "Optimization"),
        (C_GOLD, "Optimized Weights"),
    ]
    lx = 0.3
    for fill, lbl in legend_data:
        sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                    Inches(lx), Inches(6.20), Inches(0.18), Inches(0.15))
        sh.fill.solid(); sh.fill.fore_color.rgb = fill; sh.line.fill.background()
        add_text_box(slide, lx + 0.22, 6.17, 1.12, 0.20, lbl, font_size=8, color=MUTED)
        lx += 1.35

    return slide


def add_pipeline_explanation_slide(prs, blank):
    """Layer-by-layer spoken explanation of the pipeline."""
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide)
    add_section_title(slide, "Pipeline Walk-Through — Layer by Layer",
                      "How each stage contributes to safe, adaptive, and cooperative driving")

    layers = [
        (C_INPUT, "① INPUT LAYER",
         "Sensors → Perception (15 ms): fuses LiDAR, camera, radar.  "
         "Knowledge Bases → RAG Engine (45 ms): retrieves matching traffic laws & past scenarios from a vector store.  "
         "Vehicle Resources → MCP Interface (10 ms): standardised tool access — any LLM can plug in without code changes."),
        (C_REASON, "② CONTEXT & CHAIN-OF-THOUGHT REASONING",
         "Context Builder merges all three inputs into one rich prompt.  "
         "Chain-of-Thought forces the LLM to reason step-by-step "
         "(e.g. 'speed limit is 30 km/h; adjacent vehicle is braking → I should decelerate now') "
         "— making every decision auditable and explainable."),
        (C_SAFETY, "③ SAFETY LAYER — 3-tier guard",
         "Guardrails & Assertions check: (a) output schema, (b) RAG-verified legal compliance, (c) physical feasibility.  "
         "VIOLATION → Retry / Self-Correct sends the error hint back to CoT for re-reasoning (loop).  "
         "PASS → decision proceeds downstream."),
        (C_ACTION, "④ ACTION & V2V BROADCAST",
         "Action Decision selects the optimal manoeuvre.  "
         "Intention Sharing Protocol broadcasts it in natural language — not raw telemetry — to nearby vehicles via V2V.  "
         "Result: vehicles cooperate proactively, not reactively. This single change delivers 91 % collision reduction."),
        (C_OPTIM, "⑤ CONTINUOUS OPTIMIZATION LOOP",
         "V2V logs feed a Metric Evaluator (safety, compliance, latency).  "
         "DSPy Teleprompter (MIPRO / Bootstrap) automatically tunes prompt weights based on fleet outcomes.  "
         "Optimized Weights flow back into the Context Builder — every trip across the fleet makes the next trip safer."),
    ]

    for i, (accent, label, desc) in enumerate(layers):
        y = 1.38 + i * 1.16
        add_card(slide, 0.3, y, 9.4, 1.08)
        sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                    Inches(0.3), Inches(y), Inches(0.12), Inches(1.08))
        sh.fill.solid(); sh.fill.fore_color.rgb = accent; sh.line.fill.background()
        add_text_box(slide, 0.50, y + 0.06, 2.8, 0.35, label,
                     font_size=11, color=WHITE, bold=True)
        add_text_box(slide, 0.50, y + 0.44, 9.0, 0.60, desc,
                     font_size=10, color=LIGHT)

    return slide


def build_presentation():
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]  # blank layout

    # ══════════════════════════════════════════════════
    # SLIDE 1: Title Slide
    # ══════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide)
    add_text_box(slide, 0.5, 1.0, 9.0, 1.0, "GRASP", font_size=54, color=ACCENT_BLUE, bold=True,
                 alignment=PP_ALIGN.CENTER)
    add_text_box(slide, 0.8, 2.2, 8.4, 1.2,
                 "A Scalable RAG-Enhanced Multi-LLM Architecture\nfor Intention-Aware Autonomous Vehicle Decision-Making",
                 font_size=22, color=WHITE, bold=False, alignment=PP_ALIGN.CENTER)
    # Key stats row
    stats = [("91%", "Collision\nReduction"), ("0.945", "Best Weighted\nScore"),
             ("98.2%", "Regulatory\nCompliance"), ("9", "LLMs\nEvaluated")]
    for i, (val, lbl) in enumerate(stats):
        x = 1.0 + i * 2.2
        add_card(slide, x, 3.8, 1.8, 1.3)
        add_text_box(slide, x, 3.9, 1.8, 0.6, val, font_size=26, color=ACCENT_GREEN, bold=True,
                     alignment=PP_ALIGN.CENTER)
        add_text_box(slide, x, 4.5, 1.8, 0.6, lbl, font_size=11, color=MUTED,
                     alignment=PP_ALIGN.CENTER)
    add_text_box(slide, 0.5, 5.5, 9.0, 0.4, "Sudeep Aryan Gaddameedi  •  Mohit Garg  •  Eric Gyamfi",
                 font_size=14, color=LIGHT, alignment=PP_ALIGN.CENTER)
    add_text_box(slide, 0.5, 5.9, 9.0, 0.4,
                 "School of Computing, National College of Ireland, Dublin",
                 font_size=12, color=MUTED, alignment=PP_ALIGN.CENTER)

    # ══════════════════════════════════════════════════
    # SLIDE 2: Problem & Motivation
    # ══════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide)
    add_section_title(slide, "The Problem: Why Do Self-Driving Cars Need Better AI?")
    problems = [
        "🔴  LLMs use static knowledge — traffic laws and rules change, but models don't update",
        "🔴  Vendor lock-in — current systems are tied to one AI provider (e.g., only GPT)",
        "🔴  Cars can't share intentions — they share position data but not WHY they're turning",
        "🔴  No standard architecture — every team builds from scratch, wasting effort",
    ]
    add_bullet_slide(slide, problems, top=1.6, font_size=17)
    add_card(slide, 0.8, 5.0, 8.4, 1.5)
    add_text_box(slide, 1.0, 5.1, 8.0, 0.4, "Our Solution: GRASP", font_size=18,
                 color=ACCENT_GREEN, bold=True)
    add_text_box(slide, 1.0, 5.5, 8.0, 0.8,
                 "A modular framework that gives self-driving cars updatable knowledge (RAG), "
                 "lets them share intentions in plain language (A2A), and works with any AI model (MCP).",
                 font_size=14, color=LIGHT)

    # ══════════════════════════════════════════════════
    # SLIDE 3: Literature Review
    # ══════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide)
    add_section_title(slide, "Related Work — Three Research Threads",
                      "GRASP integrates what each stream lacked individually")

    # Four columns: LLMs in AVs | RAG Systems | Multi-Agent Comms | GRASP fills the gap
    col_data = [
        (ACCENT_BLUE, "🤖 LLMs in AVs",
         "GPT-Driver · LanguageMPC · DiLu\nSACA · SafeDrive · AccidentGPT",
         "Gap: Static knowledge; tied to one provider; no semantic communication"),
        (ACCENT_GREEN, "📚 RAG for AVs",
         "LangChain · LlamaIndex\nR²AG · RAG-KG-IL · MiA-RAG",
         "Gap: General-purpose — not designed for traffic laws, HD maps, or AV scenarios"),
        (ACCENT_AMBER, "📡 Multi-Agent Comms",
         "MAPPO · ISDT · Q-FAIR-MIX\nSAE J2735 · ETSI ITS · C-V2X",
         "Gap: V2X shares telemetry only; MARL needs 2–5M training steps; opaque policies"),
        (ACCENT_RED, "✅ GRASP Fills All Gaps",
         "RAG  +  A2A  +  MCP\nFirst unified framework",
         "Dynamic knowledge · Semantic intent sharing · Vendor-agnostic deployment"),
    ]
    for i, (accent, title, works, gap) in enumerate(col_data):
        x = 0.4 + i * 2.35
        add_card(slide, x, 1.5, 2.15, 4.5)
        add_text_box(slide, x + 0.1, 1.6, 1.95, 0.45, title, font_size=13,
                     color=accent, bold=True)
        add_text_box(slide, x + 0.1, 2.1, 1.95, 0.8, works, font_size=11,
                     color=WHITE)
        # Divider label
        add_text_box(slide, x + 0.1, 2.95, 1.95, 0.25, "▸ Research Gap",
                     font_size=10, color=MUTED)
        add_text_box(slide, x + 0.1, 3.2, 1.95, 1.5, gap, font_size=10,
                     color=LIGHT)

    add_text_box(slide, 0.5, 6.1, 9.0, 0.4,
                 "No prior work integrates RAG knowledge grounding + semantic A2A + MCP standardization in one AV architecture",
                 font_size=12, color=ACCENT_GREEN, bold=True, alignment=PP_ALIGN.CENTER)

    # ══════════════════════════════════════════════════
    # SLIDE 4: GRASP Architecture (Three Pillars + Image)
    # ══════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide)
    add_section_title(slide, "GRASP Architecture — Three Pillars")
    pillars = [
        ("📚", "RAG — Knowledge Layer", "Retrieves traffic laws, HD maps & past scenarios\nfrom a vector database in real-time (~45ms)",
         ACCENT_BLUE),
        ("📡", "A2A — Communication Layer", "Vehicles share planned actions, reasoning\n& confidence in natural language",
         ACCENT_GREEN),
        ("🔌", "MCP — Integration Layer", "Standardized interface to swap AI models\n(GPT-5, Claude 4.5, Gemini 3) without code changes",
         ACCENT_AMBER),
    ]
    for i, (icon, title, desc, accent) in enumerate(pillars):
        y = 1.5 + i * 1.7
        add_card(slide, 0.4, y, 5.5, 1.45)
        add_text_box(slide, 0.55, y + 0.1, 0.55, 0.5, icon, font_size=26)
        add_text_box(slide, 1.2, y + 0.1, 3.5, 0.4, title, font_size=16, color=accent, bold=True)
        add_text_box(slide, 1.2, y + 0.52, 4.6, 0.8, desc, font_size=13, color=LIGHT)
    # System architecture diagram
    arch_img = os.path.join(PAPER_DIR, "System_architecture.png")
    if not add_image_safe(slide, arch_img, 6.1, 1.4, width=3.7, height=4.9):
        # Fallback: show the enhanced architecture diagram
        arch_img2 = os.path.join(PAPER_FIG_DIR, "archicture.png")
        add_image_safe(slide, arch_img2, 6.1, 1.4, width=3.7, height=4.9)
    add_text_box(slide, 6.1, 6.35, 3.7, 0.3, "System Architecture (GRASP)",
                 font_size=9, color=MUTED, alignment=PP_ALIGN.CENTER)
    # Formula
    add_text_box(slide, 0.4, 6.65, 5.6, 0.35,
                 "a*_t = argmax P(a | K_t, Γ_t, Φ_t; θ)  |  Σ Δτ_i ≤ 200ms",
                 font_size=11, color=MUTED, alignment=PP_ALIGN.CENTER)

    # ══════════════════════════════════════════════════
    # SLIDE 5: Full Pipeline Architecture (Mermaid flowchart recreation)
    # ══════════════════════════════════════════════════
    add_grasp_pipeline_slide(prs, blank)

    # ══════════════════════════════════════════════════
    # SLIDE 6: Pipeline Layer-by-Layer Explanation
    # ══════════════════════════════════════════════════
    add_pipeline_explanation_slide(prs, blank)

    # ══════════════════════════════════════════════════
    # SLIDE 7: 7-Step Pipeline
    # ══════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide)
    add_section_title(slide, "How It Works — 7-Step Real-Time Pipeline",
                      "Every driving decision goes through these 7 steps in under 200ms")
    steps = [
        ("👁️", "Perception", "15ms", "Fuse LiDAR, camera, radar data"),
        ("📚", "RAG Retrieval", "45ms", "Retrieve traffic laws & similar past scenarios"),
        ("🔌", "MCP Abstraction", "10ms", "Standardize sensor data for any LLM"),
        ("🧠", "DSPy Decision", "80ms", "LLM reasons with Chain-of-Thought + safety guardrails"),
        ("📡", "A2A Sharing", "25ms", "Broadcast intention to nearby vehicles"),
        ("🛡️", "Safety Check", "15ms", "3-layer validation: schema + laws + physics"),
        ("🔄", "Optimization", "async", "Continuous learning from fleet data"),
    ]
    for i, (icon, name, lat, desc) in enumerate(steps):
        y = 1.5 + i * 0.75
        x = 0.8
        add_text_box(slide, x, y, 0.5, 0.4, icon, font_size=18)
        add_text_box(slide, x + 0.5, y, 2.0, 0.4, name, font_size=14, color=WHITE, bold=True)
        add_text_box(slide, x + 2.8, y, 0.8, 0.4, lat, font_size=12, color=ACCENT_GREEN, bold=True)
        add_text_box(slide, x + 3.8, y, 5.0, 0.4, desc, font_size=13, color=LIGHT)

    # ══════════════════════════════════════════════════
    # SLIDE 5: Intention Sharing (A2A) — Key Result
    # ══════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide)
    add_section_title(slide, "Key Result: Intention Sharing Reduces Collisions by 91%",
                      "Core hypothesis validated — semantic communication is fundamentally better than raw telemetry")
    fig_path = os.path.join(FIG_DIR, "figure_3_intention_sharing.png")
    add_image_safe(slide, fig_path, 0.5, 1.5, width=9.0, height=4.5)
    add_text_box(slide, 0.8, 6.2, 8.4, 0.8,
                 "Without A2A: vehicles guess each other's plans → collisions  |  "
                 "With A2A: vehicles share plans in natural language → proactive coordination",
                 font_size=13, color=LIGHT, alignment=PP_ALIGN.CENTER)

    # ══════════════════════════════════════════════════
    # SLIDE 6: LLM Benchmarking Results
    # ══════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide)
    add_section_title(slide, "First Benchmark: GPT-5 vs Claude 4.5 vs Gemini 3",
                      "9 models evaluated across 59 scenarios and 2,160 trials")
    fig_path = os.path.join(FIG_DIR, "figure_1_overview.png")
    add_image_safe(slide, fig_path, 0.3, 1.4, width=9.4, height=5.0)
    # Winner badges
    add_text_box(slide, 0.5, 6.5, 3.0, 0.4, "🏆 Best: Claude Opus 4.5 (0.945)",
                 font_size=12, color=ACCENT_GREEN, bold=True)
    add_text_box(slide, 3.5, 6.5, 3.0, 0.4, "⚡ Fastest: Gemini 3 Flash (95ms)",
                 font_size=12, color=ACCENT_BLUE, bold=True)
    add_text_box(slide, 6.5, 6.5, 3.0, 0.4, "💰 Best Value: GPT-5 Mini ($0.18/1K)",
                 font_size=12, color=ACCENT_AMBER, bold=True)

    # ══════════════════════════════════════════════════
    # SLIDE 7: RAG Ablation Study
    # ══════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide)
    add_section_title(slide, "RAG Ablation: Each Component Adds Value",
                      "Collision rate drops from 4.2% → 0.4% with full pipeline (only +45ms latency)")
    fig_path = os.path.join(FIG_DIR, "rag_ablation.png")
    add_image_safe(slide, fig_path, 0.5, 1.5, width=9.0, height=4.2)
    # Table summary
    rows = [
        ("No RAG", "91.0%", "4.2%", "150ms"),
        ("+ Traffic Laws", "93.5%", "2.8%", "168ms"),
        ("+ History", "94.2%", "2.1%", "175ms"),
        ("+ HD Maps", "95.1%", "1.5%", "182ms"),
        ("Full Pipeline", "96.8%", "0.4%", "195ms"),
    ]
    header_y = 5.9
    add_text_box(slide, 1.5, header_y, 2.0, 0.3, "Config", font_size=11, color=ACCENT_BLUE, bold=True)
    add_text_box(slide, 3.5, header_y, 1.5, 0.3, "Accuracy", font_size=11, color=ACCENT_BLUE, bold=True)
    add_text_box(slide, 5.0, header_y, 1.5, 0.3, "Collision", font_size=11, color=ACCENT_BLUE, bold=True)
    add_text_box(slide, 6.5, header_y, 1.5, 0.3, "Latency", font_size=11, color=ACCENT_BLUE, bold=True)
    for i, (cfg, acc, col, lat) in enumerate(rows):
        y = header_y + 0.25 + i * 0.22
        c = ACCENT_GREEN if i == 4 else LIGHT
        add_text_box(slide, 1.5, y, 2.0, 0.22, cfg, font_size=10, color=c)
        add_text_box(slide, 3.5, y, 1.5, 0.22, acc, font_size=10, color=c)
        add_text_box(slide, 5.0, y, 1.5, 0.22, col, font_size=10, color=c)
        add_text_box(slide, 6.5, y, 1.5, 0.22, lat, font_size=10, color=c)

    # ══════════════════════════════════════════════════
    # SLIDE 9: Additional Results (Complexity, Latency, Cost)
    # ══════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide)
    add_section_title(slide, "Deep Dive: Complexity, Latency & Cost Analysis",
                      "RAG-enhanced models stay robust; adaptive selection cuts cost 37%")

    # Three-panel layout: figure_2 | figure_4 | figure_5
    panels = [
        (os.path.join(PAPER_FIG_DIR, "figure_2_complexity.png"),
         "Fig 2: Accuracy vs. Scenario Complexity",
         "RAG models maintain >95% in Critical scenarios; non-RAG degrade steeply"),
        (os.path.join(PAPER_FIG_DIR, "figure_4_response_time.png"),
         "Fig 4: Response Time Distribution",
         "Tail latency (P95, P99) critical for safety; Gemini Flash stays under 200ms"),
        (os.path.join(PAPER_FIG_DIR, "figure_5_cost_performance.png"),
         "Fig 5: Cost vs. Performance Tradeoff",
         "GPT-5 Mini: best value ($0.18/1K); Claude Opus: best safety ($3.45/1K)"),
    ]
    for i, (img_path, caption, note) in enumerate(panels):
        x = 0.3 + i * 3.2
        add_image_safe(slide, img_path, x, 1.5, width=3.0, height=3.2)
        add_text_box(slide, x, 4.75, 3.0, 0.35, caption, font_size=10,
                     color=ACCENT_BLUE, bold=True, alignment=PP_ALIGN.CENTER)
        add_text_box(slide, x, 5.15, 3.0, 0.75, note, font_size=9,
                     color=LIGHT, alignment=PP_ALIGN.CENTER)

    add_text_box(slide, 0.5, 6.1, 9.0, 0.4,
                 "Adaptive model selection: fast models for simple decisions, premium for critical intersections → 37% cost reduction with 96.2% accuracy",
                 font_size=11, color=ACCENT_GREEN, bold=True, alignment=PP_ALIGN.CENTER)

    # ══════════════════════════════════════════════════
    # SLIDE 10: Demo Slide
    # ══════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide)
    add_section_title(slide, "🎮  Live Demo")
    add_text_box(slide, 0.5, 1.5, 9.0, 0.6,
                 "Interactive Web-Based Simulation + Python Highway-Env Backend",
                 font_size=18, color=WHITE, alignment=PP_ALIGN.CENTER)
    demo_items = [
        ("1️⃣", "Traffic Simulation", "Watch vehicles navigate 8 real-world scenarios"),
        ("2️⃣", "Toggle A2A ON/OFF", "See collisions happen without intention sharing"),
        ("3️⃣", "RAG Knowledge Retrieval", "Query the knowledge base for traffic regulations"),
        ("4️⃣", "Pipeline Visualization", "See the 7-step decision pipeline in real-time"),
        ("5️⃣", "Results Dashboard", "Interactive charts from the paper"),
    ]
    for i, (num, title, desc) in enumerate(demo_items):
        y = 2.5 + i * 0.9
        add_card(slide, 1.2, y, 7.6, 0.75)
        add_text_box(slide, 1.4, y + 0.05, 0.5, 0.3, num, font_size=18)
        add_text_box(slide, 2.0, y + 0.05, 3.0, 0.3, title, font_size=16, color=ACCENT_BLUE, bold=True)
        add_text_box(slide, 2.0, y + 0.35, 6.5, 0.3, desc, font_size=13, color=LIGHT)

    # ══════════════════════════════════════════════════
    # SLIDE 11: Contributions & Future Work
    # ══════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide)
    add_section_title(slide, "Key Contributions & Future Work")
    contribs = [
        "1.  GRASP Framework — first to integrate RAG + A2A + MCP for autonomous vehicles",
        "2.  First benchmark of GPT-5, Claude 4.5, Gemini 3 in safety-critical AV scenarios",
        "3.  MCP enables 92% code reuse, reduces integration from weeks → hours",
        "4.  Hybrid safety: DSPy guardrails + RAG compliance + deterministic fallback",
        "5.  91% collision reduction validated across 59 scenarios, 2,160 trials",
    ]
    add_bullet_slide(slide, contribs, top=1.4, font_size=16, color=LIGHT)
    add_text_box(slide, 0.8, 5.0, 4.0, 0.4, "Future Research:", font_size=16,
                 color=ACCENT_AMBER, bold=True)
    future = [
        "•  Multi-modal RAG (vision + language)",
        "•  Federated learning for privacy-preserving knowledge sharing",
        "•  Edge-optimized models for sub-50ms latency",
        "•  Formal verification for ISO 26262 ASIL-D certification",
    ]
    add_bullet_slide(slide, future, top=5.4, font_size=14, color=MUTED)

    # ══════════════════════════════════════════════════
    # SLIDE 12: Thank You / Q&A
    # ══════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide)
    add_text_box(slide, 0.5, 1.5, 9.0, 1.0, "Thank You!", font_size=48, color=ACCENT_BLUE,
                 bold=True, alignment=PP_ALIGN.CENTER)
    add_text_box(slide, 0.5, 2.8, 9.0, 0.6, "Questions & Discussion",
                 font_size=24, color=WHITE, alignment=PP_ALIGN.CENTER)
    # Summary stats
    summary = [
        ("91%", "Collision Reduction"),
        ("0.945", "Best Score (Claude Opus 4.5)"),
        ("98.2%", "Regulatory Compliance"),
        ("<200ms", "Real-Time Response"),
    ]
    for i, (val, lbl) in enumerate(summary):
        x = 0.8 + i * 2.3
        add_card(slide, x, 3.8, 2.0, 1.2)
        add_text_box(slide, x, 3.9, 2.0, 0.5, val, font_size=22, color=ACCENT_GREEN, bold=True,
                     alignment=PP_ALIGN.CENTER)
        add_text_box(slide, x, 4.4, 2.0, 0.5, lbl, font_size=11, color=MUTED,
                     alignment=PP_ALIGN.CENTER)
    add_text_box(slide, 0.5, 5.5, 9.0, 0.4,
                 "Sudeep Aryan Gaddameedi  |  x24277487@student.ncirl.ie",
                 font_size=14, color=LIGHT, alignment=PP_ALIGN.CENTER)
    add_text_box(slide, 0.5, 5.9, 9.0, 0.4,
                 "School of Computing, National College of Ireland, Dublin",
                 font_size=12, color=MUTED, alignment=PP_ALIGN.CENTER)

    # ── Save ──
    prs.save(OUT_PATH)
    print(f"\n  [OK] Presentation saved to: {OUT_PATH}")
    print(f"  Total slides: {len(prs.slides)} (expected 14)")


if __name__ == "__main__":
    build_presentation()
