"""Build unified, PDF-exportable E:\\Projects\\BimodalPsycheAI\\report.html."""
from __future__ import annotations

import html
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
METH_PATH = REPO_ROOT / "ml-training" / "methodology.md"
AUDIT_DIR = REPO_ROOT / "ml-training" / "outputs" / "documentation_audit_v1"
CPU_BENCH_PATH = REPO_ROOT / "ml-training" / "outputs" / "ml_engine_benchmark_v1" / "cpu_benchmark_metrics.json"
OUT_HTML = REPO_ROOT / "report.html"


def _protect_math_and_code(text: str) -> Tuple[str, List[str]]:
    """Temporarily replace fenced code, inline code, and $$...$$ / $...$ math with placeholders."""
    tokens: List[str] = []

    def _stash(val: str) -> str:
        idx = len(tokens)
        tokens.append(val)
        return f"\x00TOK{idx}\x00"

    # Inline code first inside lines (fenced code handled at block level)
    text = re.sub(r"`([^`]+)`", lambda m: _stash(f"<code>{html.escape(m.group(1))}</code>"), text)
    # Display math $$...$$
    text = re.sub(r"\$\$(.+?)\$\$", lambda m: _stash(f'<div class="math-display">$${m.group(1)}$$</div>'), text, flags=re.DOTALL)
    # Inline math $...$ (avoid matching currency like $100 if any, though methodology uses LaTeX)
    text = re.sub(r"\$([^\n\$]+?)\$", lambda m: _stash(f'<span class="math-inline">${m.group(1)}$</span>'), text)
    return text, tokens


def _restore_tokens(text: str, tokens: List[str]) -> str:
    for i, val in enumerate(tokens):
        text = text.replace(f"\x00TOK{i}\x00", val)
    return text


def _inline_md(line: str) -> str:
    stashed, tokens = _protect_math_and_code(line)
    esc = html.escape(stashed)
    esc = re.sub(r"\*\*([^\*]+)\*\*", r"<strong>\1</strong>", esc)
    esc = re.sub(r"\*([^\*]+)\*", r"<em>\1</em>", esc)
    esc = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', esc)
    return _restore_tokens(esc, tokens)


def _split_md_table_row(row: str) -> List[str]:
    """Split a Markdown table row by | while ignoring | inside $...$ or backticks."""
    cells: List[str] = []
    cur: List[str] = []
    in_math = False
    in_code = False
    i = 0
    s = row.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    while i < len(s):
        ch = s[i]
        if ch == "`":
            in_code = not in_code
            cur.append(ch)
        elif ch == "$" and not in_code:
            in_math = not in_math
            cur.append(ch)
        elif ch == "|" and not in_math and not in_code:
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    cells.append("".join(cur).strip())
    return cells


def _md_block_to_html(md_text: str) -> str:
    """Convert a methodology section Markdown block to clean semantic HTML."""
    lines = md_text.splitlines()
    out: List[str] = []
    i = 0
    n = len(lines)

    while i < n:
        ln = lines[i]
        stripped = ln.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            out.append("<hr>")
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines: List[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            body = html.escape("\n".join(code_lines))
            cls = f' class="language-{html.escape(lang)}"' if lang else ""
            out.append(f"<pre><code{cls}>{body}</code></pre>")
            continue

        # Display math block on its own lines
        if stripped.startswith("$$"):
            math_lines = [stripped]
            if not (stripped.endswith("$$") and len(stripped) > 2):
                i += 1
                while i < n:
                    math_lines.append(lines[i])
                    if lines[i].strip().endswith("$$"):
                        break
                    i += 1
            out.append(f'<div class="math-display">{"\n".join(math_lines)}</div>')
            i += 1
            continue

        # Headings
        hm = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            txt = _inline_md(hm.group(2))
            out.append(f"<h{lvl}>{txt}</h{lvl}>")
            i += 1
            continue

        # Table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-\|]+\|$", lines[i + 1].strip()):
            headers = _split_md_table_row(stripped)
            i += 2  # skip header + separator
            rows: List[List[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_split_md_table_row(lines[i]))
                i += 1
            tbl = ['<div class="table-wrap"><table><thead><tr>']
            for h in headers:
                tbl.append(f"<th>{_inline_md(h)}</th>")
            tbl.append("</tr></thead><tbody>")
            for r in rows:
                tbl.append("<tr>")
                for c in r:
                    tbl.append(f"<td>{_inline_md(c)}</td>")
                tbl.append("</tr>")
            tbl.append("</tbody></table></div>")
            out.append("".join(tbl))
            continue

        # Blockquote
        if stripped.startswith(">"):
            bq_lines: List[str] = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(f'<blockquote class="callout">{"<br>".join(_inline_md(x) for x in bq_lines if x)}</blockquote>')
            continue

        # Unordered list
        if re.match(r"^[-*]\s+", stripped):
            items: List[str] = []
            while i < n and re.match(r"^\s*[-*]\s+", lines[i]):
                item_txt = re.sub(r"^\s*[-*]\s+", "", lines[i])
                items.append(f"<li>{_inline_md(item_txt)}</li>")
                i += 1
            out.append(f"<ul>{''.join(items)}</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                item_txt = re.sub(r"^\s*\d+\.\s+", "", lines[i])
                items.append(f"<li>{_inline_md(item_txt)}</li>")
                i += 1
            out.append(f"<ol>{''.join(items)}</ol>")
            continue

        # Paragraph
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith("```")
                or nxt.startswith("|")
                or nxt.startswith(">")
                or nxt.startswith("$$")
                or re.match(r"^[-*]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            i += 1
        out.append(f"<p>{_inline_md(' '.join(para_lines))}</p>")

    return "\n".join(out)


def main() -> None:
    meth_lines = METH_PATH.read_text(encoding="utf-8").splitlines()
    vmap = json.loads((AUDIT_DIR / "visual_section_map.json").read_text(encoding="utf-8"))
    cpu = json.loads(CPU_BENCH_PATH.read_text(encoding="utf-8"))

    figs_by_sec: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for fig in vmap["all_visualizations"]:
        figs_by_sec[int(fig["target_section_num"])].append(fig)

    sections = vmap["methodology_sections"]
    toc_links: List[str] = [
        '<a href="#exec-summary" class="toc-link">Executive Summary</a>',
    ]
    section_html_parts: List[str] = []

    for sec in sections:
        snum = int(sec["section_num"])
        heading = sec["heading"]
        anchor = sec["anchor_id"]
        start_idx = int(sec["start_line"]) - 1
        end_idx = int(sec["end_line"])
        # Skip the ## heading line itself when rendering body, render explicit h2 with anchor
        body_lines = meth_lines[start_idx + 1 : end_idx]
        body_html = _md_block_to_html("\n".join(body_lines))

        figs_html = ""
        if figs_by_sec.get(snum):
            fig_cards = []
            for fig in figs_by_sec[snum]:
                rel = fig["rel_path"]
                assert (REPO_ROOT / rel).exists(), f"Missing PNG: {REPO_ROOT / rel}"
                cap = html.escape(fig["caption"])
                fnum = html.escape(fig["figure_num"])
                fig_cards.append(
                    f'<figure class="report-figure">'
                    f'<img src="{rel}" alt="{fnum}: {cap}">'
                    f'<figcaption><strong>{fnum}.</strong> {cap}</figcaption>'
                    f"</figure>"
                )
            figs_html = '<div class="figure-gallery">\n' + "\n".join(fig_cards) + "\n</div>"

        page_break = ' major-section' if snum in (1, 21, 22, 23, 25, 26) else ''
        toc_links.append(f'<a href="#{html.escape(anchor)}" class="toc-link">{html.escape(heading)}</a>')
        section_html_parts.append(
            f'<section id="{html.escape(anchor)}" class="meth-section{page_break}">\n'
            f'<h2>{_inline_md(heading)}</h2>\n'
            f"{body_html}\n"
            f"{figs_html}\n"
            f"</section>"
        )

    toc_links.append('<a href="#sec-27-priority4" class="toc-link">27. Priority 4: ml-engine/ CPU Inference &amp; Benchmark</a>')

    sec27_html = f"""
<section id="sec-27-priority4" class="meth-section major-section">
<h2>27. Priority 4: Production <code>ml-engine/</code> CPU Inference &amp; Benchmark Summary</h2>
<p>Priority 4 deploys the frozen Phase 24 <code>Train + Dev</code> (N=219 / N=211) pipelines into the CPU-compatible FastAPI inference service (<code>ml-engine/</code>) with strict <code>MlAnalysisClient</code> contract alignment (<code>fail-on-unknown-properties=true</code>) and zero test-split leakage (<code>test_pids_in_training = 0</code>).</p>

<h3>1. FastAPI Endpoints &amp; Backend Contract</h3>
<div class="table-wrap"><table>
<thead><tr><th>Method</th><th>Route</th><th>Schema</th><th>Purpose</th></tr></thead>
<tbody>
<tr><td><code>GET</code></td><td><code>/health</code></td><td>Health + Registry JSON</td><td>Reports <code>ModelRegistry</code> readiness, 11 loaded artifacts, and <code>test_pids_in_training=0</code></td></tr>
<tr><td><code>POST</code></td><td><code>/orchestrator/sentiment</code></td><td><code>{{"sentiment_score"}}</code></td><td>VADER compound sentiment ([-1.0, 1.0])</td></tr>
<tr><td><code>POST</code></td><td><code>/orchestrator/crisis</code></td><td><code>{{"is_crisis"}}</code></td><td>Rule-based crisis keyword screening</td></tr>
<tr><td><code>POST</code></td><td><code>/analyze/text/</code></td><td>Strict 4-field <code>ModelAnalysisResult</code></td><td>Unimodal DistilBERT (<code>whole__median</code> / <code>whole__mean_std</code>)</td></tr>
<tr><td><code>POST</code></td><td><code>/analyze/voice/</code></td><td>Strict 4-field <code>ModelAnalysisResult</code></td><td>Unimodal 124-d MFCC + eGeMAPS acoustic screening</td></tr>
<tr><td><code>POST</code></td><td><code>/fusion/</code></td><td>Strict 4-field <code>ModelAnalysisResult</code></td><td>Late-convex score/probability blend (0.10 voice / 0.90 text)</td></tr>
<tr><td><code>POST</code></td><td><code>/fusion/multimodal</code></td><td><code>MultimodalFusionResponse</code></td><td>Full Phase 24 Early Fusion (<code>early_ridge</code> + dynamic <code>K&gt;=3</code> <code>early_logreg</code>), ASR, and fallbacks</td></tr>
</tbody>
</table></div>

<h3>2. CPU Latency &amp; Peak RSS Benchmark (Synthetic 10.0s WAV, <code>bert_device={cpu['bert_device']}</code>)</h3>
<div class="table-wrap"><table>
<thead><tr><th>Pipeline Stage</th><th>Measured Latency (s)</th><th>Memory (RSS)</th></tr></thead>
<tbody>
<tr><td><strong>Startup <code>ModelRegistry.load_all()</code></strong></td><td>{cpu['startup_load_sec']:.4f}</td><td>{cpu['rss_after_load_mb']:,.2f} MB</td></tr>
<tr><td><strong>Audio Extraction (124-d MFCC + eGeMAPS)</strong></td><td>{cpu['audio_extraction_sec']:.4f}</td><td>&mdash;</td></tr>
<tr><td><strong>Faster-Whisper <code>small.en</code> ASR (<code>int8</code>)</strong></td><td>{cpu['faster_whisper_asr_sec']:.4f}</td><td>&mdash;</td></tr>
<tr><td><strong>DistilBERT Encoding (W=250, S=190)</strong></td><td>{cpu['distilbert_encoding_sec']:.4f}</td><td>&mdash;</td></tr>
<tr><td><strong>End-to-End <code>/fusion/multimodal</code> (Audio + Text)</strong></td><td>{cpu['end_to_end_fusion_with_text_sec']:.4f}</td><td><strong>{cpu['peak_rss_mb']:,.2f} MB peak</strong></td></tr>
</tbody>
</table></div>
<ul>
<li><strong>Automated Test Verification</strong>: <code>ml-engine/tests/test_ml_engine_priority4.py</code> (<strong>6 passed, 0 failed</strong>); <code>ml-training/code/tests</code> (<strong>160 passed, 0 failed</strong>).</li>
</ul>
</section>
"""

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>BimodalPsycheAI — Complete Technical Methodology &amp; Deployment Report</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<style>
:root {{
    --primary: #1e3d59;
    --primary-dark: #0f2438;
    --accent: #0f766e;
    --warn: #b91c1c;
    --bg: #f8fafc;
    --surface: #ffffff;
    --text: #1e293b;
    --muted: #475569;
    --border: #cbd5e1;
}}
* {{ box-sizing: border-box; }}
body {{
    margin: 0;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.62;
    font-size: 15px;
}}
.sidebar {{
    position: fixed;
    top: 0; left: 0; bottom: 0;
    width: 290px;
    background: var(--primary-dark);
    color: #e2e8f0;
    overflow-y: auto;
    padding: 1.25rem 1rem;
    z-index: 100;
}}
.sidebar h3 {{
    font-size: 0.95rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94a3b8;
    margin: 0 0 0.75rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid #334155;
}}
.toc-link {{
    display: block;
    color: #cbd5e1;
    text-decoration: none;
    font-size: 0.82rem;
    padding: 0.35rem 0.5rem;
    border-radius: 4px;
    margin-bottom: 0.15rem;
    transition: background 0.15s;
}}
.toc-link:hover, .toc-link.active {{
    background: rgba(255,255,255,0.12);
    color: #ffffff;
}}
.print-btn {{
    position: fixed;
    right: 24px;
    bottom: 24px;
    z-index: 200;
    background: var(--primary);
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 0.75rem 1.2rem;
    font-weight: 600;
    font-size: 0.92rem;
    cursor: pointer;
    box-shadow: 0 6px 18px rgba(15, 36, 56, 0.25);
}}
.print-btn:hover {{ background: var(--primary-dark); }}
.main-content {{
    margin-left: 290px;
    padding: 2rem 2.5rem 4rem 2.5rem;
    max-width: 1120px;
}}
.cover-block {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 6px solid var(--primary);
    border-radius: 8px;
    padding: 2rem;
    margin-bottom: 2rem;
}}
.cover-block h1 {{
    margin: 0 0 0.5rem 0;
    color: var(--primary-dark);
    font-size: 1.85rem;
    line-height: 1.25;
}}
.meta-badges {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin: 0.85rem 0;
}}
.badge {{
    display: inline-block;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: #e0f2fe;
    color: #0369a1;
}}
.badge-green {{ background: #dcfce7; color: #15803d; }}
.disclaimer-box {{
    margin-top: 1rem;
    padding: 0.85rem 1rem;
    background: #fef2f2;
    border-left: 4px solid var(--warn);
    color: #7f1d1d;
    font-size: 0.88rem;
    border-radius: 4px;
}}
.exec-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 1rem;
    margin: 1.25rem 0;
}}
.kpi {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.9rem 1rem;
}}
.kpi-title {{ font-size: 0.76rem; text-transform: uppercase; color: var(--muted); font-weight: 700; }}
.kpi-val {{ font-size: 1.35rem; font-weight: 800; color: var(--primary-dark); margin: 0.2rem 0; }}
.kpi-sub {{ font-size: 0.8rem; color: var(--muted); }}
.meth-section {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.65rem 1.85rem;
    margin-bottom: 1.75rem;
}}
h2 {{ color: var(--primary-dark); border-bottom: 2px solid var(--border); padding-bottom: 0.4rem; margin-top: 0; }}
h3 {{ color: var(--primary); margin-top: 1.4rem; }}
h4, h5 {{ color: #334155; margin-top: 1.1rem; }}
code {{
    background: #f1f5f9;
    padding: 0.12rem 0.35rem;
    border-radius: 3px;
    font-family: Consolas, "Courier New", monospace;
    font-size: 0.88em;
}}
pre {{
    background: #0f172a;
    color: #e2e8f0;
    padding: 0.9rem 1rem;
    border-radius: 6px;
    overflow-x: auto;
    font-size: 0.82rem;
}}
pre code {{ background: transparent; padding: 0; color: inherit; }}
.callout {{
    background: #f8fafc;
    border-left: 4px solid var(--primary);
    padding: 0.75rem 1rem;
    margin: 1rem 0;
    color: #334155;
}}
.table-wrap {{ overflow-x: auto; margin: 1rem 0; }}
table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.85rem;
}}
th, td {{
    border: 1px solid var(--border);
    padding: 0.45rem 0.6rem;
    text-align: left;
    vertical-align: top;
}}
th {{ background: #f1f5f9; color: var(--primary-dark); font-weight: 700; }}
tr:nth-child(even) td {{ background: #f8fafc; }}
.figure-gallery {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 1.2rem;
    margin-top: 1.4rem;
}}
.report-figure {{
    margin: 0;
    padding: 0.75rem;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: #ffffff;
}}
.report-figure img {{
    width: 100%;
    height: auto;
    display: block;
    cursor: zoom-in;
}}
.report-figure figcaption {{
    margin-top: 0.55rem;
    font-size: 0.82rem;
    color: var(--muted);
    line-height: 1.4;
}}
.lightbox {{
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(15, 23, 42, 0.88);
    z-index: 500;
    align-items: center;
    justify-content: center;
    padding: 2rem;
}}
.lightbox.open {{ display: flex; }}
.lightbox img {{ max-width: 94vw; max-height: 86vh; background: #fff; border-radius: 6px; }}

@media print {{
    @page {{ size: A4; margin: 16mm 14mm; }}
    body {{
        background: #ffffff;
        color: #000000;
        font-size: 9.5pt;
        line-height: 1.45;
        -webkit-print-color-adjust: exact;
        print-color-adjust: exact;
    }}
    .sidebar, .print-btn, .lightbox {{ display: none !important; }}
    .main-content {{
        margin-left: 0 !important;
        padding: 0 !important;
        max-width: none !important;
        width: 100% !important;
    }}
    .cover-block, .meth-section {{
        border: none;
        padding: 0;
        margin-bottom: 14pt;
    }}
    .major-section {{ break-before: page; page-break-before: always; }}
    h1, h2, h3, h4, h5 {{ break-after: avoid; page-break-after: avoid; }}
    figure, table, pre, blockquote, .callout, .kpi {{
        break-inside: avoid;
        page-break-inside: avoid;
    }}
    .table-wrap {{ overflow: visible !important; }}
    table {{ width: 100%; table-layout: auto; font-size: 8pt; word-wrap: break-word; }}
    th, td {{ padding: 3pt 4pt; }}
    .figure-gallery {{ display: block; }}
    .report-figure {{ margin-bottom: 10pt; }}
    .report-figure img {{ max-width: 100%; max-height: 210mm; object-fit: contain; }}
}}
</style>
</head>
<body>

<nav class="sidebar" aria-label="Table of Contents">
    <h3>BimodalPsycheAI Report</h3>
    {"".join(toc_links)}
</nav>

<button class="print-btn" onclick="window.print()">Export / Save as PDF</button>

<main class="main-content">
    <header id="exec-summary" class="cover-block">
        <h1>BimodalPsycheAI: End-to-End Methodology, Official Test Evaluation &amp; CPU Deployment Report</h1>
        <p style="margin:0.25rem 0;color:var(--muted);">Version 1.0 &middot; Date: 2026-12-01 &middot; E-DAIC Benchmark (Phases 1&ndash;24) &amp; Priority 4 <code>ml-engine/</code> Deployment</p>
        <div class="meta-badges">
            <span class="badge">Train N=163 &middot; Dev N=56</span>
            <span class="badge badge-green">Official Test N=56 (One-Time Holdout, Zero Leakage)</span>
            <span class="badge">42 Inline Figures &middot; Sections 1&ndash;27</span>
        </div>
        <div class="exec-grid">
            <div class="kpi"><div class="kpi-title">Primary Cls (Whole Med, Test ASR)</div><div class="kpi-val">0.6977 F1</div><div class="kpi-sub">ROC-AUC 0.8552 &middot; N=56</div></div>
            <div class="kpi"><div class="kpi-title">Long-Session Cls (Concat, Test Ref)</div><div class="kpi-val">0.6667 F1</div><div class="kpi-sub">ROC-AUC 0.8548 &middot; N=45 (K&ge;3)</div></div>
            <div class="kpi"><div class="kpi-title">Primary Reg (Early Ridge, Test Ref)</div><div class="kpi-val">0.5330 CCC</div><div class="kpi-sub">RMSE 5.6255 &middot; Test ASR CCC 0.4495</div></div>
            <div class="kpi"><div class="kpi-title">Fallback Reg (Late Convex, Test ASR)</div><div class="kpi-val">6.3843 RMSE</div><div class="kpi-sub">0.10 audio / 0.90 text &middot; N=56</div></div>
        </div>
        <div class="disclaimer-box">
            <strong>Non-Diagnostic Clinical Screening-Support Disclaimer:</strong> All acoustic, ASR, linguistic, and multimodal outputs reported herein are research and screening-support estimates only. They do not constitute a standalone clinical depression diagnosis or substitute for evaluation by a qualified mental health professional.
        </div>
    </header>

    {"".join(section_html_parts)}

    {sec27_html}
</main>

<div id="lightbox" class="lightbox" onclick="this.classList.remove('open')">
    <img id="lightboxImg" src="" alt="">
</div>

<script>
document.addEventListener("DOMContentLoaded", function () {{
    if (typeof renderMathInElement === "function") {{
        renderMathInElement(document.body, {{
            delimiters: [
                {{left: "$$", right: "$$", display: true}},
                {{left: "$", right: "$", display: false}}
            ],
            throwOnError: false
        }});
    }}
    document.querySelectorAll(".report-figure img").forEach(img => {{
        img.addEventListener("click", () => {{
            document.getElementById("lightboxImg").src = img.getAttribute("src");
            document.getElementById("lightbox").classList.add("open");
        }});
    }});
    const links = Array.from(document.querySelectorAll(".toc-link"));
    const secs = links.map(a => document.querySelector(a.getAttribute("href"))).filter(Boolean);
    window.addEventListener("scroll", () => {{
        let cur = 0;
        const y = window.scrollY + 120;
        secs.forEach((s, idx) => {{ if (s.offsetTop <= y) cur = idx; }});
        links.forEach((l, idx) => l.classList.toggle("active", idx === cur));
    }}, {{passive: true}});
}});
window.addEventListener("beforeprint", () => {{
    document.querySelectorAll("img").forEach(img => {{ img.loading = "eager"; }});
}});
</script>
</body>
</html>
"""
    OUT_HTML.write_text(full_html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes, {len(sections)} methodology sections + Sec 27 + {len(vmap['all_visualizations'])} figures)")


if __name__ == "__main__":
    main()
