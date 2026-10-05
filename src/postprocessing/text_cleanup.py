"""
Post-processing and Context Tracking Utilities for Document OCR Engine.
Applies anti-hallucination heading tracking, context-bleed cleanup, and Markdown standardization.
"""

import re
from typing import Dict, List, Set


def extract_headings(text: str) -> str:
    """
    Extract the most recent heading for each Markdown level (#..####).
    Returns formatted string: '# Heading 1 | ## Heading 2 | ### Heading 3'
    """
    if not text:
        return ""
    headings = re.findall(r'^(#{1,4}\s+.+)$', text, re.MULTILINE)
    if not headings:
        return ""
    last_per_level: Dict[int, str] = {}
    for h in headings:
        level = len(h) - len(h.lstrip('#'))
        last_per_level[level] = h.strip()
    return " | ".join(last_per_level[k] for k in sorted(last_per_level))


def parse_heading_levels(context_str: str) -> List[str]:
    """Parse heading context string into a list of heading titles."""
    if not context_str:
        return []
    res = []
    for part in context_str.split(" | "):
        part = part.strip()
        if part.startswith("#"):
            res.append(part.lstrip('#').strip())
    return res


def merge_heading_contexts(ctx_a: str, ctx_b: str) -> str:
    """
    Merge two heading contexts, giving precedence to new headings from ctx_b.
    """
    if not ctx_a:
        return ctx_b
    if not ctx_b:
        return ctx_a

    def parse(ctx: str) -> Dict[int, str]:
        res = {}
        for part in ctx.split(" | "):
            part = part.strip()
            if part.startswith("#"):
                lvl = len(part) - len(part.lstrip('#'))
                res[lvl] = part
        return res

    merged = parse(ctx_a)
    merged.update(parse(ctx_b))
    return " | ".join(merged[k] for k in sorted(merged))


def context_to_vlm_prompt(heading_context: str) -> str:
    """
    Convert heading context to plain-text system instructions for VLM.
    Prevents the Vision model from copying or echoing Markdown headings unnecessarily.
    """
    if not heading_context:
        return ""

    level_names = {
        1: "Major Section / Part",
        2: "Chapter / Module",
        3: "Topic / Subsection",
        4: "Sub-clause",
    }

    lines = ["Document Context (Hierarchy):", "You are currently reading inside:"]
    for part in heading_context.split(" | "):
        part = part.strip()
        if not part.startswith("#"):
            continue
        level = len(part) - len(part.lstrip('#'))
        title = part.lstrip('#').strip()
        label = level_names.get(level, f"Level {level}")
        suffix = " (content continues onto this page)" if level >= 3 else ""
        lines.append(f"  - {label}: {title}{suffix}")

    lines += [
        "",
        "CRITICAL ANTI-HALLUCINATION RULES:",
        "  - DO NOT output the context headings above unless they are physically printed on this page image.",
        "  - DO NOT close sections by echoing context headings at the end of the page.",
        "  - If the page starts with continuation text, extract it directly without inventing a title.",
        "  - If a new heading is visibly printed in the image, format it properly using Markdown (#, ##, ###).",
    ]
    return "\n".join(lines)


def clean_context_bleed(text: str, heading_context: str = "") -> str:
    """
    Remove context bleed artifacts:
    1. Single-line breadcrumbs like '# Topic 1 | ## Section 2'
    2. Trailing echo headings at the bottom of the page that match previous context.
    """
    if not text:
        return ""

    lines = text.split("\n")
    cleaned: List[str] = []

    # 1. Clean single-line breadcrumb leaks
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#") and re.search(r'\s*[|>]\s*#{1,6}\s', stripped):
            continue
        cleaned.append(line)

    # 2. Clean trailing echo headings
    if heading_context:
        context_titles: Set[str] = set()
        for part in heading_context.split(" | "):
            part = part.strip()
            if part.startswith("#"):
                context_titles.add(part.lower())
                context_titles.add(part.lstrip('#').strip().lower())

        while cleaned:
            last = cleaned[-1].strip()
            if not last:
                cleaned.pop()
            elif last.lower() in context_titles:
                cleaned.pop()
            elif last.startswith("#"):
                last_title = last.lstrip('#').strip().lower()
                if last_title in context_titles:
                    cleaned.pop()
                else:
                    break
            else:
                break

    return "\n".join(cleaned)
