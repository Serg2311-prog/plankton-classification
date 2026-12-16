"""Собрать читаемый HTML из reports/final_report.md."""

from __future__ import annotations

import html
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "final_report.md"
DESTINATION = ROOT / "reports" / "final_report.html"


def inline(text: str) -> str:
    escaped = html.escape(text)
    parts = escaped.split("`")
    rendered = []
    for index, part in enumerate(parts):
        rendered.append(f"<code>{part}</code>" if index % 2 else part)
    merged = "".join(rendered)
    chunks = merged.split("**")
    if len(chunks) % 2 == 1:
        merged = "".join(chunk if index % 2 == 0 else f"<strong>{chunk}</strong>" for index, chunk in enumerate(chunks))
    return merged


def convert(markdown: str) -> str:
    body = []
    paragraph = []
    table = []

    def flush_paragraph() -> None:
        if paragraph:
            body.append("<p>" + inline(" ".join(paragraph)) + "</p>")
            paragraph.clear()

    def flush_table() -> None:
        if not table:
            return
        rows = [row for row in table if not set(row.replace("|", "").strip()) <= {"-", ":"}]
        body.append("<table>")
        for index, row in enumerate(rows):
            cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
            tag = "th" if index == 0 else "td"
            body.append("<tr>" + "".join(f"<{tag}>{inline(cell)}</{tag}>" for cell in cells) + "</tr>")
        body.append("</table>")
        table.clear()

    for raw in markdown.splitlines():
        line = raw.rstrip()
        if line.startswith("|"):
            flush_paragraph()
            table.append(line)
            continue
        flush_table()
        if not line:
            flush_paragraph()
            continue
        if line.startswith("### "):
            flush_paragraph()
            body.append(f"<h3>{inline(line[4:])}</h3>")
        elif line.startswith("## "):
            flush_paragraph()
            body.append(f"<h2>{inline(line[3:])}</h2>")
        elif line.startswith("# "):
            flush_paragraph()
            body.append(f"<h1>{inline(line[2:])}</h1>")
        elif line.startswith("![" ) and "](" in line and line.endswith(")"):
            flush_paragraph()
            caption, _, path = line[2:].partition("](")
            path = path[:-1]
            body.append(f'<figure><img src="{html.escape(path)}" alt="{html.escape(caption)}"><figcaption>{inline(caption)}</figcaption></figure>')
        elif line.startswith("- "):
            flush_paragraph()
            body.append(f"<p class=\"item\">• {inline(line[2:])}</p>")
        else:
            paragraph.append(line)
    flush_paragraph()
    flush_table()
    return "\n".join(body)


def main() -> None:
    document = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Классификация трёх классов планктона WHOI-Plankton</title>
<style>
body {{ font-family: Georgia, serif; max-width: 920px; margin: 2rem auto; line-height: 1.45; color: #1c1c1c; }}
table {{ border-collapse: collapse; margin: 1rem 0; width: 100%; }}
th, td {{ border-bottom: 1px solid #ccc; text-align: left; padding: 0.3rem 0.5rem; vertical-align: top; }}
td:nth-child(n+2), th:nth-child(n+2) {{ text-align: right; }}
code {{ font-family: Consolas, monospace; font-size: 0.92em; }}
img {{ max-width: 100%; height: auto; }}
figure {{ margin: 1.2rem 0; }}
figcaption {{ font-size: 0.9rem; color: #444; }}
</style>
</head>
<body>
{convert(SOURCE.read_text(encoding="utf-8"))}
</body>
</html>
"""
    DESTINATION.write_text(document, encoding="utf-8")
    print(DESTINATION)


if __name__ == "__main__":
    main()
