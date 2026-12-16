"""Исполнить ноутбук в текущем процессе и записать выводы ячеек.

Jupyter в этом окружении не устанавливается. Скрипт выполняет ячейки по порядку,
сохраняет текстовый вывод, таблицы и открытые рисунки.
"""

from __future__ import annotations

import ast
import base64
import io
import json
import sys
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "plankton_classification_final.ipynb"


def split_last_expression(source: str) -> tuple[str, str | None]:
    tree = ast.parse(source)
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        return source, None
    last = ast.get_source_segment(source, tree.body[-1])
    module = ast.Module(body=tree.body[:-1], type_ignores=[])
    ast.fix_missing_locations(module)
    return ast.unparse(module), last


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace: dict = {"__name__": "__main__"}
    count = 0
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        count += 1
        source = "".join(cell["source"])
        stdout = io.StringIO()
        outputs = []
        previous = sys.stdout
        try:
            tree = ast.parse(source)
            expression = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                expression = ast.get_source_segment(source, tree.body[-1])
            sys.stdout = stdout
            exec(compile(source, f"cell_{count}", "exec"), namespace, namespace)
            value = eval(compile(expression, f"cell_{count}_expr", "eval"), namespace, namespace) if expression else None
            sys.stdout = previous
            text = stdout.getvalue()
            if text:
                outputs.append({"output_type": "stream", "name": "stdout", "text": text.splitlines(keepends=True)})
            if value is not None:
                html = None
                if hasattr(value, "to_html") and hasattr(value, "to_string"):
                    plain = value.to_string()
                    html = value.to_html()
                else:
                    plain = str(value)
                data = {"text/plain": plain.splitlines(keepends=True)}
                if html:
                    data["text/html"] = html.splitlines(keepends=True)
                outputs.append({"output_type": "execute_result", "execution_count": count, "metadata": {}, "data": data})
            for number in plt.get_fignums():
                figure = plt.figure(number)
                buffer = io.BytesIO()
                figure.savefig(buffer, format="png")
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                outputs.append({
                    "output_type": "display_data",
                    "metadata": {},
                    "data": {"image/png": encoded, "text/plain": ["<Figure>\n"]},
                })
            plt.close("all")
        except Exception:
            sys.stdout = previous
            plt.close("all")
            details = stdout.getvalue() + traceback.format_exc()
            cell["outputs"] = [{"output_type": "stream", "name": "stderr", "text": details.splitlines(keepends=True)}]
            cell["execution_count"] = count
            NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
            print(details)
            raise SystemExit(1)
        cell["outputs"] = outputs
        cell["execution_count"] = count
        print(f"cell {count} ok")
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print("executed", count)


if __name__ == "__main__":
    main()
