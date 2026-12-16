"""Собрать новую публичную папку и ZIP, не трогая уже существующий релиз."""

from __future__ import annotations
import base64
import json
import hashlib
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT.parent / "plankton-classification-github-v2"
ARCHIVE = ROOT.parent / "plankton-classification-github-v2.zip"

ROOT_FILES = [
    "README.md",
    "REQUIREMENTS_MATRIX.md",
    "EXPERIMENTS.md",
    "pytest.ini",
    "requirements.txt",
    "requirements-windows-gpu.txt",
    "requirements-notebook.txt",
    ".gitignore",
    ".gitattributes",
]
COPY_TREES = [
    "src",
    "scripts",
    "configs",
    "tests",
    "reports",
    "artifacts/figures",
    "artifacts/metrics",
    "artifacts/predictions",
    "artifacts/diagnostics",
    "data/splits",
    "kaggle/kernel",
    "kaggle/interactive",
]
COPY_FILES = ["data/manifest.csv", "notebooks/plankton_classification_final.ipynb"]
EXCLUDED_PARTS = {
    "__pycache__",
    ".pytest_cache",
    ".git",
    "checkpoints",
    "raw",
    "weights",
    "staging",
    "_backup_pre_revision",
    "_smoke_out",
    "_smoke_cuda",
    "_probe_bundle",
    "recovered",
    "persistence",
    "logs",
}
EXCLUDED_FILES = {
    "reports/LOCAL_GPU_REPORT.md",
    "reports/RECOVERY_REPORT.md",
    "reports/progress_journal.md",
    "PROJECT_PLAN.md",
}
EXCLUDED_SUFFIXES = {".pt", ".pth", ".zip", ".pyc", ".pkl", ".npy"}
LINK_PATTERN = re.compile(r"\]\(([^)]+)\)|src=\"([^\"]+)\"")


def allowed(relative: Path) -> bool:
    if any(part in EXCLUDED_PARTS for part in relative.parts):
        return False
    if relative.as_posix() in EXCLUDED_FILES:
        return False
    return relative.suffix.lower() not in EXCLUDED_SUFFIXES


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def forbidden_marker(text: str) -> str | None:
    local_markers = ("C:" + "\\Users\\", "C:" + "/Users/", "C:" + "\\AI-Server\\")
    secret_markers = ("KAGGLE_" + "KEY=", "AK" + "IA")
    if any(marker in text for marker in local_markers):
        return "local-path"
    if any(marker in text for marker in secret_markers):
        return "secret"
    return None


def relative_links(root: Path) -> list[str]:
    problems = []
    text_suffixes = {".md", ".html", ".ipynb", ".txt"}

    def check_links(
        text: str,
        path: Path,
        attachments: dict | None = None,
    ) -> None:
        for match in LINK_PATTERN.finditer(text):
            target = match.group(1) or match.group(2)

            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue

            if target.startswith("attachment:"):
                name = target.removeprefix("attachment:")
                bundle = (attachments or {}).get(name)

                if not isinstance(bundle, dict) or not bundle:
                    problems.append(
                        f"missing-attachment:{path.relative_to(root)} -> {target}"
                    )
                    continue

                valid = False
                for mime, payload in bundle.items():
                    if mime not in {"image/png", "image/jpeg", "image/gif"}:
                        continue

                    try:
                        encoded = "".join(payload)
                        decoded = base64.b64decode(encoded, validate=True)

                        if decoded:
                            valid = True
                    except (ValueError, TypeError):
                        continue

                if not valid:
                    problems.append(
                        f"invalid-attachment:{path.relative_to(root)} -> {target}"
                    )
                continue

            if target.startswith("/") or (len(target) > 2 and target[1] == ":"):
                problems.append(
                    f"absolute-link:{path.relative_to(root)} -> {target}"
                )
                continue

            resolved = (path.parent / target).resolve()

            if not resolved.is_file():
                problems.append(
                    f"missing-link:{path.relative_to(root)} -> {target}"
                )

    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in text_suffixes:
            continue

        text = path.read_text(encoding="utf-8", errors="ignore")

        if path.suffix.lower() == ".ipynb":
            notebook = json.loads(text)

            for cell in notebook["cells"]:
                check_links(
                    "".join(cell.get("source", [])),
                    path,
                    cell.get("attachments", {}),
                )

                for output in cell.get("outputs", []):
                    html = output.get("data", {}).get("text/html", "")
                    check_links("".join(html), path)

        else:
            check_links(text, path)

    return problems


def assemble(source: Path, destination: Path, archive: Path) -> dict[str, object]:
    """Copy an allow-list into a new directory and write a new zip.

    An existing destination or archive is left untouched.
    """
    source = Path(source)
    destination = Path(destination)
    archive = Path(archive)
    if destination.exists():
        raise FileExistsError(f"release directory already exists: {destination}")
    if archive.exists():
        raise FileExistsError(f"release archive already exists: {archive}")
    destination.mkdir(parents=True)
    for name in ROOT_FILES + COPY_FILES:
        origin = source / name
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, target)
    for name in COPY_TREES:
        base = source / name
        if not base.exists():
            continue
        for origin in base.rglob("*"):
            if not origin.is_file():
                continue
            relative = origin.relative_to(source)
            if not allowed(relative):
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin, target)

    problems = []
    copied = [path for path in destination.rglob("*") if path.is_file()]
    for path in copied:
        relative = path.relative_to(destination).as_posix()
        if path.suffix.lower() in EXCLUDED_SUFFIXES or any(part in EXCLUDED_PARTS for part in path.parts):
            problems.append(f"forbidden:{relative}")
        if path.stat().st_size > 100_000_000:
            problems.append(f"large:{relative}")
        if path.suffix.lower() in {".py", ".md", ".txt", ".json", ".csv", ".yaml", ".yml", ".ipynb", ".ini", ".html", ".gitignore"}:
            marker = forbidden_marker(path.read_text(encoding="utf-8", errors="ignore"))
            if marker:
                problems.append(f"{marker}:{relative}")
    problems.extend(relative_links(destination))
    if problems:
        raise RuntimeError("release blocked:\n" + "\n".join(problems))

    manifest_lines = []
    for path in sorted(copied, key=lambda item: item.relative_to(destination).as_posix()):
        relative = path.relative_to(destination).as_posix()
        manifest_lines.append(f"{sha256_file(path)}  {path.stat().st_size:10d}  {relative}")
    total = sum(path.stat().st_size for path in copied)
    manifest_lines.append(f"{'':64}  {total:10d}  TOTAL {len(copied)} files")
    (destination / "MANIFEST.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(destination.rglob("*")):
            if path.is_file():
                handle.write(path, path.relative_to(destination).as_posix())
    with zipfile.ZipFile(archive) as handle:
        bad = handle.testzip()
        if bad:
            raise RuntimeError(f"zip integrity failed: {bad}")
        names = set(handle.namelist())
    expected = {path.relative_to(destination).as_posix() for path in destination.rglob("*") if path.is_file()}
    if names != expected:
        raise RuntimeError("zip contents differ from the release directory")
    return {
        "files": len(expected),
        "payload_bytes": total,
        "zip_bytes": archive.stat().st_size,
        "zip_sha256": sha256_file(archive),
    }


def main() -> None:
    summary = assemble(ROOT, DESTINATION, ARCHIVE)
    print(
        f"files {summary['files']} payload {summary['payload_bytes']} "
        f"zip {summary['zip_bytes']} sha256 {summary['zip_sha256']}"
    )


if __name__ == "__main__":
    main()
