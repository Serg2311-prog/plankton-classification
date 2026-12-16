"""Publish research records to the existing private Kaggle dataset.

A file under /kaggle/working is not a backup. This module uploads a manifest
and checksums, then downloads the published copy and compares SHA-256.
Tokens are read from the environment or the local Kaggle config and are never
written to the manifest, logs or notebook files.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

DATASET_SLUG = "sergeysmirnov2311/plankton-research-results"
RESEARCH_SUFFIXES = {".json", ".csv", ".md", ".txt"}


class PersistenceError(RuntimeError):
    """The remote copy was not confirmed. Local files must stay."""


class Publisher(Protocol):
    def publish(self, folder: Path, message: str) -> str:
        """Return the published version label."""

    def fetch(self, version: str, relative_path: str, destination: Path) -> None:
        """Download one published file into destination."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class PersistenceManager:
    def __init__(self, out_root: Path, publisher: Publisher, dataset: str = DATASET_SLUG) -> None:
        self.out_root = Path(out_root)
        self.publisher = publisher
        self.dataset = dataset
        self.state_path = self.out_root / "artifacts" / "persistence" / "state.json"

    def build_bundle(self, folder: Path, extra: dict[str, bytes] | None = None) -> dict[str, Any]:
        """Build a flat upload folder. Kaggle skips nested directories, so records travel in one zip."""
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        staging = folder / "_records"
        members: list[dict[str, Any]] = []
        for source in self._research_files():
            relative = source.relative_to(self.out_root).as_posix()
            if self._skip(relative):
                continue
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            members.append(self._entry(relative, target))
        archive_path = folder / "records.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(staging.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(staging).as_posix())
        shutil.rmtree(staging)
        files = [self._entry("records.zip", archive_path) | {"members": len(members)}]
        for name, payload in (extra or {}).items():
            if "/" in name or "\\" in name:
                raise PersistenceError("probe files must be at the upload root")
            target = folder / name
            target.write_bytes(payload)
            files.append({"path": name, "sha256": sha256_bytes(payload), "bytes": len(payload), "role": "probe"})
        manifest = {
            "dataset": self.dataset,
            "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "files": files,
            "members": members,
            "experiments": self._experiments(),
        }
        manifest_path = folder / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        files.append(self._entry("manifest.json", manifest_path))
        manifest["files"] = files
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest

    def publish_and_verify(
        self,
        message: str,
        extra: dict[str, bytes] | None = None,
        retries: int = 3,
    ) -> dict[str, Any]:
        folder = self.out_root / "artifacts" / "persistence" / "bundle"
        manifest = self.build_bundle(folder, extra)
        metadata = {
            "title": "Plankton research results",
            "id": self.dataset,
            "licenses": [{"name": "CC-BY-NC-SA-4.0"}],
            "subtitle": "Private experiment records for the course project",
        }
        (folder / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        try:
            version = self.publisher.publish(folder, message)
        except Exception as exc:
            self._write_state({"confirmed": False, "error": str(exc), "dataset": self.dataset})
            raise PersistenceError(str(exc)) from exc
        last_error = "unknown"
        for attempt in range(1, retries + 1):
            try:
                self._verify_sample(version, manifest)
                state = {"confirmed": True, "version": version, "dataset": self.dataset, "files": len(manifest["files"])}
                self._write_state(state)
                return state
            except Exception as exc:
                last_error = str(exc)
                if attempt == retries:
                    break
                time.sleep(min(2 ** attempt, 8))
        self._write_state({"confirmed": False, "error": last_error, "dataset": self.dataset, "version": version})
        raise PersistenceError(last_error)

    def _write_state(self, state: dict[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def confirmed(self) -> bool:
        if not self.state_path.is_file():
            return False
        try:
            return bool(json.loads(self.state_path.read_text(encoding="utf-8")).get("confirmed"))
        except json.JSONDecodeError:
            return False

    def _verify_sample(self, version: str, manifest: dict[str, Any]) -> None:
        candidates = [item for item in manifest["files"] if item["path"] != "manifest.json"]
        probe = [item for item in candidates if Path(item["path"]).name == "probe.txt"]
        others = [item for item in candidates if item not in probe][:4]
        samples = probe + others
        if not samples:
            raise PersistenceError("bundle is empty")
        check_dir = self.out_root / "artifacts" / "persistence" / "verify"
        if check_dir.exists():
            shutil.rmtree(check_dir)
        check_dir.mkdir(parents=True)
        for item in samples:
            remote_path = item["path"]
            expected = item["sha256"]
            destination = check_dir / remote_path
            try:
                self.publisher.fetch(version, remote_path, destination)
            except Exception:
                member = (manifest.get("members") or [None])[0]
                if remote_path != "records.zip" or member is None:
                    raise
                remote_path = "records/" + member["path"]
                expected = member["sha256"]
                destination = check_dir / remote_path
                self.publisher.fetch(version, remote_path, destination)
            digest = sha256_file(destination)
            if digest != expected:
                raise PersistenceError(f"checksum mismatch for {remote_path}")

    def _research_files(self) -> list[Path]:
        roots = [
            self.out_root / "artifacts" / "metrics",
            self.out_root / "artifacts" / "predictions",
            self.out_root / "artifacts" / "recovered",
            self.out_root / "reports",
            self.out_root / "data" / "splits",
        ]
        files: list[Path] = []
        checkpoint_root = self.out_root / "artifacts" / "checkpoints"
        if checkpoint_root.exists():
            for path in checkpoint_root.rglob("*"):
                if path.is_file() and path.suffix in {".json", ".csv"} and path.name != "last.pt":
                    files.append(path)
        for root in roots:
            if not root.exists():
                continue
            for path in root.rglob("*"):
                if path.is_file() and path.suffix in RESEARCH_SUFFIXES:
                    files.append(path)
        return sorted(set(files))

    def _experiments(self) -> list[dict[str, Any]]:
        rows = []
        metrics_root = self.out_root / "artifacts" / "metrics"
        if not metrics_root.exists():
            return rows
        for path in sorted(metrics_root.glob("*/metrics.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                rows.append({"run_name": path.parent.name, "status": "failed", "reason": "metrics json is unreadable"})
                continue
            prediction = self.out_root / "artifacts" / "predictions" / f"{path.parent.name}.csv"
            status = payload.get("status")
            if status == "completed" and not prediction.is_file():
                status = "interrupted"
            rows.append(
                {
                    "run_name": path.parent.name,
                    "status": status,
                    "experiment_id": payload.get("experiment_id"),
                    "fold": payload.get("fold"),
                    "metrics_sha256": sha256_file(path),
                    "predictions": prediction.is_file(),
                }
            )
        return rows

    def _skip(self, relative: str) -> bool:
        name = Path(relative).name
        return name in {"deletion_log.jsonl", "state.json"} or relative.startswith("artifacts/persistence/")

    def _entry(self, relative: str, path: Path) -> dict[str, Any]:
        return {"path": relative, "sha256": sha256_file(path), "bytes": path.stat().st_size, "role": "research"}


class KagglePublisher:
    """Official Kaggle dataset-version API. Old versions are kept."""

    def __init__(self, dataset: str = DATASET_SLUG) -> None:
        self.dataset = dataset

    def publish(self, folder: Path, message: str) -> str:
        api = self._api()
        before = int(json.loads(api.dataset_status(self.dataset, format="json")).get("current_version_number") or 0)
        response = api.dataset_create_version(
            str(folder),
            message,
            quiet=False,
            convert_to_csv=False,
            delete_old_versions=False,
            dir_mode="skip",
        )
        error = getattr(response, "error", None)
        if error:
            raise PersistenceError(str(error))
        deadline = time.time() + 180
        version = ""
        while time.time() < deadline:
            payload = json.loads(api.dataset_status(self.dataset, format="json"))
            current = int(payload.get("current_version_number") or 0)
            if str(payload.get("status", "")).lower() == "ready" and current > before:
                version = str(current)
                break
            time.sleep(5)
        if not version:
            raise PersistenceError("dataset version was not ready")
        return version

    def fetch(self, version: str, relative_path: str, destination: Path) -> None:
        api = self._api()
        relative = Path(relative_path)
        download_root = destination
        for _ in relative.parts:
            download_root = download_root.parent
        download_root.mkdir(parents=True, exist_ok=True)
        api.dataset_download_file(
            f"{self.dataset}/{version}" if version.isdigit() else self.dataset,
            relative_path,
            path=str(download_root),
            force=True,
            quiet=True,
            unzip=False,
        )
        downloaded = download_root / relative
        if not downloaded.is_file():
            downloaded = download_root / relative.name
        if downloaded.is_file() and downloaded != destination:
            destination.parent.mkdir(parents=True, exist_ok=True)
            downloaded.replace(destination)

    def _api(self):
        self._load_secrets()
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        return api

    def _load_secrets(self) -> None:
        if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
            return
        try:
            from kaggle_secrets import UserSecretsClient
        except Exception:
            return
        secrets = UserSecretsClient()
        username = secrets.get_secret("KAGGLE_USERNAME")
        key = secrets.get_secret("KAGGLE_KEY")
        if username and key:
            os.environ["KAGGLE_USERNAME"] = username
            os.environ["KAGGLE_KEY"] = key
