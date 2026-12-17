from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import shutil
from threading import Lock
from typing import Any
from uuid import uuid4


WORKFLOW_RETENTION_DAYS = 30
_RUN_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_ALLOWED_ARTIFACT_SUFFIXES = {".jpg", ".jpeg", ".png", ".json"}
_PURGE_LOCK = Lock()


def _runs_root(project_root: Path) -> Path:
    root = project_root.resolve()
    runs_root = (root / "data" / "processed" / "workflow_runs").resolve()
    if not _is_relative_to(runs_root, root):
        raise ValueError("Workflow output folder must stay inside the project.")
    return runs_root


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _conversation_is_managed(directory: Path) -> bool:
    marker = _read_json_object(directory / "conversation.json")
    return bool(
        marker
        and marker.get("conversation_id") == directory.name
        and _RUN_ID_PATTERN.fullmatch(directory.name)
    )


def _run_manifest(
    directory: Path,
    conversation_id: str | None = None,
) -> dict[str, Any] | None:
    manifest = _read_json_object(directory / "manifest.json")
    if not manifest or manifest.get("run_id") != directory.name:
        return None
    if (
        conversation_id is not None
        and manifest.get("conversation_id") != conversation_id
    ):
        return None
    if not isinstance(manifest.get("expires_at"), str):
        return None
    return manifest


def _has_expired(manifest: dict[str, Any], now: datetime) -> bool:
    try:
        expires_at = datetime.fromisoformat(manifest["expires_at"])
    except (KeyError, TypeError, ValueError):
        return False
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    return expires_at <= now


def purge_expired_workflow_runs(
    runs_root: Path,
    now: datetime | None = None,
) -> int:
    with _PURGE_LOCK:
        return _purge_expired_workflow_runs(runs_root, now)


def _purge_expired_workflow_runs(
    runs_root: Path,
    now: datetime | None,
) -> int:
    root = runs_root.resolve()
    if not root.is_dir():
        return 0
    current_time = now or datetime.now(timezone.utc)
    removed = 0
    for candidate in list(root.iterdir()):
        if candidate.is_symlink() or not candidate.is_dir():
            continue
        directory = candidate.resolve()
        if directory.parent != root:
            continue

        legacy_manifest = _run_manifest(directory)
        if legacy_manifest is not None:
            if _has_expired(legacy_manifest, current_time):
                shutil.rmtree(directory)
                removed += 1
            continue

        if not _conversation_is_managed(directory):
            continue
        for run_candidate in list(directory.iterdir()):
            if run_candidate.is_symlink() or not run_candidate.is_dir():
                continue
            run_directory = run_candidate.resolve()
            if run_directory.parent != directory:
                continue
            manifest = _run_manifest(run_directory, directory.name)
            if manifest is not None and _has_expired(manifest, current_time):
                shutil.rmtree(run_directory)
                removed += 1
        remaining = [
            item for item in directory.iterdir() if item.name != "conversation.json"
        ]
        if not remaining:
            shutil.rmtree(directory)
    return removed


def _clear_managed_workflow_runs(
    runs_root: Path,
    keep_conversation_id: str | None = None,
) -> int:
    root = runs_root.resolve()
    if not root.is_dir():
        return 0
    removed = 0
    for candidate in list(root.iterdir()):
        if candidate.is_symlink() or not candidate.is_dir():
            continue
        directory = candidate.resolve()
        if directory.parent != root:
            continue
        if _conversation_is_managed(directory):
            if directory.name == keep_conversation_id:
                continue
            shutil.rmtree(directory)
            removed += 1
        elif _run_manifest(directory) is not None:
            shutil.rmtree(directory)
            removed += 1
    return removed


def clear_workflow_runs(project_root: Path) -> int:
    runs_root = _runs_root(project_root)
    with _PURGE_LOCK:
        return _clear_managed_workflow_runs(runs_root)


def _latest_image_run_directory(
    project_root: Path,
    conversation_id: str,
) -> Path | None:
    if not _RUN_ID_PATTERN.fullmatch(conversation_id):
        return None
    runs_root = _runs_root(project_root)
    conversation_candidate = runs_root / conversation_id
    if conversation_candidate.is_symlink():
        return None
    conversation_directory = conversation_candidate.resolve()
    if (
        conversation_directory.parent != runs_root
        or not conversation_directory.is_dir()
        or not _conversation_is_managed(conversation_directory)
    ):
        return None

    image_runs = []
    for candidate in conversation_directory.iterdir():
        if candidate.is_symlink() or not candidate.is_dir():
            continue
        run_directory = candidate.resolve()
        if run_directory.parent != conversation_directory:
            continue
        manifest = _run_manifest(run_directory, conversation_id)
        if manifest is None:
            continue
        steps = manifest.get("steps")
        if not isinstance(steps, list) or not any(
            isinstance(step, dict) and step.get("key") == "yolo"
            for step in steps
        ):
            continue
        image_runs.append((run_directory.stat().st_mtime, run_directory))

    if not image_runs:
        return None
    return max(image_runs, key=lambda item: item[0])[1]


def _read_run_json(run_directory: Path, relative_path: str) -> Any:
    candidate = run_directory / relative_path
    if candidate.is_symlink():
        return None
    try:
        target = candidate.resolve()
        if (
            not _is_relative_to(target, run_directory.resolve())
            or target.is_symlink()
            or not target.is_file()
        ):
            return None
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None


def previous_image_text_sources(
    project_root: Path,
    conversation_id: str,
) -> list[tuple[str, str]] | None:
    latest_run = _latest_image_run_directory(project_root, conversation_id)
    if latest_run is None:
        return None
    results = _read_run_json(latest_run, "text_search/results.json")
    if not isinstance(results, list):
        return None

    sources = []
    for result in results:
        if not isinstance(result, dict):
            continue
        medicine_name = result.get("medicine_name")
        source = result.get("source")
        answer = result.get("answer")
        if (
            not isinstance(medicine_name, str)
            or not isinstance(source, str)
            or not source.strip()
        ):
            continue
        display_name = medicine_name
        if isinstance(answer, str) and answer:
            answer_name = answer.splitlines()[0].partition(" - ")[0].strip()
            if answer_name:
                display_name = answer_name
        sources.append((display_name, source.strip()))
    return sources


def previous_image_candidates(
    project_root: Path,
    conversation_id: str,
) -> list[str] | None:
    latest_run = _latest_image_run_directory(project_root, conversation_id)
    if latest_run is None:
        return None

    relations = _read_run_json(latest_run, "medicine_relations/results.json")
    if not isinstance(relations, dict):
        return []
    combinations = relations.get("candidate_combinations")
    if not isinstance(combinations, list) or not combinations:
        return []

    mobile_results_value = _read_run_json(latest_run, "mobilenet/results.json")
    scored_names: set[str] = set()
    eligible_names: set[str] = set()
    if isinstance(mobile_results_value, list):
        for result in mobile_results_value:
            if not isinstance(result, dict):
                continue
            threshold = result.get("threshold")
            candidates = result.get("candidates")
            if not isinstance(threshold, (int, float)) or not isinstance(candidates, list):
                continue
            for candidate in candidates:
                if (
                    not isinstance(candidate, dict)
                    or not isinstance(candidate.get("medicine_name"), str)
                    or not isinstance(candidate.get("similarity"), (int, float))
                ):
                    continue
                name = candidate["medicine_name"]
                scored_names.add(name)
                if candidate["similarity"] >= threshold:
                    eligible_names.add(name)

    for combination in combinations:
        if not isinstance(combination, dict):
            continue
        medicine_names = combination.get("medicine_names")
        if not isinstance(medicine_names, list):
            continue
        result = []
        seen: set[str] = set()
        for name in medicine_names:
            if not isinstance(name, str) or not name.strip():
                continue
            name = name.strip()
            if name in scored_names and name not in eligible_names:
                continue
            if name not in seen:
                result.append(name)
                seen.add(name)
            if len(result) == 10:
                break
        if result:
            return result
    return []


class WorkflowRunArtifacts:
    def __init__(self, project_root: Path, conversation_id: str) -> None:
        if not _RUN_ID_PATTERN.fullmatch(conversation_id):
            raise ValueError("Invalid workflow conversation id.")
        self._runs_root = _runs_root(project_root)
        purge_expired_workflow_runs(self._runs_root)
        with _PURGE_LOCK:
            _clear_managed_workflow_runs(self._runs_root, conversation_id)
            self.conversation_id = conversation_id
            self.conversation_directory = self._runs_root / conversation_id
            if self.conversation_directory.exists():
                if not _conversation_is_managed(self.conversation_directory):
                    raise FileExistsError(
                        "Workflow conversation folder is not managed by the application."
                    )
            else:
                self.conversation_directory.mkdir(parents=True, exist_ok=False)
                (self.conversation_directory / "conversation.json").write_text(
                    json.dumps({
                        "conversation_id": conversation_id,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    }, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            self.run_id = uuid4().hex
            self.run_directory = self.conversation_directory / self.run_id
            self.run_directory.mkdir(parents=True, exist_ok=False)
        self.created_at = datetime.now(timezone.utc)
        self.expires_at = self.created_at + timedelta(days=WORKFLOW_RETENTION_DAYS)
        self._steps: list[dict[str, Any]] = []
        self._write_manifest()

    @classmethod
    def resume(
        cls,
        project_root: Path,
        conversation_id: str,
        run_id: str,
    ) -> "WorkflowRunArtifacts":
        state_path = resolve_workflow_artifact(
            project_root,
            conversation_id,
            run_id,
            "confirmation/state.json",
        )
        run_directory = state_path.parent.parent
        manifest = _run_manifest(run_directory, conversation_id)
        if manifest is None:
            raise FileNotFoundError("Workflow run was not found.")

        instance = cls.__new__(cls)
        instance._runs_root = _runs_root(project_root)
        instance.conversation_id = conversation_id
        instance.conversation_directory = run_directory.parent
        instance.run_id = run_id
        instance.run_directory = run_directory
        instance.created_at = datetime.fromisoformat(manifest["created_at"])
        instance.expires_at = datetime.fromisoformat(manifest["expires_at"])
        instance._steps = list(manifest.get("steps", []))
        return instance

    def _target_path(self, relative_path: str) -> Path:
        relative = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Workflow artifact path must be a relative path.")
        target = (self.run_directory / relative).resolve()
        if not _is_relative_to(target, self.run_directory.resolve()):
            raise ValueError("Workflow artifact path must stay inside its run folder.")
        return target

    def directory(self, relative_path: str) -> Path:
        target = self._target_path(relative_path)
        target.mkdir(parents=True, exist_ok=True)
        return target

    def write_json(self, relative_path: str, data: Any) -> Path:
        if Path(relative_path).suffix.lower() != ".json":
            raise ValueError("Workflow JSON artifacts must use the .json extension.")
        target = self._target_path(relative_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        return target

    def write_image(self, relative_path: str, image: Any) -> Path:
        if Path(relative_path).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError("Workflow image artifacts must be JPG or PNG files.")
        target = self._target_path(relative_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        import cv2

        if not cv2.imwrite(str(target), image):
            raise OSError(f"Could not save workflow image: {target}")
        return target

    def artifact(self, relative_path: str, label: str) -> dict[str, str]:
        target = self._target_path(relative_path)
        if not target.is_file() or target.is_symlink():
            raise FileNotFoundError(f"Workflow artifact was not created: {target}")
        kind = "image" if target.suffix.lower() in {".jpg", ".jpeg", ".png"} else "json"
        return {
            "label": label,
            "url": (
                f"/api/v1/workflow-runs/{self.conversation_id}/{self.run_id}/files/"
                f"{Path(relative_path).as_posix()}"
            ),
            "kind": kind,
        }

    def add_step(
        self,
        key: str,
        label: str,
        status: str,
        summary: str,
        artifacts: list[dict[str, str]] | None = None,
    ) -> None:
        if status not in {"completed", "warning", "error"}:
            raise ValueError(f"Unsupported workflow step status: {status}")
        self._steps.append({
            "key": key,
            "label": label,
            "status": status,
            "summary": summary,
            "artifacts": artifacts or [],
        })
        self._write_manifest()

    def response_data(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "run_id": self.run_id,
            "folder_path": str(self.run_directory),
            "created_at": self.created_at.isoformat(),
            "expires_at": self.expires_at.isoformat(),
            "steps": list(self._steps),
        }

    def _write_manifest(self) -> None:
        manifest = self.response_data()
        (self.run_directory / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def resolve_workflow_artifact(
    project_root: Path,
    conversation_id: str,
    run_id: str,
    relative_path: str,
) -> Path:
    if (
        not _RUN_ID_PATTERN.fullmatch(conversation_id)
        or not _RUN_ID_PATTERN.fullmatch(run_id)
    ):
        raise FileNotFoundError("Workflow run was not found.")
    runs_root = _runs_root(project_root)
    conversation_candidate = runs_root / conversation_id
    if conversation_candidate.is_symlink():
        raise FileNotFoundError("Workflow run was not found.")
    conversation_directory = conversation_candidate.resolve()
    if (
        conversation_directory.parent != runs_root
        or not conversation_directory.is_dir()
        or not _conversation_is_managed(conversation_directory)
    ):
        raise FileNotFoundError("Workflow run was not found.")

    run_candidate = conversation_directory / run_id
    if run_candidate.is_symlink():
        raise FileNotFoundError("Workflow run was not found.")
    run_directory = run_candidate.resolve()
    if run_directory.parent != conversation_directory:
        raise FileNotFoundError("Workflow run was not found.")
    manifest = _run_manifest(run_directory, conversation_id)
    if manifest is None:
        raise FileNotFoundError("Workflow run was not found.")
    if _has_expired(manifest, datetime.now(timezone.utc)):
        purge_expired_workflow_runs(runs_root)
        raise FileNotFoundError("Workflow run has expired.")

    candidate_file = run_directory / relative_path
    if candidate_file.is_symlink():
        raise FileNotFoundError("Workflow artifact was not found.")
    target = candidate_file.resolve()
    if (
        not _is_relative_to(target, run_directory)
        or target.is_symlink()
        or target.suffix.lower() not in _ALLOWED_ARTIFACT_SUFFIXES
        or not target.is_file()
    ):
        raise FileNotFoundError("Workflow artifact was not found.")

    listed_artifacts = set()
    steps = manifest.get("steps")
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, dict) or not isinstance(step.get("artifacts"), list):
                continue
            for artifact in step["artifacts"]:
                if (
                    not isinstance(artifact, dict)
                    or not isinstance(artifact.get("url"), str)
                    or "/files/" not in artifact["url"]
                ):
                    continue
                listed_artifacts.add(artifact["url"].split("/files/", 1)[1])
    if relative_path.replace("\\", "/") not in listed_artifacts:
        raise FileNotFoundError("Workflow artifact was not found.")
    return target
