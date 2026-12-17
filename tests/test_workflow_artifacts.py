from datetime import datetime, timedelta, timezone
import json

import pytest

from app.services.workflow_artifacts import (
    WorkflowRunArtifacts,
    clear_workflow_runs,
    purge_expired_workflow_runs,
    previous_image_candidates,
    previous_image_text_sources,
    resolve_workflow_artifact,
)


def test_workflow_artifacts_are_listed_and_served_from_the_run_folder(
    tmp_path,
) -> None:
    conversation_id = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    workflow = WorkflowRunArtifacts(tmp_path, conversation_id)
    workflow.write_json("yolo/detections.json", {"count": 1})
    artifact = workflow.artifact("yolo/detections.json", "Detection output")
    workflow.add_step(
        "yolo",
        "Object detection",
        "completed",
        "One object found.",
        [artifact],
    )

    resolved = resolve_workflow_artifact(
        tmp_path,
        conversation_id,
        workflow.run_id,
        "yolo/detections.json",
    )

    assert json.loads(resolved.read_text(encoding="utf-8")) == {"count": 1}
    assert workflow.response_data()["steps"][0]["artifacts"] == [artifact]


def test_previous_image_candidates_keep_only_matches_over_threshold(tmp_path) -> None:
    conversation_id = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    workflow = WorkflowRunArtifacts(tmp_path, conversation_id)
    workflow.write_json(
        "medicine_relations/results.json",
        {
            "candidate_combinations": [
                {"medicine_names": ["NewArtisonicDanaph"]},
                {"medicine_names": ["Agi-Neurin"]},
            ],
        },
    )
    workflow.write_json(
        "mobilenet/results.json",
        [{
            "threshold": 0.75,
            "candidates": [
                {"medicine_name": "Agi-Neurin", "similarity": 0.82},
                {"medicine_name": "NewArtisonicDanaph", "similarity": 0.69},
            ],
        }],
    )
    workflow.add_step("yolo", "Object detection", "completed", "Two objects found.")

    assert previous_image_candidates(tmp_path, conversation_id) == ["Agi-Neurin"]


def test_previous_image_text_sources_returns_canonical_names_and_sources(
    tmp_path,
) -> None:
    conversation_id = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    workflow = WorkflowRunArtifacts(tmp_path, conversation_id)
    workflow.write_json(
        "text_search/results.json",
        [
            {
                "medicine_name": "Vien DauRang Glotadol650 023",
                "answer": "Glotadol 650 - Chỉ định: giảm đau.",
                "source": "Tờ hướng dẫn sử dụng Glotadol 650",
            },
            {
                "medicine_name": "Unmatched candidate",
                "answer": "Không tìm thấy tài liệu phù hợp.",
                "source": None,
            },
        ],
    )
    workflow.add_step("yolo", "Object detection", "completed", "One object found.")

    assert previous_image_text_sources(tmp_path, conversation_id) == [
        ("Glotadol 650", "Tờ hướng dẫn sử dụng Glotadol 650"),
    ]


def test_workflow_artifact_rejects_unlisted_and_traversal_paths(tmp_path) -> None:
    conversation_id = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    workflow = WorkflowRunArtifacts(tmp_path, conversation_id)
    workflow.write_json("internal.json", {"private": True})

    with pytest.raises(FileNotFoundError):
        resolve_workflow_artifact(
            tmp_path,
            conversation_id,
            workflow.run_id,
            "internal.json",
        )
    with pytest.raises(FileNotFoundError):
        resolve_workflow_artifact(
            tmp_path,
            conversation_id,
            workflow.run_id,
            "../outside.json",
        )


def test_expired_workflow_runs_are_removed_but_untracked_folders_are_kept(
    tmp_path,
) -> None:
    conversation_id = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    workflow = WorkflowRunArtifacts(tmp_path, conversation_id)
    workflow.write_json("assistant/answer.json", {"answer": "test"})
    workflow.add_step(
        "assistant",
        "Answer",
        "completed",
        "Done.",
        [workflow.artifact("assistant/answer.json", "Answer output")],
    )
    manifest_path = workflow.run_directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["expires_at"] = (
        datetime.now(timezone.utc) - timedelta(seconds=1)
    ).isoformat()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    unrelated = workflow.run_directory.parent / "untracked"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("keep", encoding="utf-8")

    removed = purge_expired_workflow_runs(
        workflow.run_directory.parent.parent,
        now=datetime.now(timezone.utc),
    )

    assert removed == 1
    assert not workflow.run_directory.exists()
    assert (unrelated / "keep.txt").is_file()


def test_new_conversation_removes_previous_workflow_folder(tmp_path) -> None:
    previous = WorkflowRunArtifacts(
        tmp_path,
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    )
    previous.write_json("input/request.json", {"question": "old chat"})
    legacy = (
        previous.conversation_directory.parent
        / "cccccccccccccccccccccccccccccccc"
    )
    legacy.mkdir()
    (legacy / "manifest.json").write_text(
        json.dumps({
            "run_id": legacy.name,
            "expires_at": (datetime.now(timezone.utc) + timedelta(days=10)).isoformat(),
        }),
        encoding="utf-8",
    )

    current = WorkflowRunArtifacts(
        tmp_path,
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    )

    assert not previous.conversation_directory.exists()
    assert not legacy.exists()
    assert current.conversation_directory.is_dir()
    assert len(list(current.conversation_directory.iterdir())) == 2


def test_clear_workflow_runs_preserves_unmanaged_folders(tmp_path) -> None:
    workflow = WorkflowRunArtifacts(
        tmp_path,
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    )
    unmanaged = workflow.run_directory.parent.parent / "notes"
    unmanaged.mkdir()
    (unmanaged / "keep.txt").write_text("keep", encoding="utf-8")

    removed = clear_workflow_runs(tmp_path)

    assert removed == 1
    assert not workflow.conversation_directory.exists()
    assert (unmanaged / "keep.txt").is_file()
