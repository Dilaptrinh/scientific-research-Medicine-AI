from pathlib import Path

from app.services.graph_rag import GraphRagService
from app.api.routes import _rank_medicine_combinations


def test_graph_rag_finds_support_relationship() -> None:
    service = GraphRagService.from_csv(Path("docs/graph-neo4j/support.csv"))

    relations = service.related_to("Esomeprazol 20mg")

    assert relations
    assert any(relation.supported_by == "Cefpobiotic 200" for relation in relations)


def test_graph_rag_returns_explicit_empty_context() -> None:
    service = GraphRagService.from_csv(Path("docs/graph-neo4j/support.csv"))

    assert "không có quan hệ" in service.context("unknown medicine")


def test_graph_rag_finds_support_and_conflict_relations() -> None:
    graph_dir = Path("docs/graph-neo4j")
    service = GraphRagService.from_csv(
        graph_dir / "support.csv",
        conflict_path=graph_dir / "conflict.csv",
    )

    assert service.supports("Esomeprazol 20mg", "Celecoxib")
    conflict = service.conflict_relation("Cefpobiotic 200", "Kremil-S")
    assert conflict is not None
    assert "giảm" in conflict.reason
    assert "xung đột" in service.context_for(["Cefpobiotic 200", "Kremil-S"]).lower()


def test_candidate_ranking_keeps_conflicting_visual_matches() -> None:
    graph_dir = Path("docs/graph-neo4j")
    graph = GraphRagService.from_csv(
        graph_dir / "support.csv",
        conflict_path=graph_dir / "conflict.csv",
    )
    groups = [
        [{
            "medicine_name": "Celecoxib",
            "source": "image-rag",
            "similarity": 0.94,
        }],
        [
            {
                "medicine_name": "Methylprednisolon 4",
                "source": "image-rag",
                "similarity": 0.91,
            },
            {
                "medicine_name": "Esomeprazol 20mg",
                "source": "image-rag",
                "similarity": 0.72,
            },
        ],
    ]

    combinations, truncated = _rank_medicine_combinations(groups, graph)

    assert not truncated
    assert len(combinations) == 2
    assert combinations[0]["medicine_names"] == [
        "Celecoxib",
        "Methylprednisolon 4",
    ]
    assert combinations[0]["conflict_warnings"]
    assert combinations[1]["support_relations"]
    assert combinations[1]["score"] == 0.88
