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

    assert "không tìm thấy thông tin" in service.context("unknown medicine")
    assert "Graph RAG" not in service.context("unknown medicine")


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
    context = service.context_for(["Cefpobiotic 200", "Kremil-S"])
    assert "ảnh hưởng lẫn nhau" in context.lower()
    assert "Graph RAG" not in context


def test_candidate_ranking_discards_conflicts_and_boosts_support() -> None:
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
    assert len(combinations) == 1
    assert combinations[0]["medicine_names"] == [
        "Celecoxib",
        "Esomeprazol 20mg",
    ]
    assert not combinations[0]["conflict_warnings"]
    assert combinations[0]["support_relations"]
    assert combinations[0]["score"] == 0.88


def test_candidate_ranking_returns_no_conflicting_combinations() -> None:
    graph_dir = Path("docs/graph-neo4j")
    graph = GraphRagService.from_csv(
        graph_dir / "support.csv",
        conflict_path=graph_dir / "conflict.csv",
    )
    groups = [
        [{"medicine_name": "Cefpobiotic 200", "source": "image-rag", "similarity": 0.91}],
        [{"medicine_name": "Kremil-S", "source": "image-rag", "similarity": 0.90}],
    ]

    combinations, truncated = _rank_medicine_combinations(groups, graph)

    assert combinations == []
    assert not truncated
