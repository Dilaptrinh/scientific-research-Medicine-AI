from itertools import islice, product
from math import prod

from app.services.graph_rag import GraphRagService

TOP_MEDICINE_COMBINATIONS = 3
MAX_MEDICINE_COMBINATIONS_TO_SCORE = 5000
SUPPORT_SCORE_BONUS = 0.05


def rank_medicine_combinations(
    candidate_groups: list[list[dict[str, object]]],
    graph: GraphRagService,
) -> tuple[list[dict[str, object]], bool]:
    groups = [group for group in candidate_groups if group]
    if not groups:
        return [], False

    combination_count = prod(len(group) for group in groups)
    ranked: list[dict[str, object]] = []
    for combination in islice(
        product(*groups),
        MAX_MEDICINE_COMBINATIONS_TO_SCORE,
    ):
        names = [str(candidate["medicine_name"]) for candidate in combination]
        image_scores = [
            float(candidate["similarity"])
            for candidate in combination
            if candidate.get("source") == "image-rag"
            and isinstance(candidate.get("similarity"), (int, float))
        ]
        score = sum(image_scores) / len(image_scores) if image_scores else 0.0
        supports: list[str] = []
        conflicts: list[str] = []
        for index, first in enumerate(names):
            for second in names[index + 1:]:
                support = graph.support_relation(first, second)
                if support:
                    score += SUPPORT_SCORE_BONUS
                    supports.append(
                        f"{support.medicine} + {support.supported_by}: {support.reason}"
                    )
                conflict = graph.conflict_relation(first, second)
                if conflict:
                    conflicts.append(
                        f"{conflict.medicine} ↔ {conflict.conflicts_with}: "
                        f"{conflict.reason}"
                    )
        if conflicts:
            continue
        ranked.append({
            "medicine_names": names,
            "score": round(score, 6),
            "support_relations": supports,
            "conflict_warnings": conflicts,
        })

    ranked.sort(key=lambda item: float(item["score"]), reverse=True)
    return ranked[:TOP_MEDICINE_COMBINATIONS], (
        combination_count > MAX_MEDICINE_COMBINATIONS_TO_SCORE
    )
