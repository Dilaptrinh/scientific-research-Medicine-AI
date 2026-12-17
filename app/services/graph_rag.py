import csv
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SupportRelation:
    medicine: str
    supported_by: str
    reason: str


@dataclass(frozen=True)
class ConflictRelation:
    medicine: str
    conflicts_with: str
    reason: str


def _normalize(value: str) -> str:
    value = unicodedata.normalize("NFKD", value.casefold())
    value = "".join(char for char in value if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


def _contains_name(text: str, medicine_name: str) -> bool:
    normalized_text = f" {_normalize(text)} "
    normalized_name = f" {_normalize(medicine_name)} "
    return bool(normalized_name.strip()) and normalized_name in normalized_text


class GraphRagService:
    """Local graph retrieval over medicine support relationships."""

    def __init__(
        self,
        relations: list[SupportRelation],
        conflicts: list[ConflictRelation] | None = None,
    ) -> None:
        self._relations = relations
        self._conflicts = conflicts or []
        self._by_medicine: dict[str, list[SupportRelation]] = {}
        for relation in relations:
            self._by_medicine.setdefault(_normalize(relation.medicine), []).append(relation)

    @classmethod
    def from_csv(
        cls,
        path: Path,
        conflict_path: Path | None = None,
    ) -> "GraphRagService":
        if not path.is_file():
            raise FileNotFoundError(f"Graph RAG data was not found: {path}")
        with path.open(encoding="utf-8-sig", newline="") as file:
            rows = csv.DictReader(file)
            relations = [
                SupportRelation(
                    medicine=row["Tên thuốc"].strip(),
                    supported_by=row["Thuốc hỗ trợ"].strip(),
                    reason=row["Cách thức hỗ trợ cụ thể"].strip(),
                )
                for row in rows
                if row.get("Tên thuốc") and row.get("Thuốc hỗ trợ")
            ]
        conflicts = []
        if conflict_path is not None:
            if not conflict_path.is_file():
                raise FileNotFoundError(
                    f"Graph RAG conflict data was not found: {conflict_path}"
                )
            with conflict_path.open(encoding="utf-8-sig", newline="") as file:
                rows = csv.DictReader(file)
                conflicts = [
                    ConflictRelation(
                        medicine=row["Thuốc chính"].strip(),
                        conflicts_with=row["Thuốc xung đột"].strip(),
                        reason=row["Lý do xung đột"].strip(),
                    )
                    for row in rows
                    if row.get("Thuốc chính") and row.get("Thuốc xung đột")
                ]
        return cls(relations, conflicts)

    def related_to(self, medicine_name: str | None) -> list[SupportRelation]:
        if not medicine_name:
            return []
        query = _normalize(medicine_name)
        exact = self._by_medicine.get(query)
        if exact:
            return exact
        return [
            relation
            for key, relations in self._by_medicine.items()
            if key in query or query in key
            for relation in relations
        ]

    def context(self, medicine_name: str | None) -> str:
        relations = self.related_to(medicine_name)
        if not relations:
            return "Trong dữ liệu hiện có, không tìm thấy thông tin thuốc hỗ trợ phù hợp."
        lines = ["Thông tin về thuốc hỗ trợ đã ghi nhận:"]
        lines.extend(
            f"- {item.medicine} -> {item.supported_by}: {item.reason}"
            for item in relations
        )
        return "\n".join(lines)

    def supports(self, first: str | None, second: str | None) -> bool:
        return self.support_relation(first, second) is not None

    def support_relation(
        self,
        first: str | None,
        second: str | None,
    ) -> SupportRelation | None:
        if not first or not second:
            return None
        for relation in self._relations:
            if (
                _contains_name(first, relation.medicine)
                and _contains_name(second, relation.supported_by)
            ) or (
                _contains_name(second, relation.medicine)
                and _contains_name(first, relation.supported_by)
            ):
                return relation
        return None

    def conflict_relation(
        self,
        first: str | None,
        second: str | None,
    ) -> ConflictRelation | None:
        if not first or not second:
            return None
        for relation in self._conflicts:
            if (
                _contains_name(first, relation.medicine)
                and _contains_name(second, relation.conflicts_with)
            ) or (
                _contains_name(second, relation.medicine)
                and _contains_name(first, relation.conflicts_with)
            ):
                return relation
        return None

    def mentioned_medicines(self, text: str) -> list[str]:
        names = {
            relation.medicine for relation in self._relations
        } | {
            relation.supported_by for relation in self._relations
        } | {
            relation.medicine for relation in self._conflicts
        } | {
            relation.conflicts_with for relation in self._conflicts
        }
        matches = [
            name for name in names if _contains_name(text, name)
        ]
        normalized_text = _normalize(text)
        return sorted(
            matches,
            key=lambda name: normalized_text.find(_normalize(name)),
        )

    def context_for(self, medicine_names: list[str]) -> str:
        selected = {_normalize(name) for name in medicine_names if name}
        if not selected:
            return "Chưa có tên thuốc được xác nhận để đối chiếu việc dùng cùng."

        support_lines = []
        for relation in self._relations:
            if (
                _normalize(relation.medicine) in selected
                and _normalize(relation.supported_by) in selected
            ):
                line = (
                    f"- Có thông tin cho thấy {relation.medicine} có thể hỗ trợ "
                    f"{relation.supported_by}: "
                    f"{relation.reason}"
                )
                if line not in support_lines:
                    support_lines.append(line)

        conflict_lines = []
        seen_conflicts: set[frozenset[str]] = set()
        for relation in self._conflicts:
            pair = frozenset({
                _normalize(relation.medicine),
                _normalize(relation.conflicts_with),
            })
            if pair in seen_conflicts:
                continue
            if pair.issubset(selected):
                seen_conflicts.add(pair)
                conflict_lines.append(
                    f"- Có thông tin cho thấy {relation.medicine} và "
                    f"{relation.conflicts_with} có thể ảnh hưởng lẫn nhau: "
                    f"{relation.reason}"
                )

        if not support_lines and not conflict_lines:
            return (
                "Trong dữ liệu hiện có, chưa tìm thấy thông tin cho biết các thuốc "
                "này hỗ trợ hoặc ảnh hưởng lẫn nhau. Điều đó không có nghĩa là "
                "phối hợp này chắc chắn an toàn."
            )
        return "\n".join(
            ["Thông tin về các thuốc dùng cùng đã ghi nhận:", *support_lines, *conflict_lines]
        )

    def relations_between(self, medicines: list[str]) -> list[SupportRelation]:
        return [
            relation
            for relation in (
                item
                for relations in self._by_medicine.values()
                for item in relations
            )
            if self.supports(relation.medicine, relation.supported_by)
            and any(
                _normalize(other) in _normalize(relation.supported_by)
                or _normalize(relation.supported_by) in _normalize(other)
                for other in medicines
                if _normalize(other) != _normalize(relation.medicine)
            )
        ]
