import csv
import io
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class TextChunk:
    medicine_name: str
    section: str
    text: str
    source: str


def _normalize_medicine_name(value: str) -> str:
    normalized = unicodedata.normalize(
        "NFKD",
        value.casefold().replace("\u0111", "d"),
    )
    normalized = "".join(
        char for char in normalized if not unicodedata.combining(char)
    )
    return re.sub(r"[^a-z0-9]+", " ", normalized).strip()


def _condition_terms(value: str) -> set[str]:
    normalized = unicodedata.normalize(
        "NFKD",
        value.casefold().replace("\u0111", "d"),
    )
    normalized = "".join(
        char for char in normalized if not unicodedata.combining(char)
    )
    terms = set(re.findall(r"[a-z0-9]+", normalized))
    return terms - {
        "ac",
        "bi",
        "cac",
        "cho",
        "co",
        "cong",
        "dang",
        "de",
        "dieu",
        "dung",
        "gi",
        "giup",
        "hay",
        "ke",
        "khi",
        "liet",
        "loai",
        "mot",
        "nao",
        "nen",
        "nhung",
        "nguoi",
        "sach",
        "so",
        "ten",
        "toi",
        "tri",
        "thuoc",
        "chua",
        "danh",
        "uong",
    }


def _medicine_name_matches(chunk_name: str, query_name: str) -> bool:
    chunk = _normalize_medicine_name(chunk_name)
    query = _normalize_medicine_name(query_name)
    if not chunk or not query:
        return False
    if chunk in query or query in chunk:
        return True
    return chunk.replace(" ", "") in query.replace(" ", "")


def _question_terms(value: str) -> set[str]:
    return {
        term
        for term in re.findall(r"[^\W_]+", value.casefold(), flags=re.UNICODE)
        if term != "thuốc"
    }


_SAFETY_QUERY_TERMS = (
    "tuong tac",
    "xung dot",
    "uong cung",
    "dung chung",
    "khong hop",
    "khong uong",
    "khong dung",
    "chong chi dinh",
    "di ung",
    "tac dung phu",
)
_SAFETY_SECTIONS = {"Chống chỉ định", "Lưu ý", "Tác dụng phụ"}
_INDICATION_QUERY_TERMS = (
    "cong dung",
    "chi dinh",
    "dieu tri",
    "tac dung",
    "tri benh",
    "chua benh",
    "benh gi",
    "lam gi",
)
_SOURCE_QUERY_TERMS = ("trich dan", "tai lieu", "nguon", "o dau", "tu dau")


class TextEmbeddingModel:
    """Offline TF-IDF embedding; no model download or network access."""

    def __init__(self, vectorizer: TfidfVectorizer | None = None) -> None:
        self.vectorizer = vectorizer or TfidfVectorizer(
            lowercase=True, strip_accents="unicode", ngram_range=(1, 2)
        )

    def fit(self, texts: list[str]) -> np.ndarray:
        return self.vectorizer.fit_transform(texts).toarray().astype(np.float32)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray().astype(np.float32)

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {
                    "vocabulary": self.vectorizer.vocabulary_,
                    "idf": self.vectorizer.idf_.tolist(),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "TextEmbeddingModel":
        config = json.loads(path.read_text(encoding="utf-8"))
        vectorizer = TfidfVectorizer(
            lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
            vocabulary={key: int(value) for key, value in config["vocabulary"].items()},
        )
        vectorizer.idf_ = np.asarray(config["idf"], dtype=np.float64)
        vectorizer._tfidf._idf_diag = None
        vectorizer._tfidf.idf_ = vectorizer.idf_
        return cls(vectorizer)


class TextFaissIndex:
    def __init__(self, dimension: int) -> None:
        import faiss

        self._faiss = faiss
        self._index = faiss.IndexFlatIP(dimension)
        self._chunks: list[TextChunk] = []

    def add(self, embeddings: np.ndarray, chunks: list[TextChunk]) -> None:
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self._index.d:
            raise ValueError(f"Expected embeddings with dimension {self._index.d}.")
        if len(vectors) != len(chunks):
            raise ValueError("Each embedding must have one text chunk.")
        self._faiss.normalize_L2(vectors)
        self._index.add(vectors)
        self._chunks.extend(chunks)

    @property
    def size(self) -> int:
        return self._index.ntotal

    def search(self, embedding: np.ndarray, top_k: int = 6) -> list[tuple[TextChunk, float]]:
        query = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        self._faiss.normalize_L2(query)
        scores, indices = self._index.search(query, min(top_k, self._index.ntotal))
        return [
            (self._chunks[int(index)], float(score))
            for score, index in zip(scores[0], indices[0])
            if index >= 0
        ]

    def save(self, index_path: Path, metadata_path: Path) -> None:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self._index, str(index_path))
        metadata_path.write_text(
            json.dumps([asdict(chunk) for chunk in self._chunks], ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, index_path: Path, metadata_path: Path) -> "TextFaissIndex":
        import faiss

        if not index_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(f"Text FAISS index is missing: {index_path}")
        source = faiss.read_index(str(index_path))
        result = cls(source.d)
        result._index = source
        result._chunks = [
            TextChunk(**item)
            for item in json.loads(metadata_path.read_text(encoding="utf-8"))
        ]
        return result


class TextRagService:
    _ANSWER_TOP_K = 6

    def __init__(self, embedder: TextEmbeddingModel, index: TextFaissIndex) -> None:
        self._embedder = embedder
        self._index = index

    @classmethod
    def from_paths(cls, index_path: Path, metadata_path: Path) -> "TextRagService":
        model_path = metadata_path.with_name("text_model.json")
        return cls(
            TextEmbeddingModel.load(model_path),
            TextFaissIndex.load(index_path, metadata_path),
        )

    def answer(self, question: str, medicine_name: str | None = None) -> tuple[str, str, str]:
        if not question.strip():
            raise ValueError("Question must not be empty.")
        if self._index.size == 0:
            return "Không tìm thấy tài liệu phù hợp.", medicine_name or "", ""
        query = f"{medicine_name}: {question}" if medicine_name else question
        matches = self._index.search(
            self._embedder.encode([query])[0],
            top_k=max(self._index.size, 1),
        )
        if medicine_name:
            matches = [
                (chunk, score)
                for chunk, score in matches
                if _medicine_name_matches(chunk.medicine_name, medicine_name)
            ]
        if not matches:
            return "Không tìm thấy tài liệu phù hợp.", medicine_name or "", ""
        normalized_question = _normalize_medicine_name(question)
        source_query = bool(medicine_name) and any(
            term in normalized_question for term in _SOURCE_QUERY_TERMS
        )
        if medicine_name and any(
            term in normalized_question for term in _SAFETY_QUERY_TERMS
        ):
            safety_matches = [
                (chunk, score)
                for chunk, score in matches
                if chunk.section in _SAFETY_SECTIONS
            ]
            if safety_matches:
                matches = safety_matches
        elif medicine_name and any(
            term in normalized_question for term in _INDICATION_QUERY_TERMS
        ):
            indication_matches = [
                (chunk, score)
                for chunk, score in matches
                if chunk.section == "Chỉ định"
            ]
            if indication_matches:
                matches = indication_matches
        elif source_query:
            sourced_matches = [
                (chunk, score)
                for chunk, score in matches
                if chunk.source.strip()
            ]
            if sourced_matches:
                matches = sourced_matches
        query_terms = _question_terms(question)
        meaningful_terms = query_terms - {
            "có", "của", "cho", "để", "dùng", "gì", "là", "nào",
            "này", "như", "về", "với", "không",
        }
        lexical_matches = [
            item
            for item in matches
            if meaningful_terms
            & set(re.findall(r"[^\W_]+", item[0].text.casefold(), flags=re.UNICODE))
        ]
        if lexical_matches and not source_query:
            matches = lexical_matches
        if source_query:
            matches.sort(
                key=lambda item: (
                    item[0].section != "Chỉ định",
                    -item[1],
                )
            )
        else:
            matches.sort(
                key=lambda item: (
                    item[1]
                    + 0.2
                    * len(
                        query_terms
                        & set(
                            re.findall(
                                r"[^\W_]+",
                                item[0].text.casefold(),
                                flags=re.UNICODE,
                            )
                        )
                    ),
                    item[1],
                ),
                reverse=True,
            )
        matches = matches[: self._ANSWER_TOP_K]
        context = "\n".join(
            f"{chunk.medicine_name} - {chunk.section}: {chunk.text}"
            for chunk, _ in matches
        )
        best = matches[0][0]
        return context, best.medicine_name, best.source

    def find_medicines_by_indication(self, question: str) -> list[TextChunk]:
        terms = _condition_terms(question)
        if not terms:
            return []

        matches = []
        seen_medicines = set()
        for chunk in self._index._chunks:
            medicine_key = _normalize_medicine_name(chunk.medicine_name)
            if (
                _normalize_medicine_name(chunk.section) != "chi dinh"
                or medicine_key in seen_medicines
            ):
                continue
            indication_terms = set(_normalize_medicine_name(chunk.text).split())
            if terms <= indication_terms:
                matches.append(chunk)
                seen_medicines.add(medicine_key)
        return matches

    def find_medicines_by_name_fragment(self, fragment: str) -> list[str]:
        normalized_fragment = _normalize_medicine_name(fragment)
        if len(normalized_fragment) < 3:
            return []

        matches = []
        seen_medicines = set()
        for chunk in self._index._chunks:
            medicine_key = _normalize_medicine_name(chunk.medicine_name)
            if medicine_key in seen_medicines:
                continue
            if any(
                token.startswith(normalized_fragment)
                for token in medicine_key.split()
            ):
                matches.append(chunk.medicine_name)
                seen_medicines.add(medicine_key)
        return matches

    def find_medicines_mentioned(self, text: str) -> list[str]:
        normalized_text = _normalize_medicine_name(text)
        compact_text = normalized_text.replace(" ", "")
        matched_names = {}
        for chunk in self._index._chunks:
            normalized_name = _normalize_medicine_name(chunk.medicine_name)
            compact_name = normalized_name.replace(" ", "")
            if (
                normalized_name
                and (
                    f" {normalized_name} " in f" {normalized_text} "
                    or compact_name in compact_text
                )
            ):
                matched_names[normalized_name] = chunk.medicine_name

        ordered_names = sorted(
            matched_names.values(),
            key=lambda name: len(_normalize_medicine_name(name)),
            reverse=True,
        )
        result = []
        selected_compact_names = []
        for name in ordered_names:
            compact_name = _normalize_medicine_name(name).replace(" ", "")
            if any(
                compact_name in selected
                for selected in selected_compact_names
            ):
                continue
            result.append(name)
            selected_compact_names.append(compact_name)
        return result


def chunks_from_csv(path: Path) -> list[TextChunk]:
    raw = path.read_bytes()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = raw.decode("cp1258")

    rows = csv.DictReader(io.StringIO(content, newline=""))
    fields = (
        ("hoat_chat", "Hoạt chất"), ("dang_bao_che", "Dạng bào chế"),
        ("chi_dinh", "Chỉ định"), ("lieu_dung", "Liều dùng"),
        ("chong_chi_dinh", "Chống chỉ định"), ("tac_dung_phu", "Tác dụng phụ"),
        ("luu_y", "Lưu ý"), ("mo_ta_bao_bi", "Bao bì"),
    )
    return [
        TextChunk(row["ten_thuoc"].strip(), label, (row.get(key) or "").strip(), row.get("nguon", ""))
        for row in rows
        if (row.get("ten_thuoc") or "").strip()
        for key, label in fields
        if (row.get(key) or "").strip()
    ]
