import csv
from pathlib import Path

import numpy as np

from app.services.text_rag import (
    TextChunk,
    TextEmbeddingModel,
    TextFaissIndex,
    TextRagService,
    chunks_from_csv,
)


class FakeEmbedder(TextEmbeddingModel):
    def __init__(self) -> None:
        pass

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            [
                [1, 0, 0] if "becacold" in text.lower() else [0, 1, 0]
                for text in texts
            ],
            dtype=np.float32,
        )


def service() -> TextRagService:
    chunks = [
        TextChunk(
            "Becacold-E",
            "Hoạt chất",
            "Paracetamol, Cafein, Phenylephrin HCl",
            "Tờ hướng dẫn",
        ),
        TextChunk(
            "Coxileb 200",
            "Chỉ định",
            "Giảm đau, kháng viêm xương khớp",
            "Tờ hướng dẫn",
        ),
    ]
    index = TextFaissIndex(3)
    index.add(np.asarray([[1, 0, 0], [0, 1, 0]], dtype=np.float32), chunks)
    return TextRagService(FakeEmbedder(), index)


def test_text_rag_answers_question_from_local_csv() -> None:
    answer, medicine_name, source = service().answer(
        "Becacold-E có thành phần chính là gì?"
    )

    assert medicine_name == "Becacold-E"
    assert "Paracetamol" in answer
    assert source


def test_text_rag_can_use_image_candidate_name() -> None:
    answer, medicine_name, _ = service().answer(
        "Thuốc này dùng để điều trị bệnh gì?",
        medicine_name="Coxileb 200",
    )

    assert medicine_name == "Coxileb 200"
    assert "Chỉ định" in answer


def test_text_rag_uses_indication_for_medicine_usage_question() -> None:
    chunks = [
        TextChunk(
            "Glomoti-M",
            "Bao bì",
            "Ảnh hộp mẫu nền trắng và phần dưới xanh lá.",
            "Ảnh hộp",
        ),
        TextChunk(
            "Glomoti-M",
            "Lưu ý",
            "Dùng liều thấp nhất; không dùng cho bệnh nhân tim mạch.",
            "Tờ hướng dẫn",
        ),
        TextChunk(
            "Glomoti-M",
            "Chỉ định",
            "Giảm triệu chứng rối loạn tiêu hóa, buồn nôn, nôn, đầy bụng.",
            "Tờ hướng dẫn",
        ),
    ]
    index = TextFaissIndex(3)
    index.add(np.ones((len(chunks), 3), dtype=np.float32), chunks)
    rag = TextRagService(FakeEmbedder(), index)

    for question in (
        "trị bệnh gì",
        "Glomoti-M dùng để điều trị bệnh gì?",
        "thuốc này có tác dụng gì?",
    ):
        answer, medicine_name, _ = rag.answer(
            question,
            medicine_name="Glomoti-M",
        )

        assert medicine_name == "Glomoti-M"
        assert "Chỉ định" in answer
        assert "buồn nôn" in answer
        assert "Bao bì" not in answer
        assert "Lưu ý" not in answer


def test_text_rag_retrieves_packaging_description_for_image_candidate() -> None:
    chunks = [
        TextChunk(
            "Mexcold 650",
            "Bao bì",
            "Hộp nền trắng với mảng xanh dương.",
            "Ảnh HOP",
        ),
        TextChunk(
            "Mexcold 650",
            "Chỉ định",
            "Giảm đau và hạ sốt.",
            "Tờ hướng dẫn",
        ),
    ]
    index = TextFaissIndex(3)
    index.add(
        np.asarray([[0, 1, 0], [1, 0, 0]], dtype=np.float32),
        chunks,
    )
    rag = TextRagService(FakeEmbedder(), index)

    answer, medicine_name, source = rag.answer(
        "Hộp màu xanh dương trắng thế nào?",
        medicine_name="Mexcold 650",
    )

    assert medicine_name == "Mexcold 650"
    assert "Bao bì" in answer
    assert "xanh dương" in answer
    assert source == "Ảnh HOP"


def test_text_rag_source_question_prefers_indication_and_source() -> None:
    chunks = [
        TextChunk(
            "Glotadol 650",
            "Bao bì",
            "Ảnh hộp mẫu có nền đỏ tím sẫm, tên Glotadol và hàm lượng màu trắng.",
            "Ảnh HOP",
        ),
        TextChunk(
            "Glotadol 650",
            "Chỉ định",
            "Giảm đau và hạ sốt trong đau đầu, đau răng, đau khớp, cảm cúm.",
            "Tờ hướng dẫn sử dụng Thuốc Glotadol 650 Abbott",
        ),
    ]
    index = TextFaissIndex(3)
    index.add(
        np.asarray([[0, 1, 0], [1, 0, 0]], dtype=np.float32),
        chunks,
    )
    rag = TextRagService(FakeEmbedder(), index)

    for question in (
        "tra cứu Glotadol 650 ở đâu bạn có",
        "Glotadol 650 từ đâu có",
    ):
        answer, medicine_name, source = rag.answer(
            question,
            medicine_name="Glotadol 650",
        )

        assert medicine_name == "Glotadol 650"
        assert "Chỉ định" in answer
        assert "Giảm đau và hạ sốt" in answer
        assert source == "Tờ hướng dẫn sử dụng Thuốc Glotadol 650 Abbott"


def test_text_rag_finds_full_medicine_names_in_source_questions() -> None:
    chunks = [
        TextChunk("Gestimed 20", "Chỉ định", "Treats ulcers.", "Leaflet"),
        TextChunk("Mexcold 650", "Chỉ định", "Relieves pain.", "Leaflet"),
    ]
    index = TextFaissIndex(3)
    index.add(np.ones((len(chunks), 3), dtype=np.float32), chunks)
    rag = TextRagService(FakeEmbedder(), index)

    assert rag.find_medicines_mentioned("Gestimed 20 từ đâu có") == [
        "Gestimed 20"
    ]
    assert rag.find_medicines_mentioned("Mexcold650 trích tài liệu từ đâu") == [
        "Mexcold 650"
    ]


def test_text_rag_has_citations_for_bivouri_and_exopadin() -> None:
    chunks = chunks_from_csv(Path("docs/rag-text/thuoc_48.csv"))
    chunks += chunks_from_csv(Path("docs/rag-text/bao_bi_hop.csv"))
    index = TextFaissIndex(3)
    index.add(np.ones((len(chunks), 3), dtype=np.float32), chunks)
    rag = TextRagService(FakeEmbedder(), index)

    expected_sources = {
        "Bivouri 80": "Tờ hướng dẫn sử dụng Thuốc Bivouri 80 Febuxostat",
        "Exopadin": "Tờ hướng dẫn sử dụng Viên nén Exopadin 60mg",
    }
    for medicine_name, expected_source in expected_sources.items():
        answer, matched_name, source = rag.answer(
            "trích dẫn tài liệu",
            medicine_name=medicine_name,
        )

        assert matched_name == medicine_name
        assert "Chỉ định" in answer
        assert source == expected_source


def test_text_rag_safety_query_returns_safety_sections_not_packaging() -> None:
    chunks = chunks_from_csv(Path("docs/rag-text/thuoc_48.csv"))
    chunks += chunks_from_csv(Path("docs/rag-text/bao_bi_hop.csv"))
    index = TextFaissIndex(3)
    index.add(np.ones((len(chunks), 3), dtype=np.float32), chunks)
    rag = TextRagService(FakeEmbedder(), index)

    answer, medicine_name, _ = rag.answer(
        "thuốc này không hợp hay hỗ trợ khi uống cùng thuốc nào, "
        "hay không uống khi bị gì",
        medicine_name="Vien TieuChay Lopradium 040",
    )

    assert medicine_name == "Lopradium"
    assert "Chống chỉ định" in answer
    assert "Lưu ý" in answer
    assert "Tác dụng phụ" in answer
    assert "Bao bì" not in answer


def test_text_rag_does_not_mix_other_medicines_for_candidate_name() -> None:
    answer, medicine_name, _ = service().answer(
        "Thuốc này có hoạt chất gì?",
        medicine_name="Coxileb 200",
    )

    assert medicine_name == "Coxileb 200"
    assert "Giảm đau" in answer
    assert "Becacold-E" not in answer


def test_text_rag_matches_ocr_name_with_missing_spaces() -> None:
    answer, medicine_name, _ = service().answer(
        "Thuốc này dùng để điều trị bệnh gì?",
        medicine_name="Vien TieuChay Coxileb200 039",
    )

    assert medicine_name == "Coxileb 200"
    assert "Giảm đau" in answer


def test_text_rag_limits_generic_question_context() -> None:
    answer, _, _ = service().answer("thuốc ho")

    assert len(answer.splitlines()) <= TextRagService._ANSWER_TOP_K


def test_find_medicines_by_indication_ignores_side_effects() -> None:
    chunks = [
        TextChunk(
            "Berberin",
            "Chỉ định",
            "Điều trị tiêu chảy do nhiễm khuẩn",
            "Tờ hướng dẫn Berberin",
        ),
        TextChunk(
            "Coxileb 200",
            "Tác dụng phụ",
            "Có thể gây đau bụng và tiêu chảy",
            "Tờ hướng dẫn Coxileb",
        ),
    ]
    index = TextFaissIndex(3)
    index.add(np.eye(2, 3, dtype=np.float32), chunks)
    rag = TextRagService(FakeEmbedder(), index)

    matches = rag.find_medicines_by_indication("liệt kê thuốc tiêu chảy")

    assert [chunk.medicine_name for chunk in matches] == ["Berberin"]


def test_name_fragment_search_returns_all_matching_brand_names() -> None:
    chunks = [
        TextChunk("Agi-Neurin", "Chỉ định", "Vitamin B", "Tờ hướng dẫn"),
        TextChunk("Agimepzol 20", "Chỉ định", "Omeprazol", "Tờ hướng dẫn"),
        TextChunk("Spas-agi 60", "Chỉ định", "Alverin", "Tờ hướng dẫn"),
        TextChunk("Mexcold 650", "Chỉ định", "Paracetamol", "Tờ hướng dẫn"),
    ]
    index = TextFaissIndex(3)
    index.add(np.ones((len(chunks), 3), dtype=np.float32), chunks)
    rag = TextRagService(FakeEmbedder(), index)

    matches = rag.find_medicines_by_name_fragment("agi")

    assert matches == ["Agi-Neurin", "Agimepzol 20", "Spas-agi 60"]


def test_catalog_indication_search_finds_medicines_for_common_conditions() -> None:
    chunks = chunks_from_csv(Path("docs/rag-text/thuoc_48.csv"))
    index = TextFaissIndex(3)
    index.add(np.ones((len(chunks), 3), dtype=np.float32), chunks)
    rag = TextRagService(FakeEmbedder(), index)

    headache = rag.find_medicines_by_indication("liệt kê thuốc trị nhức")
    toothache = rag.find_medicines_by_indication("thuốc đau răng")
    gout = rag.find_medicines_by_indication("liệt kê các thuốc trị gút")
    diarrhea = rag.find_medicines_by_indication("thuốc tiêu chảy")

    assert {chunk.medicine_name for chunk in headache} == {
        "Becacold-E",
        "Hapacol Caplet 500",
        "Glotadol 650",
        "Mexcold 650",
    }
    assert {chunk.medicine_name for chunk in toothache} == {
        "Hapacol Caplet 500",
        "Glotadol 650",
        "Mexcold 650",
    }
    assert {chunk.medicine_name for chunk in gout} == {
        "Bivouri 80",
        "Opedulox 40",
    }
    assert {chunk.medicine_name for chunk in diarrhea} == {
        "Zinc",
        "Berberin",
        "Berberin Domesco",
        "Biolac Biopharco",
        "Loperamide Stella",
        "Lopradium",
    }


def test_medicine_catalog_has_no_encoding_question_mark_placeholders() -> None:
    source = Path("docs/rag-text/thuoc_48.csv")
    with source.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    corrupted = [
        (row["ten_thuoc"], field)
        for row in rows
        for field, value in row.items()
        if "?" in value
    ]

    assert corrupted == []


def test_chunks_from_csv_supports_windows_vietnamese_encoding(tmp_path) -> None:
    source = tmp_path / "thuoc.csv"
    source.write_bytes(
        "ten_thuoc,hoat_chat\nĐau thuoc,Paracetamol\n".encode("cp1258")
    )

    chunks = chunks_from_csv(source)

    assert chunks[0].medicine_name == "Đau thuoc"
    assert chunks[0].text == "Paracetamol"


def test_indication_search_matches_windows_vietnamese_combining_marks(
    tmp_path,
) -> None:
    source = tmp_path / "indications.csv"
    source.write_bytes(
        b"ten_thuoc,chi_dinh\nBerberin,Dieu tri tieu cha\xd2y\n"
    )
    chunks = chunks_from_csv(source)
    index = TextFaissIndex(3)
    index.add(np.asarray([[1, 0, 0]], dtype=np.float32), chunks)
    rag = TextRagService(FakeEmbedder(), index)

    matches = rag.find_medicines_by_indication("thuốc tiêu chảy")

    assert [chunk.medicine_name for chunk in matches] == ["Berberin"]


def test_chunks_from_csv_includes_packaging_description_and_source(tmp_path) -> None:
    source = tmp_path / "packaging.csv"
    source.write_text(
        "ten_thuoc,mo_ta_bao_bi,nguon\n"
        '"Mexcold 650","Hộp nền trắng, mảng xanh dương.","Ảnh HOP: Mexcold"\n',
        encoding="utf-8",
    )

    chunks = chunks_from_csv(source)

    assert chunks == [
        TextChunk(
            "Mexcold 650",
            "Bao bì",
            "Hộp nền trắng, mảng xanh dương.",
            "Ảnh HOP: Mexcold",
        )
    ]
