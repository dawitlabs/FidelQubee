"""Source parsing: misalignment is fatal, columns are read by name, blanks counted."""

from __future__ import annotations

from pathlib import Path

import pytest

from fidelqubee.collection.loaders import (
    LoaderError,
    MultiParallelRow,
    document_from_url,
    join_multiparallel,
    load_line_aligned,
    read_tico_tsv,
)
from fidelqubee.collection.sources import REGISTRY, Source


@pytest.fixture
def source() -> Source:
    return REGISTRY["aau_jw_bible"]


def _write(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class TestLineAligned:
    def test_matching_files_pair_up_in_order(self, source: Source, tmp_path: Path) -> None:
        am = _write(tmp_path / "am.txt", ["ሰላም", "ጤና", "እንደምን"])
        om = _write(tmp_path / "om.txt", ["Nagaa", "Fayyaa", "Akkam"])
        result = load_line_aligned(source, am, om)
        assert [(r.raw_am, r.raw_om) for r in result.records] == [
            ("ሰላም", "Nagaa"),
            ("ጤና", "Fayyaa"),
            ("እንደምን", "Akkam"),
        ]
        assert result.lines_read == 3

    def test_a_length_mismatch_refuses_to_pair_anything(
        self, source: Source, tmp_path: Path
    ) -> None:
        """Off-by-one alignment would silently mispair every later sentence."""
        am = _write(tmp_path / "am.txt", ["ሰላም", "ጤና", "እንደምን"])
        om = _write(tmp_path / "om.txt", ["Nagaa", "Fayyaa"])
        with pytest.raises(LoaderError, match="not line-aligned"):
            load_line_aligned(source, am, om)

    def test_blank_lines_are_skipped_and_counted(self, source: Source, tmp_path: Path) -> None:
        am = _write(tmp_path / "am.txt", ["ሰላም", "", "እንደምን"])
        om = _write(tmp_path / "om.txt", ["Nagaa", "Fayyaa", "Akkam"])
        result = load_line_aligned(source, am, om)
        assert len(result.records) == 2
        assert result.skipped_blank == 1
        assert result.lines_read == 3

    def test_the_source_registry_metadata_travels_onto_every_record(
        self, source: Source, tmp_path: Path
    ) -> None:
        am = _write(tmp_path / "am.txt", ["ሰላም"])
        om = _write(tmp_path / "om.txt", ["Nagaa"])
        record = load_line_aligned(source, am, om, checksum="abc").records[0]
        assert record.dataset == source.dataset_id
        assert record.license_id == source.license_id
        assert record.domain == source.domain
        assert record.provenance.source_url == source.canonical_url
        assert record.provenance.file_checksum == "abc"

    def test_record_ids_are_traceable_to_a_line_number(
        self, source: Source, tmp_path: Path
    ) -> None:
        am = _write(tmp_path / "am.txt", ["ሰላም", "ጤና"])
        om = _write(tmp_path / "om.txt", ["Nagaa", "Fayyaa"])
        ids = [r.source_record_id for r in load_line_aligned(source, am, om).records]
        assert ids[0].endswith(":1")
        assert ids[1].endswith(":2")


class TestMultiParallelJoin:
    def test_two_target_languages_are_joined_on_the_shared_key(self, source: Source) -> None:
        rows = [
            MultiParallelRow("k1", "doc-a", {"am": "ሰላም", "om": "Nagaa"}),
            MultiParallelRow("k2", "doc-a", {"am": "ጤና", "om": "Fayyaa"}),
        ]
        result = join_multiparallel(
            source,
            rows,
            amharic_language="am",
            oromo_language="om",
            align_method="human_translation_via_english_source",
        )
        assert len(result.records) == 2
        assert result.records[0].align_method == "human_translation_via_english_source"

    def test_a_row_missing_one_language_is_skipped(self, source: Source) -> None:
        rows = [
            MultiParallelRow("k1", "doc-a", {"am": "ሰላም"}),
            MultiParallelRow("k2", "doc-a", {"am": "ጤና", "om": "Fayyaa"}),
        ]
        result = join_multiparallel(
            source, rows, amharic_language="am", oromo_language="om", align_method="x"
        )
        assert len(result.records) == 1
        assert result.skipped_blank == 1

    def test_the_document_id_groups_sentences_of_one_document(self, source: Source) -> None:
        rows = [
            MultiParallelRow(f"k{i}", "doc-a", {"am": f"ሰላም {i}", "om": f"Nagaa {i}"})
            for i in range(3)
        ]
        result = join_multiparallel(
            source, rows, amharic_language="am", oromo_language="om", align_method="x"
        )
        assert len({r.doc_id for r in result.records}) == 1

    def test_the_english_pivot_provenance_is_recorded_not_hidden(self, source: Source) -> None:
        """Both sides translated from English is a fact that must travel along."""
        rows = [MultiParallelRow("k1", "d", {"am": "ሰላም", "om": "Nagaa"})]
        record = join_multiparallel(
            source,
            rows,
            amharic_language="am",
            oromo_language="om",
            align_method="human_translation_via_english_source",
        ).records[0]
        assert "english" in record.align_method


class TestTicoTsv:
    def test_columns_are_read_by_name_not_position(self, tmp_path: Path) -> None:
        path = tmp_path / "tico.tsv"
        path.write_text(
            "targetString\tstringID\tsourceString\turl\n"
            "Nagaa\tid-1\tHello\thttps://example.invalid/a\n",
            encoding="utf-8",
        )
        rows = list(read_tico_tsv(path))
        assert rows == [("id-1", "https://example.invalid/a", "Hello", "Nagaa")]

    def test_a_missing_required_column_fails_loudly(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.tsv"
        path.write_text("stringID\tsourceString\nid-1\tHello\n", encoding="utf-8")
        with pytest.raises(LoaderError, match="targetString"):
            list(read_tico_tsv(path))


class TestDocumentFromUrl:
    def test_a_url_becomes_a_stable_document_id(self) -> None:
        url = "https://www.who.int/news-room/q-a-detail/coronavirus"
        assert document_from_url(url) == document_from_url(url)

    def test_two_pages_of_one_site_are_different_documents(self) -> None:
        assert document_from_url("https://a.invalid/one") != document_from_url(
            "https://a.invalid/two"
        )

    def test_an_empty_url_does_not_produce_a_shared_group(self) -> None:
        """Every record landing in one group would destroy the split."""
        assert document_from_url("") != document_from_url("https://a.invalid/one")
