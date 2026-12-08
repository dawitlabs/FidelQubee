"""The arity reader, including the cases that would silently report good alignment."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from fidelqubee.collection import opus_alignment as oa

_HEADER = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<cesAlign version="1.0">\n'
    ' <linkGrp targType="s" fromDoc="am/x.xml.gz" toDoc="om/x.xml.gz">\n'
)
_FOOTER = " </linkGrp>\n</cesAlign>\n"


def _write(tmp_path: Path, links: str, *, gzipped: bool = False) -> Path:
    body = _HEADER + links + _FOOTER
    if gzipped:
        path = tmp_path / "align.xml.gz"
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write(body)
        return path
    path = tmp_path / "align.xml"
    path.write_text(body, encoding="utf-8")
    return path


def _links(*targets: str) -> str:
    return "".join(f'  <link id="L{i}" xtargets="{t}" />\n' for i, t in enumerate(targets, start=1))


def test_reads_both_sides_of_a_one_to_one_link(tmp_path: Path) -> None:
    source, target, links = oa.read_links(_write(tmp_path, _links("4;9")))
    assert source == "am/x.xml.gz"
    assert target == "om/x.xml.gz"
    assert len(links) == 1
    assert links[0].source_ids == ("4",)
    assert links[0].target_ids == ("9",)
    assert links[0].is_one_to_one
    assert links[0].sentences_concatenated == 0


def test_reads_a_gzipped_file(tmp_path: Path) -> None:
    _, _, links = oa.read_links(_write(tmp_path, _links("1;2"), gzipped=True))
    assert len(links) == 1


def test_one_to_many_is_not_one_to_one(tmp_path: Path) -> None:
    _, _, links = oa.read_links(_write(tmp_path, _links("1;16 17 18")))
    link = links[0]
    assert link.arity == (1, 3)
    assert not link.is_one_to_one
    assert link.sentences_concatenated == 2


def test_many_to_many_counts_concatenation_on_both_sides(tmp_path: Path) -> None:
    _, _, links = oa.read_links(_write(tmp_path, _links("1 2;5 6 7")))
    assert links[0].sentences_concatenated == 3


def test_arity_separates_the_four_shapes(tmp_path: Path) -> None:
    _, _, links = oa.read_links(_write(tmp_path, _links("1;1", "2;2 3", "4 5;6", "7 8;9 10")))
    report = oa.arity("am", "om", links)
    assert report.one_to_one == 1
    assert report.target_multiple == 1
    assert report.source_multiple == 1
    assert report.both_multiple == 1
    assert report.arity_counts == {"1:1": 1, "1:2": 1, "2:1": 1, "2:2": 1}
    assert report.one_to_one_rate == 0.25
    assert report.largest_arity == (2, 2)


def test_empty_side_is_counted_separately_and_not_as_an_alignment(tmp_path: Path) -> None:
    """A link with nothing on one side produces no Moses line.

    Counting it among the usable links would make ``agrees_with`` disagree with
    the Moses file for a corpus that is in fact consistent.
    """
    _, _, links = oa.read_links(_write(tmp_path, _links("1;", ";2", "3;3")))
    report = oa.arity("am", "om", links)
    assert report.links == 3
    assert report.usable_links == 1
    assert report.source_only == 1
    assert report.target_only == 1
    assert report.agrees_with(1)
    assert not report.agrees_with(3)


def test_a_file_with_no_linkgrp_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.xml"
    path.write_text('<?xml version="1.0"?>\n<cesAlign/>\n', encoding="utf-8")
    with pytest.raises(oa.AlignmentError, match="no linkGrp"):
        oa.read_links(path)


def test_a_linkgrp_with_no_links_raises(tmp_path: Path) -> None:
    """An empty parse must not read as a corpus with perfect alignment."""
    with pytest.raises(oa.AlignmentError, match="no link elements"):
        oa.read_links(_write(tmp_path, ""))


def test_contiguous_runs_groups_consecutive_identifiers(tmp_path: Path) -> None:
    _, _, links = oa.read_links(_write(tmp_path, _links("1;1", "2;2", "3;3", "50;4", "51;5")))
    proxy = oa.contiguous_runs(links)
    assert proxy.runs == 2
    assert proxy.largest_run == 3
    assert proxy.singleton_runs == 0
    assert proxy.monotonic_links == 4
    # Five links give four adjacent pairs, and all four are in order. Dividing
    # by the link count instead would report 0.8 for a corpus in perfect order.
    assert proxy.adjacent_pairs == 4
    assert proxy.monotonic_rate == 1.0


def test_contiguous_runs_counts_a_backwards_jump_as_non_monotonic(tmp_path: Path) -> None:
    _, _, links = oa.read_links(_write(tmp_path, _links("5;1", "1;2", "6;3")))
    proxy = oa.contiguous_runs(links)
    assert proxy.monotonic_links == 1
    assert proxy.total_links == 3


def test_non_numeric_identifiers_are_their_own_runs(tmp_path: Path) -> None:
    """Guessing an order for them would invent the structure being measured."""
    _, _, links = oa.read_links(_write(tmp_path, _links("s1;1", "s2;2", "1;3")))
    proxy = oa.contiguous_runs(links)
    assert proxy.runs == 3
    assert proxy.singleton_runs == 3


def test_a_single_identifier_is_a_run_of_one(tmp_path: Path) -> None:
    _, _, links = oa.read_links(_write(tmp_path, _links("7;1")))
    proxy = oa.contiguous_runs(links)
    assert proxy.runs == 1
    assert proxy.largest_run == 1
    assert proxy.singleton_runs == 1


def test_describe_is_json_serializable_and_names_the_proxy(tmp_path: Path) -> None:
    _, _, links = oa.read_links(_write(tmp_path, _links("1;1 2")))
    report = oa.arity("am", "om", links).describe()
    proxy = oa.contiguous_runs(links).describe()
    assert report["one_to_one_links"] == 0
    assert "paragraph pair" in str(report["what_one_to_one_means"])
    assert "not evidence of which article" in str(proxy["this_is_a_proxy"])


def test_the_real_wikimedia_alignment_is_mostly_not_one_to_one() -> None:
    """The Phase B headline, asserted against the acquired file.

    Skipped rather than failed when the file is absent, because it is corpus
    data and corpus data is never committed.
    """
    path = Path("data/raw/opus_wikimedia_xml/am-om.xml.gz")
    if not path.exists():
        pytest.skip(f"{path} not acquired")
    source, target, links = oa.read_links(path)
    report = oa.arity(source, target, links)
    assert report.usable_links == 748
    assert report.agrees_with(748)
    assert report.one_to_one == 324
    assert report.one_to_one_rate < 0.44
    assert report.arity_counts == {"1:1": 324, "1:2": 154, "1:3": 255, "2:1": 6, "3:1": 9}
    assert report.sentences_concatenated == 688
