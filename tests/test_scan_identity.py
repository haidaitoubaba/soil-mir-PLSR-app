import pytest

from soil_mir.qc import Scan, group_filenames, group_issues, match_filename, parse_filename


def test_auto_mixes_naming_families_and_preserves_scan_sources():
    names = [
        "471-H1-1.0", "471-H2-2.0", "471-H3-3.0", "472-H4-1.0",
        "batch.csv::25333XS01", "batch.csv::25333XS02.0",
        "25333XS03.CSV", "25333XS04.0", "25607XS01.0",
        "NSSH_001_3_A3.0", "00_blue.12_2.csv", "1234.1",
    ]
    groups, unmatched, rules = group_filenames(reversed(names))
    assert set(groups) == {"471", "472", "25333", "25607", "NSSH_001", "00_blue.12"}
    assert [(s.replicate, s.well) for s in groups["471"]] == [(1, "H1"), (2, "H2"), (3, "H3")]
    assert groups["472"] == [Scan("472-H4-1.0", "472", 1, "H4")]
    assert {s.filename: s.replicate for s in groups["25333"]} == {
        "batch.csv::25333XS01": 1, "batch.csv::25333XS02.0": 2,
        "25333XS03.CSV": 3, "25333XS04.0": 4,
    }
    assert {s.rule for s in groups["25333"]} == {"SampleXSReplicate"}
    assert groups["NSSH_001"][0].rule == "NSSH"
    assert groups["00_blue.12"][0].rule == "Sample_Replicate"
    assert unmatched == ["1234.1"]
    assert rules.startswith("Mixed")
    assert group_filenames(names) == group_filenames(reversed(names))


def test_ambiguous_file_is_named_without_losing_clear_groups():
    # XS01 is both a legitimate well label and the compact replicate marker.
    ambiguous = "A_1_XS01.0"
    scan, reason = match_filename(ambiguous)
    assert scan is None and "Ambiguous" in reason
    assert "sample=A," in reason and "well=XS01" in reason and "sample=A_1_," in reason
    groups, unmatched, rule = group_filenames([ambiguous, "471-H1-1.0"])
    assert list(groups) == ["471"] and unmatched == [ambiguous] and rule == "Sample-Well-Replicate"
    assert parse_filename(ambiguous, "{sample}_{rep}_{well}") == Scan(ambiguous, "A", 1, "XS01")


def test_no_rule_and_opus_suffix_never_becomes_a_replicate():
    names = ["soil-A.1", "88031.9", "88031.csv", "matrix.csv::88031", "other.txt"]
    assert group_filenames(names) == ({}, sorted(names), "No rule detected")
    assert match_filename("88031.9") == (None, "No matching filename rule")
    assert parse_filename("88031.9", r"(?P<sample>.+)\.(?P<replicate>[0-9]+)") is None
    scan, reason = match_filename("S-A1-00.0")
    assert scan is None and "greater than zero" in reason


@pytest.mark.parametrize("filename,sample,replicate", [
    ("NSDA-1030_1.sp", "NSDA-1030", 1),
    ("NSDA-1030_1.SP", "NSDA-1030", 1),
    ("NSDA-1030-noCO2_2.sp", "NSDA-1030-noCO2", 2),
])
def test_auto_groups_perkinelmer_filenames(filename, sample, replicate):
    scan, rule = match_filename(filename)
    assert scan == Scan(filename, sample, replicate)
    assert rule == scan.rule == "Sample_Replicate"


def test_custom_templates_and_legacy_regular_expressions():
    assert parse_filename("p.00-03_H1.7", "p.{sample}-{rep}_{well}") == (
        Scan("p.00-03_H1.7", "00", 3, "H1")
    )
    assert parse_filename("batch.csv::Ba-00103", "{sample}{rep:02}") == (
        Scan("batch.csv::Ba-00103", "Ba-001", 3)
    )
    pattern = r"(?P<sample>.+)__(?P<replicate>\d{2})\.[0-9]+"
    assert parse_filename("a.01__03.1", pattern) == Scan("a.01__03.1", "a.01", 3)
    source = "both.csv::a.01__03.1"
    assert parse_filename(source, pattern) == Scan(source, "a.01", 3)
    assert parse_filename("a.01__03.csv", r"(?P<sample>.+)__(?P<replicate>\d{2})") == (
        Scan("a.01__03.csv", "a.01", 3)
    )
    assert parse_filename("25333XS01.0", "{sample}S{rep}") == Scan("25333XS01.0", "25333X", 1)
    braces = "soil{r}1.csv"
    assert parse_filename(braces, "{sample}{{r}}{rep}") == Scan(braces, "soil", 1)
    key = "matrix.csv::Soil%2FA%25_2"
    assert parse_filename(key, "Auto") == Scan(key, "Soil/A%", 2)


@pytest.mark.parametrize("pattern", [
    "{sample}", "{rep}_{rep}", "{sample}-{typo}-{rep}", "{sample}{rep}",
    "{sample}-{rep:bad}", "(?P<sample>.+)", "(?P<sample>[",
])
def test_invalid_custom_rules_are_reported_even_for_an_empty_batch(pattern):
    with pytest.raises(ValueError):
        group_filenames([], pattern)


def test_duplicate_sources_and_wells_remain_available_for_review():
    groups, _, _ = group_filenames(["001-H1-1.0", "001-H2-1.csv", "batch.csv::001XS01"])
    scans = groups["001"]
    assert len(scans) == 3 and group_issues(scans, 3)["duplicate"] == [1]
    assert [s.well for s in scans] == ["H1", "H2", ""]


def test_equivalent_candidates_do_not_create_an_identity_conflict(monkeypatch):
    from soil_mir.qc import PATTERNS

    monkeypatch.setitem(PATTERNS, "Alternative", "{sample}XS{rep:02}")
    groups, unmatched, _ = group_filenames(["001XS01.0"])
    assert not unmatched and groups["001"] == [Scan("001XS01.0", "001", 1)]
