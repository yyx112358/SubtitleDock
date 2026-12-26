import pytest

from subtitledock import exclude


def test_normalize_entries_splits_and_dedupes():
    entries = exclude.normalize_entries(
        " backup , Tv/Done，@eaDir ;; backup/ , \\tv\\done \n "
    )
    assert entries == ["backup", "Tv/Done", "@eaDir"]


@pytest.mark.parametrize("bad", ["../x", "a/../b", "C:/x", "a:stream", "."])
def test_normalize_entries_rejects_path_escapes(bad):
    with pytest.raises(ValueError):
        exclude.normalize_entries([bad])


def test_is_excluded_matches_names_anywhere_and_relative_paths_only_at_root():
    exclude.configure(["backup", "tv/done"])
    assert exclude.is_excluded("backup") is True
    assert exclude.is_excluded("a/backup") is True
    assert exclude.is_excluded("a/Backup/sub") is True
    assert exclude.is_excluded("tv/done") is True
    assert exclude.is_excluded("tv/done/sub") is True
    assert exclude.is_excluded("tv/other") is False
    assert exclude.is_excluded("mytv/done") is False
    assert exclude.is_excluded("tv/done2") is False
    assert exclude.is_excluded(".") is False


def test_load_and_save_roundtrip_and_fallback(tmp_path):
    data_dir = tmp_path / "data"
    assert exclude.load_entries(data_dir, "backup, tv/done") == ["backup", "tv/done"]
    exclude.save_entries(data_dir, ["Drafts", "tv/done"])
    assert exclude.load_entries(data_dir, "backup") == ["Drafts", "tv/done"]
    exclude.save_entries(data_dir, [])
    assert exclude.load_entries(data_dir, "backup") == []


def test_match_rule_reports_the_matching_entry():
    exclude.configure(["Backup", "tv/done"])
    assert exclude.match_rule("a/backup/x") == "Backup"
    assert exclude.match_rule("tv/Done") == "tv/done"
    assert exclude.match_rule("tv/other") is None
