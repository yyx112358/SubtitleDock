from __future__ import annotations

from subtitledock.files import clean_filename, is_allowed_extension, safe_output_stem


def test_clean_filename_strips_paths_and_bad_characters():
    name = clean_filename(r"C:\fakepath\视频 名字?.mp4")
    assert name == "视频 名字_.mp4"
    assert "/" not in name and "\\" not in name
    assert clean_filename("../../etc/passwd") == "passwd"
    assert clean_filename("") == "video"
    assert clean_filename("CON.mp4").upper().startswith("_CON")
    assert clean_filename("movie.MKV").endswith(".MKV")


def test_safe_output_stem_and_extension_check():
    assert safe_output_stem("dir/sub.name.mp4") == "sub.name"
    assert safe_output_stem("无扩展名") == "无扩展名"
    assert is_allowed_extension("movie.MOV", {"mov"})
    assert not is_allowed_extension("exe", {"mp4"})
