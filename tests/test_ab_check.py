from ab_check import diff_segments, normalize, summarize


def test_normalize_drops_numerals_and_er():
    assert normalize("他她它儿 一二三") == "他他他"


def test_homophone_not_substantive():
    rows = diff_segments(normalize("我在家"), normalize("我再家"))  # 在/再 同音
    assert len(rows) == 1 and rows[0]["homophone"] is True
    assert summarize("filter", rows)["counts"]["substantive"] == 0


def test_detected_and_false_positive_counts():
    defect = diff_segments(normalize("每周次口语"), normalize("每周口语"))
    assert summarize("filter", defect)["verdict"] == "suspect"
    clean = diff_segments(normalize("他来了"), normalize("她来了"))
    assert clean == []
    assert summarize("filter", clean)["verdict"] == "pass"
