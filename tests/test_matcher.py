import pytest

from src.player_matcher import match_player, normalize_name


@pytest.mark.parametrize("raw, clean", [
    ("Luka Dončić", "luka doncic"),
    ("P.J. Washington", "pj washington"),
    ("De’Aaron Fox", "deaaron fox"),
    ("Shai Gilgeous-Alexander", "shai gilgeous alexander"),
    ("Jimmy Butler III", "jimmy butler"),
    ("Jaren Jackson, Jr.", "jaren jackson"),
    ("Nikola Đurišić", "nikola durisic"),
    ("", ""), (None, ""), (23, ""),
])
def test_normalize(raw, clean):
    assert normalize_name(raw) == clean


@pytest.mark.parametrize("name, listed", [
    ("Luka Doncic", "Luka Dončić"),
    ("Jaren Jackson", "Jaren Jackson Jr."),
    ("Giannis Antetokunmpo", "Giannis Antetokounmpo"),  # typo
])
def test_same_player_matches(name, listed):
    assert match_player(name, ["Stephen Curry", listed]).name == listed


@pytest.mark.parametrize("name, candidates", [
    ("Totally Unknown", ["Luka Dončić", "Stephen Curry"]),
    ("Jalen Williams", ["Jaylin Williams"]),       # different real players
    ("Tim Hardaway Sr.", ["Tim Hardaway Jr."]),    # father and son
    ("Stephen Curry", []),
    ("Stephen Curry", [None, 5, ""]),
    (None, ["Stephen Curry"]),
])
def test_unsure_means_no_match(name, candidates):
    assert match_player(name, candidates).name is None


def test_suffix_breaks_ties():
    names = ["Gary Payton", "Gary Payton II"]
    assert match_player("Gary Payton II", names).name == "Gary Payton II"
    assert match_player("Gary Payton", names).name == "Gary Payton"
    assert match_player("Gary Payton", ["Gary Payton II", "Gary Payton Sr."]).reason == "ambiguous"
