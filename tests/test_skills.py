from contractor_matcher.skills import normalise_skills, split_and_clean


def test_split_and_clean_handles_strings_lists_and_blanks():
    assert split_and_clean("Plumbing, Tiling ,") == ["plumbing", "tiling"]
    assert split_and_clean(["  HVAC "]) == ["hvac"]
    assert split_and_clean(None) == []
    assert split_and_clean(float("nan")) == []
    assert split_and_clean("") == []


def test_synonyms_spelling_and_unknown_words():
    known, unknown, corrected = normalise_skills("Electrician, air conditioning, plumbng, xyz")
    assert known == ["electrical", "hvac", "plumbing"]
    assert unknown == ["xyz"]
    assert corrected == {"electrician": "electrical", "air conditioning": "hvac", "plumbng": "plumbing"}


def test_separators_and_duplicates():
    known, unknown, _ = normalise_skills("pest control, pest-control, Pest_Control, plumbing, plumber")
    assert known == ["pest_control", "plumbing"]
    assert unknown == []
