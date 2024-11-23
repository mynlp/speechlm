from speechlm.analysis.units_stats import extract_units


def test_extract_units():
    unit_list: list[str] = ["1", "2", "3", "1"]
    expected = ["1", "2", "3", "1"]
    assert extract_units(unit_list, dedup=False) == expected


def test_extract_units_with_dups():
    unit_list: list[str] = ["1", "1", "1", "2", "3", "1"]
    expected = ["1", "1", "1", "2", "3", "1"]
    assert extract_units(unit_list, dedup=False) == expected


def test_extract_units_dedup():
    unit_list: list[str] = ["1", "1", "1", "2", "3", "1"]
    expected = ["1", "2", "3", "1"]
    assert extract_units(unit_list, dedup=True) == expected


def test_extract_units_dedup_2():
    unit_list: list[str] = ["1", "1", "1", "2", "3", "3", "1"]
    expected = ["1", "2", "3", "1"]
    assert extract_units(unit_list, dedup=True) == expected


def test_extract_units_empty():
    unit_list: list[str] = []
    expected = []
    assert extract_units(unit_list, dedup=False) == expected
