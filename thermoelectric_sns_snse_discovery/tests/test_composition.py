import pytest

from tesd.composition import (
    Candidate, FormulaError, candidate_from_formula, composition_key, is_mixed_formula,
    is_target_family, parse_formula, to_sites, validate_candidate,
)


@pytest.mark.parametrize("f,exp", [
    ("Sn0.985Na0.015Se", {"Sn": 0.985, "Na": 0.015, "Se": 1.0}),
    ("Sn.985Na.015Se", {"Sn": 0.985, "Na": 0.015, "Se": 1.0}),
    ("Sn0.985 Na0.015 Se1", {"Sn": 0.985, "Na": 0.015, "Se": 1.0}),
    ("(SnS)0.5(SnSe)0.5", {"Sn": 1.0, "S": 0.5, "Se": 0.5}),
])
def test_parse(f, exp):
    got = parse_formula(f)
    assert got.keys() == exp.keys()
    for k in exp:
        assert got[k] == pytest.approx(exp[k])


def test_mixed_formula_rejected():
    assert is_mixed_formula("SnSe0.95 + 1 wt% SmCl3")
    with pytest.raises(FormulaError):
        parse_formula("SnSe0.95 + 1 wt% SmCl3")


def test_garbage_rejected():
    with pytest.raises(FormulaError):
        parse_formula("Sn-Se")


def test_composition_key_scale_invariant():
    assert composition_key(parse_formula("Sn2Se2")) == composition_key(parse_formula("SnSe"))


@pytest.mark.parametrize("f,exp", [
    ("SnSe", True), ("SnS0.91Se0.09", True), ("Sn0.98Na0.02S", True),
    ("Cu2SnSe3", False), ("Ag8SnSe6", False), ("Sn1.03Se0.12Te0.88", False),  # SnTe family
    ("Pb0.84Sb0.012Sn0.15Se0.5Te0.25S0.25", False), ("SnTe", False),
])
def test_target_family(f, exp):
    assert is_target_family(parse_formula(f)) is exp


def test_sites_sum_to_one():
    sc = to_sites(parse_formula("Sn0.96Na0.01Pb0.03S0.91Se0.09"))
    assert sum(sc.cation.values()) == pytest.approx(1)
    assert sum(sc.anion.values()) == pytest.approx(1)
    assert sc.host == "SnS"


def test_anti_compensation():
    c = Candidate("SnSe", {"Na": 0.01, "Bi": 0.01})
    assert any("anti-compensation" in e for e in validate_candidate(c))


def test_windows_enforced():
    assert validate_candidate(Candidate("SnS", {"Na": 0.02}, ("Pb", 0.05), ("Se", 0.09))) == []
    assert validate_candidate(Candidate("SnS", {"Na": 0.05}))  # x too high
    assert validate_candidate(Candidate("SnS", {"Na": 0.01}, ("Pb", 0.2)))  # z too high
    assert validate_candidate(Candidate("SnS", {"Na": 0.01}, None, ("Te", 0.05)))  # Te not in SnS
    assert validate_candidate(Candidate("SnSe", {"Na": 0.01}, None, ("Te", 0.2)))  # y too high
    assert validate_candidate(Candidate("SnS", {"Na": 0.01}, axis="b"))  # poly with axis


def test_same_type_codoping_adds_into_x():
    c = Candidate("SnS", {"Na": 0.01, "Ag": 0.02})
    assert c.x == pytest.approx(0.03) and validate_candidate(c) == []
    assert c.carrier_type == "p"


def test_formula_roundtrip():
    c = candidate_from_formula("Sn0.96Na0.01Pb0.03S0.91Se0.09")
    assert c.host == "SnS" and c.tuner == ("Pb", pytest.approx(0.03))
    assert c.anion_alloy[0] == "Se" and c.y == pytest.approx(0.09)
    assert c.doping_class == "triple"
    c2 = candidate_from_formula(c.formula)
    assert c2.formula == c.formula
