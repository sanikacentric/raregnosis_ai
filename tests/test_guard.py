from raregnosis_ai.guard import GuardConfig, calibrate, check


def test_supported_when_disease_explains_patient(kb):
    r = check(kb, ["HP:0002069", "HP:0000252"], "OMIM:100001", GuardConfig(tau=0.6, distinctive_ic=0.5))
    assert r.decision == "supported"
    assert r.coverage == 1.0
    assert set(r.matched) == {"HP:0002069", "HP:0000252"}


def test_unverified_when_disease_missing_from_snapshot(kb_2025):
    r = check(kb_2025, ["HP:0001250"], "OMIM:100003", GuardConfig())
    assert r.decision == "unverified" and r.coverage is None


def test_insufficient_lists_unexplained_distinctive_terms(kb):
    cfg = GuardConfig(tau=0.9, distinctive_ic=0.5, max_unexplained=0)
    r = check(kb, ["HP:0002069", "HP:0000501"], "OMIM:100001", cfg)
    assert r.decision == "insufficient"
    assert r.unexplained == ["HP:0000501"]


def test_none_disease_is_unverified(kb):
    assert check(kb, ["HP:0001250"], None, GuardConfig()).decision == "unverified"


def test_calibrate_separates_correct_from_wrong():
    pts = [(0.95, [], True), (0.9, [], True), (0.88, ["x"], True), (0.6, ["a", "b"], False), (0.55, ["a"], False)]
    cfg = calibrate(pts)
    assert 0.6 < cfg.tau <= 0.88
    assert cfg.max_unexplained >= 1


def test_guard_config_roundtrip(tmp_path):
    p = tmp_path / "g.json"
    GuardConfig(tau=0.7, max_unexplained=2).save(p)
    assert GuardConfig.load(p) == GuardConfig(tau=0.7, max_unexplained=2)
    assert GuardConfig.load(tmp_path / "missing.json") == GuardConfig()
