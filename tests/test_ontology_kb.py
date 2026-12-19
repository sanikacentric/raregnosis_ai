import math

from raregnosis_ai.kb import parse_frequency


def test_obo_parsing(ont):
    assert ont.label("HP:0001250") == "Seizure"
    assert "HP:9999999" not in ont.names  # obsolete dropped
    assert ont.canonical("HP:0005484") == "HP:0000252"  # alt_id
    assert {"HP:0001250", "HP:0000707", "HP:0000118", "HP:0000001"} <= ont.ancestors("HP:0002069")


def test_lookup(ont):
    assert ont.lookup("epileptic seizure")[0]["id"] == "HP:0001250"
    assert ont.lookup("HP:0000501")[0]["name"] == "Glaucoma"
    assert any(h["id"] == "HP:0002069" for h in ont.lookup("seizure", limit=5))


def test_frequency_parsing():
    assert parse_frequency("1/2") == 0.5
    assert parse_frequency("45%") == 0.45
    assert parse_frequency("HP:0040281") == 0.9
    assert parse_frequency("") == 0.5


def test_kb_filters_not_and_non_phenotype(kb):
    beta = kb.diseases["OMIM:100002"]
    assert "HP:0000252" not in beta.terms           # NOT annotation excluded
    assert "HP:0000005" not in kb.diseases["OMIM:100003"].terms  # aspect I excluded
    assert kb.diseases["OMIM:100003"].genes == ("GENEC",)        # non-Mendelian dropped


def test_snapshot_excludes_later_curation(kb_2025):
    assert "OMIM:100003" not in kb_2025.diseases
    assert {"OMIM:100001", "OMIM:100002"} == set(kb_2025.diseases)


def test_information_content(kb):
    # Root is in every disease closure -> IC 0; seizure in 2 of 3 diseases
    assert kb.term_ic("HP:0000118") == 0
    assert math.isclose(kb.term_ic("HP:0001250"), -math.log(2 / 3))


def test_coverage_exact_parent_and_unrelated(kb):
    alpha = kb._closure["OMIM:100001"]
    assert kb.coverage(["HP:0002069"], alpha).score == 1.0           # exact
    assert kb.coverage(["HP:0001250"], alpha).credits["HP:0001250"] == 1.0  # patient more general
    cov = kb.coverage(["HP:0000501"], alpha)                          # glaucoma: unrelated
    assert cov.score == 0.0


def test_rank_diseases_and_genes(kb):
    ranked = kb.rank_diseases(["HP:0002069", "HP:0000252"], top_k=3)
    assert ranked[0]["disease_id"] == "OMIM:100001"
    assert kb.rank_genes(["HP:0000501"], top_k=1)[0]["gene"] == "GENEB"


def test_search(kb):
    assert kb.search("beta syndrome")[0]["disease_id"] == "OMIM:100002"
    assert kb.search("OMIM:100003")[0]["name"] == "Gamma syndrome"
