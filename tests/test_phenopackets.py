import json
import zipfile

from raregnosis_ai import phenopackets


def _packet(pid, disease, terms, excluded=()):
    return {"id": pid, "subject": {"id": pid},
            "phenotypicFeatures": [{"type": {"id": t}} for t in terms] + [{"type": {"id": t}, "excluded": True} for t in excluded],
            "interpretations": [{"diagnosis": {"disease": {"id": disease, "label": "x"}, "genomicInterpretations": [
                {"variantInterpretation": {"variationDescriptor": {"geneContext": {"symbol": "GENEA"}}}}]}}],
            "metaData": {"externalReferences": [{"id": "PMID:123"}]}}


def test_load_and_build(kb, tmp_path):
    z = tmp_path / "p.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("v/A/p1.json", json.dumps(_packet("p1", "OMIM:100003", ["HP:0001250", "HP:0002650", "HP:0004322",
                                                                         "HP:0000252", "HP:0000501"], ["HP:0000478"])))
        f.writestr("v/A/bad.json", "{not json")
        f.writestr("v/A/orpha.json", json.dumps(_packet("p2", "ORPHA:1", ["HP:0001250"] * 5)))
    pts = phenopackets.load(z)
    assert len(pts) == 1 and pts[0].excluded == ("HP:0000478",) and pts[0].genes == ("GENEA",)
    cases = phenopackets.build_temporal(kb, pts, {"OMIM:100003": "2026-10-01"})
    assert cases[0].source == "phenopacket" and cases[0].patient_ref.startswith("PMID:123")
    assert "HP:0000478" not in cases[0].hpo_terms and cases[0].labels == ["OMIM:100003"]
