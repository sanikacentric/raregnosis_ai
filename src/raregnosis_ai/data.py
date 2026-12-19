"""Download the public HPO files the benchmark needs and record exactly what was used.

Files are fetched at runtime from the official HPO GitHub releases and are not
redistributed with this repository. See the HPO license before redistributing.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

HPO_FILES = ("hp.obo", "phenotype.hpoa", "genes_to_disease.txt")
RELEASE_URL = "https://github.com/obophenotype/human-phenotype-ontology/releases/{path}/{name}"
PHENOPACKETS = "all_phenopackets.zip"
PHENOPACKET_URL = "https://github.com/monarch-initiative/phenopacket-store/releases/{path}/all_phenopackets.zip"


def _url(name: str, release: str) -> str:
    path = "latest/download" if release == "latest" else f"download/{release}"
    return RELEASE_URL.format(path=path, name=name)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hpoa_version(path: Path) -> str:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.startswith("#version:"):
                return line.split(":", 1)[1].strip()
            if not line.startswith("#"):
                break
    return "unknown"


def _download(url: str, target: Path, timeout: int) -> None:
    tmp = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as r, tmp.open("wb") as out:
        while chunk := r.read(1 << 20):
            out.write(chunk)
    tmp.replace(target)


def fetch(data_dir: Path, release: str = "latest", phenopackets: str | None = "latest", timeout: int = 300) -> dict:
    """Download HPO files (and phenopacket-store) into data_dir and write MANIFEST.json."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in HPO_FILES:
        _download(_url(name, release), data_dir / name, timeout)
    if phenopackets:
        path = "latest/download" if phenopackets == "latest" else f"download/{phenopackets}"
        _download(PHENOPACKET_URL.format(path=path), data_dir / PHENOPACKETS, timeout)
    return write_manifest(data_dir, release)


def write_manifest(data_dir: Path, release: str = "local") -> dict:
    manifest = {
        "release": release,
        "hpoa_version": hpoa_version(data_dir / "phenotype.hpoa"),
        "sha256": {n: sha256(data_dir / n) for n in (*HPO_FILES, PHENOPACKETS) if (data_dir / n).exists()},
    }
    (data_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    return manifest
