"""Minimal reader for the HPO ontology (hp.obo): names, synonyms and is_a ancestors."""

from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

_SYN = re.compile(r'^synonym: "(.+?)"')


class Ontology:
    def __init__(self, names: dict[str, str], parents: dict[str, set[str]], synonyms: dict[str, list[str]],
                 alt_ids: dict[str, str] | None = None):
        self.names = names
        self.parents = parents
        self.synonyms = synonyms
        self.alt_ids = alt_ids or {}
        self._index: dict[str, str] = {}
        for tid, name in names.items():
            self._index.setdefault(name.casefold(), tid)
            for s in synonyms.get(tid, []):
                self._index.setdefault(s.casefold(), tid)
        self.ancestors = lru_cache(maxsize=None)(self._ancestors)

    @classmethod
    def load(cls, path: Path) -> "Ontology":
        names: dict[str, str] = {}
        parents: dict[str, set[str]] = defaultdict(set)
        synonyms: dict[str, list[str]] = defaultdict(list)
        alt_ids: dict[str, str] = {}
        cur, obsolete, in_term = None, False, False
        with path.open(encoding="utf-8") as f:
            for raw in f:
                line = raw.rstrip("\n")
                if line.startswith("["):
                    if cur and obsolete:
                        names.pop(cur, None)
                    in_term, cur, obsolete = line == "[Term]", None, False
                    continue
                if not in_term:
                    continue
                if line.startswith("id: "):
                    cur = line[4:].strip()
                elif cur is None:
                    continue
                elif line.startswith("name: "):
                    names[cur] = line[6:].strip()
                elif line.startswith("is_a: "):
                    parents[cur].add(line[6:].split("!")[0].strip())
                elif line.startswith("alt_id: "):
                    alt_ids[line[8:].strip()] = cur
                elif line.startswith("is_obsolete: true"):
                    obsolete = True
                elif m := _SYN.match(line):
                    synonyms[cur].append(m.group(1))
        if cur and obsolete:
            names.pop(cur, None)
        return cls(names, dict(parents), dict(synonyms), alt_ids)

    def canonical(self, term: str) -> str:
        return self.alt_ids.get(term, term)

    def _ancestors(self, term: str) -> frozenset[str]:
        """The term itself plus every is_a ancestor."""
        seen, stack = {term}, [term]
        while stack:
            for p in self.parents.get(stack.pop(), ()):
                if p not in seen:
                    seen.add(p)
                    stack.append(p)
        return frozenset(seen)

    def label(self, term: str) -> str:
        return self.names.get(self.canonical(term), term)

    def lookup(self, query: str, limit: int = 5) -> list[dict]:
        """Find HPO terms by ID, exact name/synonym, then substring."""
        q = query.strip()
        if q.upper().startswith("HP:"):
            t = self.canonical(q.upper())
            return [{"id": t, "name": self.names[t]}] if t in self.names else []
        ql = q.casefold()
        exact = self._index.get(ql)
        hits = [tid for key, tid in self._index.items() if ql in key]
        ordered = ([exact] if exact else []) + sorted(hits, key=lambda t: len(self.names.get(t, "")))
        out, seen = [], set()
        for tid in ordered:
            if tid not in seen:
                seen.add(tid)
                out.append({"id": tid, "name": self.names[tid]})
            if len(out) >= limit:
                break
        return out
