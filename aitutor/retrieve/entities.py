"""Entities, dates and a timeline index for history corpora, plus question routing."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol

import networkx as nx

from ..types import Chunk, Passage
from .centrality import boost_with_centrality

if TYPE_CHECKING:
    from ..llm import LLMClient

_BC = r"(?:B\.\s?C\.(?:\s?E\.)?|BCE|BC)"
_AD = r"(?:A\.\s?D\.|AD|C\.\s?E\.|CE)"
_COUNT_NOUNS = r"(?:men|soldiers|troops|ships|horses|miles|pounds|talents|people|years|days|feet)"
_YEAR_RE = re.compile(
    rf"(?P<r1>\d{{1,4}})\s*(?:–|—|-|to)\s*(?P<r2>\d{{1,4}})\s*{_BC}(?![A-Za-z])"
    rf"|\b{_AD}\s*(?P<ad>\d{{1,4}})\b"
    rf"|\b(?P<num>\d{{1,4}})\s*(?P<era>{_BC}|{_AD})(?![A-Za-z])"
    rf"|\b(?:in|by|from|until|till|after|before|since|about|around|circa|c\.|year)\s+(?P<bare>\d{{3,4}})\b"
    rf"(?!\s*(?:{_BC}|{_AD}|–|—|-|,\d|\.\d|%|{_COUNT_NOUNS}\b))"
)


def extract_years(text: str) -> list[int]:
    """Years in order of first appearance; BC years are negative ("27 BC" -> -27)."""
    years: list[int] = []
    for m in _YEAR_RE.finditer(text):
        if m.group("r1"):
            found = [-int(m.group("r1")), -int(m.group("r2"))]
        elif m.group("ad"):
            found = [int(m.group("ad"))]
        elif m.group("num"):
            n = int(m.group("num"))
            found = [-n if re.match(_BC, m.group("era")) else n]
        else:
            found = [int(m.group("bare"))]
        years.extend(y for y in found if y != 0 and y not in years)
    return years


_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“(])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(text) if s.strip()]


ROMAN_ALIASES: dict[str, str] = {
    "Octavian": "Augustus", "Octavius": "Augustus", "Gaius Octavius": "Augustus",
    "Caesar Augustus": "Augustus", "Imperator Caesar Augustus": "Augustus",
    "Gaius Julius Caesar": "Julius Caesar",
    "Constantine the Great": "Constantine", "Constantine I": "Constantine",
    "Marcus Aurelius Antoninus": "Marcus Aurelius",
    "Odovacar": "Odoacer", "Odovacer": "Odoacer",
    "Trajanus": "Trajan", "Hadrianus": "Hadrian",
}

_STOP_CAPS = frozenset(
    "The A An In On At By For From To Of And But Or As After Before During When While Although Though "
    "He She It They His Her Its Their This That These Those There Here Under Upon With Without Within "
    "Yet So Then Thus Hence However Meanwhile Chapter Volume Book Part Vol I We You Our".split()
)
_TITLES = frozenset("Emperor Empress King Queen General Consul Pope Bishop Saint St Prince Princess Tribune".split())
_POLITY_HEADS = frozenset("Empire Republic Kingdom Khanate Caliphate Senate".split())
_PLACE_HEADS = frozenset("Wall Sea River Mount Island Province City Gate Forum Strait Lake Mountains".split())
_EVENT_WORDS = frozenset("Battle War Wars Siege Sack Fall Council Edict Treaty Revolt Crisis Peace".split())
_PERSON_CUES = re.compile(r"^\W*(?:the\s+)?(?:\w+\s+)?(?:emperor|empress|king|queen|general|consul|bishop|pope|usurper|son|daughter|wife|brother)\b", re.I)
_TOKEN = r"(?:[A-Z][a-z][\w'’-]*|[A-Z]\.)"
_SPAN_RE = re.compile(rf"{_TOKEN}(?:\s+(?:(?:of|the|de|von)\s+)*(?:{_TOKEN}|[IVX]+\b))*")


@dataclass
class Entity:
    name: str
    kind: str
    chunk_ids: list[str] = field(default_factory=list)
    years: list[int] = field(default_factory=list)


def _clean_span(span: str) -> str:
    words = span.split()
    while words and (words[0] in _STOP_CAPS or words[0] in ("of", "the")):
        words = words[1:]
    while words and words[-1] in ("of", "the", "de", "von"):
        words = words[:-1]
    name = " ".join(words)
    return re.sub(r"['’]s$", "", name)


def _guess_kind(name: str, before: str, after: str) -> str:
    words = name.split()
    if words[0] in _EVENT_WORDS or words[-1] in ("War", "Wars"):
        return "event"
    if words[-1] in _POLITY_HEADS:
        return "polity"
    if words[-1] in _PLACE_HEADS:
        return "place"
    if _PERSON_CUES.match(after) or re.search(r"\b(?:emperor|king|general|consul)\s*$", before, re.I):
        return "person"
    if re.match(r"^\s*(?:\w+ed|was born|died|ruled|reigned)\b", after):
        return "person"
    if re.search(r"\b(?:in|at|to|near|of|across|into)\s*$", before):
        return "place"
    return "other"


class _Canon:
    """Alias table plus a literal-match pattern for known names (used on lowercase questions too)."""

    def __init__(self, aliases: dict[str, str], extra_names: list[str] = ()):
        self.map = {k.lower(): v for k, v in aliases.items()}
        surfaces = set(aliases) | set(aliases.values()) | set(extra_names)
        self.surfaces = sorted(surfaces, key=len, reverse=True)
        self.pattern = (
            re.compile(r"\b(" + "|".join(re.escape(s) for s in self.surfaces) + r")\b", re.I) if self.surfaces else None
        )

    def __call__(self, name: str) -> str:
        return self.map.get(name.lower(), name)


def _mentions(sentence: str, canon: _Canon) -> list[tuple[str, str]]:
    """(canonical name, kind guess) for every entity mention in a sentence."""
    found: list[tuple[str, str]] = []
    for m in _SPAN_RE.finditer(sentence):
        words = _clean_span(m.group(0)).split()
        titled = bool(words) and words[0] in _TITLES
        while len(words) > 1 and words[0] in _TITLES:
            words = words[1:]
        name = " ".join(words)
        if len(name) < 3 or name in _STOP_CAPS:
            continue
        kind = "person" if titled else _guess_kind(name, sentence[: m.start()], sentence[m.end():])
        found.append((canon(name), kind))
    if canon.pattern:
        for m in canon.pattern.finditer(sentence):
            name = canon(next(s for s in canon.surfaces if s.lower() == m.group(0).lower()))
            if all(n != name for n, _ in found):
                found.append((name, "other"))
    return found


ENTITY_PROMPT = """Extract the named people, places, polities (states, empires) and events from the passage.
Return only JSON of the form
{"entities": [{"name": "...", "kind": "person|place|polity|event|other", "aliases": ["..."]}]}
Use the most common English name as "name" and list other names the passage uses for the same entity
(for example "Octavian" for Augustus) in "aliases". Include only names that appear in the passage.

Passage:
<<TEXT>>"""


def llm_entity_pass(chunks: list[Chunk], llm: "LLMClient") -> tuple[dict[str, str], dict[str, str]]:
    """Ask a model for entities; returns (alias -> name, name -> kind). Names absent from the chunk are dropped."""
    aliases: dict[str, str] = {}
    kinds: dict[str, str] = {}
    for c in chunks:
        reply = llm.chat([{"role": "user", "content": ENTITY_PROMPT.replace("<<TEXT>>", c.text)}], json_mode=True)
        try:
            items = json.loads(reply.text).get("entities", [])
        except (json.JSONDecodeError, AttributeError):
            continue
        low = c.text.lower()
        for it in items if isinstance(items, list) else []:
            if not isinstance(it, dict) or not isinstance(it.get("name"), str):
                continue
            name, surfaces = it["name"].strip(), [a for a in it.get("aliases") or [] if isinstance(a, str)]
            if not any(s.lower() in low for s in [name, *surfaces]):
                continue
            kinds[name] = str(it.get("kind") or "other")
            aliases.update({a.strip(): name for a in surfaces if a.strip() and a.strip() != name})
    return aliases, kinds


def _scan(chunks: list[Chunk], canon: _Canon) -> tuple[dict[str, dict[str, Any]], list[tuple[int, str, str, frozenset[str]]]]:
    stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"kinds": Counter(), "chunks": [], "years": set()})
    events: list[tuple[int, str, str, frozenset[str]]] = []
    for c in chunks:
        for sent in split_sentences(c.text):
            ments = _mentions(sent, canon)
            years = extract_years(sent)
            for name, kind in ments:
                st = stats[name]
                st["kinds"][kind] += 1
                if c.id not in st["chunks"]:
                    st["chunks"].append(c.id)
                st["years"].update(years)
            names = frozenset(n for n, _ in ments)
            events.extend((y, c.id, sent, names) for y in years)
    return stats, events


def _to_entities(stats: dict[str, dict[str, Any]], kinds: dict[str, str], min_mentions: int) -> list[Entity]:
    out = []
    for name, st in stats.items():
        if len(st["chunks"]) < min_mentions:
            continue
        votes = st["kinds"].copy()
        if len(votes) > 1:
            votes.pop("other", None)
        kind = kinds.get(name) or votes.most_common(1)[0][0]
        out.append(Entity(name, kind, list(st["chunks"]), sorted(st["years"])))
    return sorted(out, key=lambda e: (-len(e.chunk_ids), e.name))


def extract_entities(
    chunks: list[Chunk],
    *,
    llm: "LLMClient | None" = None,
    aliases: dict[str, str] | None = None,
    min_mentions: int = 1,
) -> list[Entity]:
    """Heuristic capitalised spans + years per entity; with ``llm``, model-found aliases and kinds are merged in."""
    table = {**ROMAN_ALIASES, **(aliases or {})}
    kinds: dict[str, str] = {}
    if llm is not None:
        extra, kinds = llm_entity_pass(chunks, llm)
        table.update(extra)
    stats, _ = _scan(chunks, _Canon(table, list(kinds)))
    return _to_entities(stats, kinds, min_mentions)


class EntityIndex:
    """Entity -> chunks lookup and a year-ordered timeline of dated sentences."""

    def __init__(
        self,
        chunks: list[Chunk],
        *,
        llm: "LLMClient | None" = None,
        aliases: dict[str, str] | None = None,
        min_mentions: int = 1,
    ):
        self.chunks_by_id = {c.id: c for c in chunks}
        table = {**ROMAN_ALIASES, **(aliases or {})}
        kinds: dict[str, str] = {}
        if llm is not None:
            extra, kinds = llm_entity_pass(chunks, llm)
            table.update(extra)
        stats, events = _scan(chunks, _Canon(table, list(kinds)))
        self.entities = {e.name: e for e in _to_entities(stats, kinds, min_mentions)}
        self._events = sorted(set(events), key=lambda e: (e[0], e[1], e[2]))
        self._canon = _Canon(table, list(self.entities))

    def canonical(self, name: str) -> str | None:
        name = self._canon(name.strip())
        exact = {n.lower(): n for n in self.entities}
        if name.lower() in exact:
            return exact[name.lower()]
        parts = set(name.lower().split())
        partial = [n for n in self.entities if parts <= set(n.lower().split())]
        return max(partial, key=lambda n: len(self.entities[n].chunk_ids)) if partial else None

    def lookup(self, name: str) -> list[Chunk]:
        key = self.canonical(name)
        return [self.chunks_by_id[i] for i in self.entities[key].chunk_ids] if key else []

    def find_in(self, text: str) -> list[str]:
        """Known entities mentioned in a question, in order of appearance (case-insensitive)."""
        names: list[str] = []
        if self._canon.pattern:
            for m in self._canon.pattern.finditer(text):
                key = self.canonical(m.group(0))
                if key and key not in names:
                    names.append(key)
        return names

    def timeline(self, name: str | None = None) -> list[tuple[int, str, str]]:
        key = self.canonical(name) if name else None
        if name and key is None:
            return []
        return [(y, cid, s) for y, cid, s, names in self._events if key is None or key in names]

    def between(self, start: int, end: int) -> list[tuple[int, str, str]]:
        return [(y, cid, s) for y, cid, s in self.timeline() if start <= y <= end]

    def cooccurrence_graph(self, min_shared: int = 1) -> nx.Graph:
        """Entities as nodes; an edge weighted by the number of chunks two entities share."""
        g = nx.Graph()
        for e in self.entities.values():
            g.add_node(e.name, kind=e.kind, n_chunks=len(e.chunk_ids))
        by_chunk: dict[str, list[str]] = defaultdict(list)
        for e in self.entities.values():
            for cid in e.chunk_ids:
                by_chunk[cid].append(e.name)
        shared: Counter = Counter()
        for names in by_chunk.values():
            for i, a in enumerate(sorted(names)):
                for b in sorted(names)[i + 1:]:
                    shared[(a, b)] += 1
        g.add_weighted_edges_from((a, b, w) for (a, b), w in shared.items() if w >= min_shared)
        return g

    def related(self, name: str, n: int = 5) -> list[tuple[str, int]]:
        key = self.canonical(name)
        g = self.cooccurrence_graph()
        if key is None or key not in g:
            return []
        nbrs = sorted(g[key].items(), key=lambda kv: (-kv[1]["weight"], kv[0]))
        return [(b, int(d["weight"])) for b, d in nbrs[:n]]


def entity_communities(index: EntityIndex, min_size: int = 2) -> list[list[str]]:
    """Groups of entities that co-occur densely (greedy modularity), largest first."""
    g = index.cooccurrence_graph()
    if g.number_of_edges() == 0:
        return []
    comms = nx.community.greedy_modularity_communities(g, weight="weight")
    return [sorted(c) for c in sorted(comms, key=len, reverse=True) if len(c) >= min_size]


COMMUNITY_PROMPT = """You write short study overviews for a history tutor.
Using only the numbered sentences below, write one paragraph (at most 120 words) that explains how
these people, places and events are connected. Cite sentences as [n]. Do not add facts that are not in the sentences.

Entities: <<NAMES>>

Sentences:
<<SENTENCES>>"""


def summarize_community(index: EntityIndex, names: list[str], llm: "LLMClient", max_sentences: int = 12) -> str:
    """GraphRAG-style community summary built from dated sentences that mention the entities."""
    rows: list[tuple[int, str, str]] = []
    seen: set[str] = set()
    for row in sorted(r for n in names for r in index.timeline(n)):
        if row[2] not in seen:
            seen.add(row[2])
            rows.append(row)
    rows = rows[:max_sentences]
    block = "\n".join(f"[{i}] ({y}) {s}" for i, (y, _, s) in enumerate(rows, start=1))
    prompt = COMMUNITY_PROMPT.replace("<<NAMES>>", ", ".join(names)).replace("<<SENTENCES>>", block)
    return llm.chat([{"role": "user", "content": prompt}]).text


_COMPARE = re.compile(r"\b(compare|comparison|differ\w*|difference|versus|vs\.?|contrast|similarit\w*|more .+ than)\b", re.I)
_WHEN = re.compile(r"^\W*(when|in what year|what year|which year|what century|how long|on what date)\b|\bdate of\b", re.I)
_WHO = re.compile(r"^\W*(who|whom|whose)\b|\bwhich (emperor|king|general|consul|person)\b", re.I)
_WHY = re.compile(r"\b(why|what caused|causes? of|reasons?|how did .+ (change|affect|lead)|significance|impact|consequences?|overview|summari[sz]e)\b", re.I)


def route_question(question: str) -> str:
    """Question type: ``compare`` | ``when`` | ``who`` | ``why`` | ``fact``."""
    for qtype, rx in (("compare", _COMPARE), ("when", _WHEN), ("who", _WHO), ("why", _WHY)):
        if rx.search(question):
            return qtype
    return "fact"


class _Searchable(Protocol):
    def search(self, query: str, k: int = 10) -> list[Passage]: ...


class RoutedRetriever:
    """Pick a retrieval strategy per question type; implements the ``Retriever`` protocol."""

    def __init__(
        self,
        base: _Searchable,
        index: EntityIndex,
        *,
        reranker: Any = None,
        centrality: dict[str, float] | None = None,
        fetch_k: int = 30,
        alpha: float = 0.3,
    ):
        self.base, self.index, self.reranker = base, index, reranker
        self.centrality, self.fetch_k, self.alpha = centrality, fetch_k, alpha
        self.last_route = "fact"

    def _with_entity_chunks(self, pool: list[Passage], names: list[str]) -> list[Passage]:
        seen = {p.chunk.id for p in pool}
        floor = min((p.score for p in pool), default=0.0)
        extra = [Passage(c, floor, 0, "entity") for n in names for c in self.index.lookup(n) if c.id not in seen]
        return pool + list({p.chunk.id: p for p in extra}.values())

    def _order(self, query: str, pool: list[Passage], k: int) -> list[Passage]:
        if self.reranker is not None:
            return self.reranker.rerank(query, pool, top_k=k)
        return sorted(pool, key=lambda p: -p.score)[:k]

    def search(self, query: str, k: int = 10) -> list[Passage]:
        qtype = self.last_route = route_question(query)
        names = self.index.find_in(query)
        pool = self.base.search(query, self.fetch_k)
        if qtype == "compare" and len(names) >= 2:
            pool = self._with_entity_chunks(pool, names)
            lanes = []
            for n in names:
                ids = set(self.index.entities[n].chunk_ids)
                members = [p for p in pool if p.chunk.id in ids]
                lanes.append(self._order(query, members, k))
            merged: dict[str, Passage] = {}
            for i in range(k):
                for lane in lanes:
                    if i < len(lane):
                        merged.setdefault(lane[i].chunk.id, lane[i])
            out = list(merged.values())[:k]
        elif qtype in ("who", "when") and names:
            out = self._order(query, self._with_entity_chunks(pool, names), k)
        else:
            out = self._order(query, pool, k)
            if qtype == "why" and self.centrality:
                out = boost_with_centrality(out, self.centrality, self.alpha)
        return [replace(p, rank=r) for r, p in enumerate(out, start=1)]
