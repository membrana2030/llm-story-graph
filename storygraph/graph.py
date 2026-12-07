"""The evolving graph: merges per-passage extractions, resolves entities, tracks when facts hold.

The model proposes; this module decides. Every proposed fact is checked before it is stored:
- endpoints must be known entities (after resolving ids and aliases),
- the evidence must be a verbatim quote from the passage (no quote, no fact),
- a relation can only be ended if it is currently active.
Rejected proposals are kept with a reason, so extraction quality can be inspected.
"""
import re
import unicodedata
from dataclasses import asdict, dataclass, field

from .schema import SYMMETRIC, Extraction


def normalize(text: str) -> str:
    """Case-, accent-, quote- and whitespace-insensitive form used for matching."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return " ".join(text.lower().split())


def name_key(name: str) -> str:
    key = re.sub(r"^(the|a|an)\s+", "", normalize(name))
    return re.sub(r"[^\w\s]", "", key).strip()


@dataclass
class Entity:
    id: str
    name: str
    type: str
    aliases: set[str] = field(default_factory=set)
    first_seen: int = 0


@dataclass
class Relation:
    source: str
    relation: str
    target: str
    detail: str
    valid_from: int
    valid_to: int | None = None      # passage index where it stopped holding (exclusive)
    evidence: list[tuple[int, str]] = field(default_factory=list)
    end_evidence: str | None = None

    @property
    def key(self) -> tuple[str, str, str]:
        return relation_key(self.source, self.relation, self.target)

    def active_at(self, step: int) -> bool:
        return self.valid_from <= step and (self.valid_to is None or step < self.valid_to)


@dataclass
class Rejection:
    step: int
    kind: str
    item: dict
    reason: str


def relation_key(source: str, relation: str, target: str) -> tuple[str, str, str]:
    if relation in SYMMETRIC and target < source:
        source, target = target, source
    return source, relation, target


class StoryGraph:
    def __init__(self) -> None:
        self.entities: dict[str, Entity] = {}
        self.relations: list[Relation] = []
        self.rejections: list[Rejection] = []
        self.passages: list[str] = []
        self._alias_index: dict[str, str] = {}   # name_key -> entity id

    # ------------------------------------------------------------ context for the next prompt
    def known_entities(self) -> list[dict]:
        return [{"id": e.id, "name": e.name, "type": e.type, "aliases": sorted(e.aliases)}
                for e in self.entities.values()]

    def active_relations(self) -> list[dict]:
        step = len(self.passages)
        return [{"source": r.source, "relation": r.relation, "target": r.target}
                for r in self.relations if r.active_at(step)]

    # ------------------------------------------------------------ merging
    def add_passage(self, passage: str, extraction: Extraction) -> int:
        """Merge one passage's extraction. Returns the passage index."""
        step = len(self.passages)
        self.passages.append(passage)
        ids = self._merge_entities(step, extraction)
        self._merge_relations(step, passage, extraction, ids)
        self._end_relations(step, passage, extraction, ids)
        return step

    def _merge_entities(self, step: int, extraction: Extraction) -> dict[str, str]:
        """Returns a mapping from ids used by the model to canonical entity ids."""
        ids: dict[str, str] = {}
        for e in extraction.entities:
            names = [e.name, *e.aliases]
            canonical = e.id if e.id in self.entities else None
            if canonical is None:
                # The model introduced a new id for something already known under another name.
                canonical = next((self._alias_index[k] for n in names if (k := name_key(n)) in self._alias_index), None)
            if canonical is None:
                canonical = self._partial_name_match(names, e.type)
            if canonical is None:
                canonical = e.id
                self.entities[canonical] = Entity(canonical, e.name, e.type, first_seen=step)
            entity = self.entities[canonical]
            if len(e.name) > len(entity.name) and name_key(e.name) != name_key(entity.name):
                entity.aliases.add(entity.name)
                entity.name = e.name  # keep the most complete name ("Jonah" -> "Jonah Halloway")
            for n in names:
                if name_key(n) != name_key(entity.name):
                    entity.aliases.add(n)
                self._alias_index.setdefault(name_key(n), canonical)
            ids[e.id] = canonical
        return ids

    def _partial_name_match(self, names: list[str], type_: str) -> str | None:
        """"Tobias Reed" -> known "Tobias": one name's words are a subset of the other's.
        Only for characters (people are referred to by part of their name; places and
        organizations are not: "Harrow" and "Harrow lighthouse" are different things), and only
        if exactly one known character qualifies."""
        if type_ != "character":
            return None
        new = [set(name_key(n).split()) for n in names]
        candidates = set()
        for entity in self.entities.values():
            if entity.type != type_:
                continue
            known = [set(name_key(n).split()) for n in [entity.name, *entity.aliases]]
            if any(a and b and (a <= b or b <= a) for a in new for b in known):
                candidates.add(entity.id)
        return candidates.pop() if len(candidates) == 1 else None

    def _resolve(self, ref: str, ids: dict[str, str]) -> str | None:
        if ref in ids:
            return ids[ref]
        if ref in self.entities:
            return ref
        return self._alias_index.get(name_key(ref))

    def _merge_relations(self, step: int, passage: str, extraction: Extraction, ids: dict[str, str]) -> None:
        text = normalize(passage)
        for r in extraction.relations:
            source, target = self._resolve(r.source, ids), self._resolve(r.target, ids)
            if source is None or target is None:
                self._reject(step, "relation", r.model_dump(), "unknown entity")
                continue
            if source == target:
                self._reject(step, "relation", r.model_dump(), "self-relation")
                continue
            if not _quoted(r.evidence, text):
                self._reject(step, "relation", r.model_dump(), "evidence is not a quote from the passage")
                continue
            key = relation_key(source, r.relation, target)
            current = next((x for x in self.relations if x.key == key and x.active_at(step)), None)
            if current:
                current.evidence.append((step, r.evidence))
            else:
                s, _, t = key
                self.relations.append(Relation(s, r.relation, t, r.detail, step, evidence=[(step, r.evidence)]))

    def _end_relations(self, step: int, passage: str, extraction: Extraction, ids: dict[str, str]) -> None:
        text = normalize(passage)
        for r in extraction.ended:
            source, target = self._resolve(r.source, ids), self._resolve(r.target, ids)
            key = relation_key(source or "", r.relation, target or "")
            current = next((x for x in self.relations if x.key == key and x.active_at(step)), None)
            if current is None:
                self._reject(step, "ended", r.model_dump(), "no such active relation")
            elif current.valid_from == step:
                self._reject(step, "ended", r.model_dump(), "relation was asserted in the same passage")
            elif not _quoted(r.evidence, text):
                self._reject(step, "ended", r.model_dump(), "evidence is not a quote from the passage")
            else:
                current.valid_to = step
                current.end_evidence = r.evidence

    def _reject(self, step: int, kind: str, item: dict, reason: str) -> None:
        self.rejections.append(Rejection(step, kind, item, reason))

    # ------------------------------------------------------------ views
    def snapshot(self, step: int) -> dict:
        """The graph as it stood after passage `step`."""
        return {
            "step": step,
            "entities": [e.id for e in self.entities.values() if e.first_seen <= step],
            "relations": [list(r.key) for r in self.relations if r.active_at(step)],
        }

    def to_dict(self) -> dict:
        return {
            "passages": self.passages,
            "entities": [{**asdict(e), "aliases": sorted(e.aliases)} for e in self.entities.values()],
            "relations": [{**asdict(r), "evidence": [list(x) for x in r.evidence]} for r in self.relations],
            "rejections": [asdict(x) for x in self.rejections],
            "snapshots": [self.snapshot(i) for i in range(len(self.passages))],
        }


def _quoted(evidence: str, normalized_passage: str) -> bool:
    quote = normalize(evidence).strip(" .\"'")
    return len(quote) >= 8 and quote in normalized_passage
