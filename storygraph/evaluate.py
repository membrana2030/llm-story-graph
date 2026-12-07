"""Score a built graph against a hand-labeled gold file.

Entities and relations are matched by name (gold names and aliases), so the score does not depend
on which ids the model chose. Gold items marked optional are neither required nor penalized:
they are facts a careful reader might or might not extract.
"""
from dataclasses import dataclass

from .graph import StoryGraph, name_key, relation_key


@dataclass
class Score:
    tp: int
    fp: int
    fn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def evaluate(graph: StoryGraph, gold: dict) -> dict:
    # gold name -> canonical gold name
    gold_names = {}
    for e in gold["entities"]:
        for n in [e["name"], *e.get("aliases", [])]:
            gold_names[name_key(n)] = e["name"]
    optional_names = {name_key(n) for n in gold.get("optional_entities", [])}

    # predicted entity id -> gold name (or None)
    mapped: dict[str, str | None] = {}
    optional_ids = set()
    for e in graph.entities.values():
        keys = [name_key(n) for n in [e.name, *e.aliases]]
        mapped[e.id] = next((gold_names[k] for k in keys if k in gold_names), None)
        if mapped[e.id] is None and any(k in optional_names for k in keys):
            optional_ids.add(e.id)

    found = {g for g in mapped.values() if g}
    entity_fp = sum(1 for i, g in mapped.items() if g is None and i not in optional_ids)
    entities = Score(len(found), entity_fp, len(gold["entities"]) - len(found))

    def gold_key(r: dict) -> tuple:
        return relation_key(r["source"], r["relation"], r["target"])

    gold_rel = {gold_key(r): r for r in gold["relations"]}
    optional_rel = {gold_key(r) for r in gold.get("optional_relations", [])}

    predicted: dict[tuple, list] = {}
    for r in graph.relations:
        s, t = mapped.get(r.source), mapped.get(r.target)
        if r.source in optional_ids or r.target in optional_ids:
            continue
        key = relation_key(s or f"?{r.source}", r.relation, t or f"?{r.target}")
        predicted.setdefault(key, []).append(r)

    tp = sum(1 for k in predicted if k in gold_rel)
    fp = sum(1 for k in predicted if k not in gold_rel and k not in optional_rel)
    relations = Score(tp, fp, len(gold_rel) - tp)

    # Timing: does the graph start and stop each gold fact at the right passage?
    start_ok = end_ok = ends_total = wrongly_ended = 0
    for key, g in gold_rel.items():
        preds = predicted.get(key, [])
        if not preds:
            continue
        first = min(preds, key=lambda r: r.valid_from)
        start_ok += first.valid_from == g["from"]
        last = max(preds, key=lambda r: r.valid_from)
        if g.get("to") is not None:
            ends_total += 1
            end_ok += last.valid_to == g["to"]
        elif last.valid_to is not None:
            wrongly_ended += 1

    return {
        "entities": entities,
        "relations": relations,
        "start_correct": f"{start_ok}/{tp}",
        "end_correct": f"{end_ok}/{ends_total}",
        "wrongly_ended": wrongly_ended,
        "rejected_proposals": len(graph.rejections),
        "missed": sorted(" ".join(k) for k in gold_rel if k not in predicted),
        "extra": sorted(" ".join(k) for k in predicted if k not in gold_rel and k not in optional_rel),
    }


def format_report(result: dict) -> str:
    lines = ["| | Precision | Recall | F1 |", "|---|---|---|---|"]
    for name in ("entities", "relations"):
        s: Score = result[name]
        lines.append(f"| {name.capitalize()} | {s.precision:.2f} | {s.recall:.2f} | {s.f1:.2f} |")
    lines += [
        "",
        f"- Relations starting at the right passage: {result['start_correct']}",
        f"- Ended relations ending at the right passage: {result['end_correct']}",
        f"- Relations ended that should still hold: {result['wrongly_ended']}",
        f"- Proposals rejected by validation: {result['rejected_proposals']}",
    ]
    if result["missed"]:
        lines.append(f"- Missed: {', '.join(result['missed'])}")
    if result["extra"]:
        lines.append(f"- Not in gold: {', '.join(result['extra'])}")
    return "\n".join(lines)
