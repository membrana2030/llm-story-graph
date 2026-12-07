import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from helpers import ScriptedExtractor, end, ent, extraction, rel

from storygraph.cli import build, main
from storygraph.evaluate import evaluate
from storygraph.export import to_cypher, to_html
from storygraph.extract import CacheMiss, ClaudeExtractor, ExtractionRefused

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
STORY = (EXAMPLES / "lighthouse.txt").read_text(encoding="utf-8")
GOLD = json.loads((EXAMPLES / "lighthouse.gold.json").read_text(encoding="utf-8"))

# A hand-written "ideal model" for the example story: what a perfect extraction looks like.
PERFECT = [
    extraction(
        [ent("mira", "Mira Halloway"), ent("tobias", "Tobias Reed"), ent("harrow", "Harrow", "place"),
         ent("lighthouse", "Harrow lighthouse", "place"), ent("logbook", "leather logbook", "object")],
        [rel("mira", "lives_in", "harrow", "started keeping the Harrow lighthouse"),
         rel("mira", "works_at", "lighthouse", "started keeping the Harrow lighthouse with her uncle"),
         rel("tobias", "works_at", "lighthouse", "Tobias had kept the light for thirty years"),
         rel("tobias", "family_of", "mira", "with her uncle, Tobias Reed", "uncle"),
         rel("tobias", "owns", "logbook", "a leather logbook that nobody else was allowed to touch"),
         rel("lighthouse", "located_in", "harrow", "the lighthouse stood on the rocks above its harbour")]),
    extraction(
        [ent("jonah", "Jonah"), ent("port_sable", "Port Sable", "place"),
         ent("calder", "Calder Shipping Company", "organization"), ent("elias", "Elias Varga"), ent("mira", "Mira")],
        [rel("jonah", "family_of", "mira", "Mira's older brother, Jonah", "brother"),
         rel("jonah", "lives_in", "port_sable", "He lived in Port Sable"),
         rel("jonah", "works_for", "calder", "worked as a clerk for the Calder Shipping Company"),
         rel("jonah", "colleague_of", "elias", "a navigator he knew from the company")]),
    extraction([ent("elias", "Elias"), ent("mira", "Mira")],
               [rel("mira", "friend_of", "elias", "Mira and Elias were friends")]),
    extraction(
        [ent("tobias", "Tobias"), ent("mira", "Mira"), ent("logbook", "leather logbook", "object"),
         ent("port_sable", "Port Sable", "place")],
        [rel("mira", "owns", "logbook", "Tobias handed the leather logbook to Mira"),
         rel("tobias", "lives_in", "port_sable", "he moved to Port Sable to live with his sister")],
        [end("tobias", "owns", "logbook", "Tobias handed the leather logbook to Mira"),
         end("tobias", "works_at", "lighthouse", "he could not climb to the lamp again")]),
    extraction(
        [ent("jonah", "Jonah"), ent("henrietta", "Henrietta Calder"), ent("harrow", "Harrow", "place")],
        [rel("henrietta", "owns", "calder", "the owner, Henrietta Calder"),
         rel("jonah", "lives_in", "harrow", "took a room above the harbour inn in Harrow")],
        [end("jonah", "works_for", "calder", "he had quit the Calder Shipping Company"),
         end("jonah", "lives_in", "port_sable", "Jonah came home for the first time in six years")]),
    extraction([ent("elias", "Elias")],
               [rel("elias", "works_at", "lighthouse", "He signed on as the second keeper of the Harrow lighthouse")]),
]


def perfect_graph():
    return build(STORY, ScriptedExtractor(PERFECT), max_chars=0)


def test_perfect_extraction_scores_full_marks():
    graph = perfect_graph()
    assert graph.rejections == []
    result = evaluate(graph, GOLD)
    assert (result["entities"].f1, result["relations"].f1) == (1.0, 1.0)
    assert result["start_correct"] == "16/16" and result["end_correct"] == "4/4"
    assert result["wrongly_ended"] == 0


def test_each_call_sees_the_graph_so_far():
    extractor = ScriptedExtractor(PERFECT)
    build(STORY, extractor, max_chars=0)
    assert extractor.calls[0]["known"] == [] and extractor.calls[0]["active"] == []
    later = extractor.calls[4]
    assert {"source": "jonah", "relation": "works_for", "target": "calder"} in later["active"]
    assert {"source": "tobias", "relation": "owns", "target": "logbook"} not in later["active"]


def test_eval_penalizes_missing_extra_and_mistimed_facts():
    script = [extraction(e.entities, e.relations, e.ended) for e in PERFECT]
    script[4] = extraction(PERFECT[4].entities, PERFECT[4].relations[:1])          # no move, no ends
    script[5] = extraction(
        [ent("elias", "Elias"), ent("henrietta", "Henrietta")],
        [rel("elias", "knows", "henrietta", "watched the lights of the Calder ships")])  # not in gold
    result = evaluate(build(STORY, ScriptedExtractor(script), max_chars=0), GOLD)
    assert result["relations"].fn == 2 and result["relations"].fp == 1
    assert result["end_correct"] == "2/4"
    assert "Jonah lives_in Harrow" in result["missed"]


def test_exports():
    graph = perfect_graph()
    cypher = to_cypher(graph)
    assert 'MERGE (n:Entity:Character {id: "mira"})' in cypher
    assert "[x:OWNS {valid_from: 0}]" in cypher and "valid_to: 3" in cypher
    html = to_html(graph, "Lighthouse")
    assert "<title>Lighthouse</title>" in html and '"Harrow lighthouse"' in html
    assert "</script>" not in html.split("const DATA = ")[1].split(";\n")[0]


# ---------------------------------------------------------------- the API client and its cache
def fake_response(parsed, stop_reason="end_turn"):
    return SimpleNamespace(parsed_output=parsed, stop_reason=stop_reason, stop_details=None,
                           usage=SimpleNamespace(input_tokens=100, output_tokens=50))


class FakeClient:
    def __init__(self, responses):
        self.responses, self.requests = list(responses), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._parse))

    def _parse(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


def test_responses_are_cached_and_replayed(tmp_path):
    client = FakeClient([fake_response(p) for p in PERFECT])
    live = ClaudeExtractor(cache_dir=tmp_path, client=client)
    build(STORY, live, max_chars=0)
    assert live.usage.calls == 6 and len(list(tmp_path.glob("*.json"))) == 6
    request = client.requests[0]
    assert request["model"] == "claude-opus-5-5" and request["output_format"].__name__ == "Extraction"
    assert request["fallbacks"] == "default"

    replay = ClaudeExtractor(cache_dir=tmp_path, replay=True, client=FakeClient([]))
    graph = build(STORY, replay, max_chars=0)
    assert replay.usage.cached == 6 and evaluate(graph, GOLD)["relations"].f1 == 1.0


def test_replay_without_cache_fails_fast(tmp_path):
    with pytest.raises(CacheMiss):
        build(STORY, ClaudeExtractor(cache_dir=tmp_path, replay=True, client=FakeClient([])), max_chars=0)


def test_refusal_is_reported(tmp_path):
    extractor = ClaudeExtractor(cache_dir=tmp_path, client=FakeClient([fake_response(None, "refusal")]))
    with pytest.raises(ExtractionRefused):
        build(STORY, extractor, max_chars=0)
    assert list(tmp_path.glob("*.json")) == []   # nothing cached for a failed call


def test_cli_replay_writes_outputs(tmp_path):
    cache = tmp_path / "cache"
    build(STORY, ClaudeExtractor(cache_dir=cache, client=FakeClient([fake_response(p) for p in PERFECT])), 0)
    out = tmp_path / "out"
    code = main(["build", str(EXAMPLES / "lighthouse.txt"), "--out", str(out), "--cache", str(cache),
                 "--replay", "--max-chars", "0", "--gold", str(EXAMPLES / "lighthouse.gold.json")])
    assert code == 0
    assert {p.name for p in out.iterdir()} >= {"graph.json", "graph.cypher", "graph.html", "eval.md"}
    assert "| Relations | 1.00 | 1.00 | 1.00 |" in (out / "eval.md").read_text()
