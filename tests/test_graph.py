from helpers import end, ent, extraction, rel

from storygraph.chunking import split_passages
from storygraph.graph import StoryGraph, normalize

P0 = "Mira lived in Harrow with her uncle Tobias. Tobias kept the lighthouse."
P1 = "In March Tobias moved to Port Sable. Old Reed never climbed the stairs again."


def base_graph():
    g = StoryGraph()
    g.add_passage(P0, extraction(
        [ent("mira", "Mira"), ent("tobias", "Tobias"), ent("harrow", "Harrow", "place")],
        [rel("mira", "lives_in", "harrow", "Mira lived in Harrow"),
         rel("tobias", "family_of", "mira", "her uncle Tobias", "uncle")],
    ))
    return g


def test_relations_are_stored_with_evidence():
    g = base_graph()
    assert {r.key for r in g.relations} == {("mira", "lives_in", "harrow"), ("mira", "family_of", "tobias")}
    assert g.relations[0].evidence == [(0, "Mira lived in Harrow")]


def test_symmetric_relations_are_not_duplicated():
    g = base_graph()
    g.add_passage("Mira hugged her uncle Tobias at the door.", extraction(
        [], [rel("mira", "family_of", "tobias", "Mira hugged her uncle Tobias")]))
    family = [r for r in g.relations if r.relation == "family_of"]
    assert len(family) == 1 and len(family[0].evidence) == 2


def test_new_id_for_known_alias_is_resolved_to_the_existing_entity():
    g = base_graph()
    g.add_passage(P1, extraction(
        [ent("tobias_reed", "Tobias Reed", aliases=["Old Reed"]), ent("port_sable", "Port Sable", "place")],
        [rel("tobias_reed", "lives_in", "port_sable", "Tobias moved to Port Sable")]))
    assert "tobias_reed" not in g.entities
    t = g.entities["tobias"]
    assert t.name == "Tobias Reed" and {"Tobias", "Old Reed"} <= t.aliases
    assert ("tobias", "lives_in", "port_sable") in {r.key for r in g.relations}


def test_relation_with_invented_evidence_is_rejected():
    g = StoryGraph()
    g.add_passage(P0, extraction(
        [ent("mira", "Mira"), ent("harrow", "Harrow", "place")],
        [rel("mira", "lives_in", "harrow", "Mira had always loved Harrow")]))
    assert g.relations == []
    assert g.rejections[0].reason == "evidence is not a quote from the passage"


def test_evidence_matching_ignores_case_whitespace_and_curly_quotes():
    g = StoryGraph()
    g.add_passage("Mira’s  brother\nJonah lived in Port Sable.", extraction(
        [ent("jonah", "Jonah"), ent("port_sable", "Port Sable", "place")],
        [rel("jonah", "lives_in", "port_sable", "mira's brother jonah lived in port sable.")]))
    assert len(g.relations) == 1


def test_relation_to_unknown_entity_is_rejected():
    g = base_graph()
    g.add_passage(P1, extraction([], [rel("tobias", "lives_in", "port_sable", "Tobias moved to Port Sable")]))
    assert g.rejections[-1].reason == "unknown entity"


def test_ending_a_relation_closes_its_interval_and_a_new_one_can_start():
    g = base_graph()
    left = end("mira", "lives_in", "harrow", "Mira left Harrow")
    g.add_passage("Mira left Harrow for good.", extraction([], [], [left]))
    g.add_passage("Years later Mira came back to live in Harrow.", extraction(
        [], [rel("mira", "lives_in", "harrow", "Mira came back to live in Harrow")]))
    spans = [(r.valid_from, r.valid_to) for r in g.relations if r.relation == "lives_in"]
    assert spans == [(0, 1), (2, None)]
    assert g.snapshot(1)["relations"] == [["mira", "family_of", "tobias"]]
    assert ["mira", "lives_in", "harrow"] in g.snapshot(2)["relations"]


def test_ending_an_inactive_relation_is_rejected():
    g = base_graph()
    left = end("tobias", "works_at", "harrow", "Tobias left")
    g.add_passage("Tobias left the lighthouse.", extraction([], [], [left]))
    assert g.rejections[-1].reason == "no such active relation"


def test_context_for_next_prompt():
    g = base_graph()
    assert [e["id"] for e in g.known_entities()] == ["mira", "tobias", "harrow"]
    assert {"source": "mira", "relation": "lives_in", "target": "harrow"} in g.active_relations()


def test_normalize():
    assert normalize("  “Café”  ") == '"cafe"'


def test_split_passages_packs_paragraphs():
    text = "a" * 10 + "\n\n" + "b" * 10 + "\n \n" + "c" * 30
    assert split_passages(text, 25) == ["a" * 10 + "\n" + "b" * 10, "c" * 30]
    assert split_passages(text, 0) == ["a" * 10, "b" * 10, "c" * 30]


def test_partial_names_merge_only_for_characters_and_only_when_unambiguous():
    g = StoryGraph()
    g.add_passage("Harrow had a lighthouse. The Harrow lighthouse was old. Mira Halloway and Mira Stone met.",
                  extraction([ent("harrow", "Harrow", "place"), ent("lh", "Harrow lighthouse", "place"),
                              ent("mh", "Mira Halloway"), ent("ms", "Mira Stone")]))
    assert {"harrow", "lh"} <= set(g.entities)          # places are not merged by partial name
    g.add_passage("Mira waved.", extraction([ent("mira", "Mira")]))
    assert "mira" in g.entities                          # two candidates: ambiguous, kept separate
