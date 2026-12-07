import json

SYSTEM_PROMPT = """\
You build a knowledge graph of a story, one passage at a time. You receive the entities and the \
active relations found in earlier passages, and the next passage. Return only what this passage \
adds or changes.

Entities
- Named characters, places, organizations, and objects that matter to the plot. Skip unnamed \
people ("the doctor", "his sister") and incidental scenery.
- If an entity is already known, reuse its id exactly, even if the passage calls it something \
else ("the old keeper" for a known character). Put the new form in aliases.
- New ids are short snake_case forms of the name, e.g. "mira_halloway", "port_sable".
- List every entity you use in a relation, including known ones.

Relations
- Use only the predicates in the schema. lives_in and works_at take a place; works_for takes an \
organization; located_in links two places; owns links an owner to an object or organization; \
family_of, friend_of, colleague_of and knows are symmetric.
- Assert a relation only if this passage states it or makes it plain. Do not guess.
- evidence must be copied word for word from this passage: one sentence or clause, no ellipses, \
no paraphrase. A relation without a verbatim quote is discarded.

Ended relations
- When the passage shows that an active relation stopped being true (someone moves away, quits, \
gives something away), list it under ended with the quote that shows it, and add the new \
relation that replaces it if there is one.
- Only end relations from the active list you were given."""


def render_user_message(passage: str, known_entities: list[dict], active_relations: list[dict]) -> str:
    # Sorted, compact JSON keeps the message byte-stable for the response cache.
    entities = json.dumps(sorted(known_entities, key=lambda e: e["id"]), ensure_ascii=False)
    relations = json.dumps(sorted(active_relations, key=lambda r: (r["source"], r["relation"], r["target"])),
                           ensure_ascii=False)
    return (
        f"<known_entities>\n{entities}\n</known_entities>\n\n"
        f"<active_relations>\n{relations}\n</active_relations>\n\n"
        f"<passage>\n{passage}\n</passage>"
    )
