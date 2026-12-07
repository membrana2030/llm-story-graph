from storygraph.schema import EndedRelation, ExtractedEntity, ExtractedRelation, Extraction


def ent(id, name, type="character", aliases=()):
    return ExtractedEntity(id=id, name=name, type=type, aliases=list(aliases))


def rel(source, relation, target, evidence, detail=""):
    return ExtractedRelation(source=source, relation=relation, target=target, detail=detail, evidence=evidence)


def end(source, relation, target, evidence):
    return EndedRelation(source=source, relation=relation, target=target, evidence=evidence)


def extraction(entities=(), relations=(), ended=()):
    return Extraction(entities=list(entities), relations=list(relations), ended=list(ended))


class ScriptedExtractor:
    """Returns pre-written extractions in order and records what context it was given."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def extract(self, passage, known_entities, active_relations):
        self.calls.append({"passage": passage, "known": known_entities, "active": active_relations})
        return self.script[len(self.calls) - 1]
