"""What the model is asked to return for each passage (validated with structured outputs)."""
from typing import Literal

from pydantic import BaseModel, Field

EntityType = Literal["character", "place", "organization", "object"]

# A closed vocabulary keeps relations comparable across passages and against the gold set.
Predicate = Literal[
    "lives_in", "works_at", "works_for", "located_in", "owns",
    "family_of", "friend_of", "colleague_of", "knows", "visits",
]
SYMMETRIC: frozenset[str] = frozenset({"family_of", "friend_of", "colleague_of", "knows"})


class ExtractedEntity(BaseModel):
    id: str = Field(description="Existing id from the known-entity list, or a new snake_case id")
    name: str = Field(description="Most complete name used so far")
    type: EntityType
    aliases: list[str] = Field(description="Other names used for this entity in the passage")


class ExtractedRelation(BaseModel):
    source: str = Field(description="Entity id")
    relation: Predicate
    target: str = Field(description="Entity id")
    detail: str = Field(description="Short qualifier, e.g. 'uncle' for family_of; empty if none")
    evidence: str = Field(description="Verbatim quote from the passage that states this fact")


class EndedRelation(BaseModel):
    source: str
    relation: Predicate
    target: str
    evidence: str = Field(description="Verbatim quote from the passage showing the fact stopped being true")


class Extraction(BaseModel):
    entities: list[ExtractedEntity]
    relations: list[ExtractedRelation]
    ended: list[EndedRelation] = Field(description="Previously active relations that this passage ends")
