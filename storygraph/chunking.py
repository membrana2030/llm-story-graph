import re


def split_passages(text: str, max_chars: int = 1500) -> list[str]:
    """Split on blank lines, then pack paragraphs into passages of at most `max_chars`.
    A single paragraph longer than the limit becomes its own passage (never cut mid-sentence).
    max_chars <= 0 gives one passage per paragraph."""
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text) if p.strip()]
    if max_chars <= 0:
        return paragraphs
    passages: list[str] = []
    current = ""
    for p in paragraphs:
        if current and len(current) + 1 + len(p) > max_chars:
            passages.append(current)
            current = p
        else:
            current = f"{current}\n{p}" if current else p
    if current:
        passages.append(current)
    return passages
