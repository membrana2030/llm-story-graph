"""storygraph build STORY.txt --out DIR [--gold GOLD.json] [--replay]"""
import argparse
import json
import logging
import sys
from pathlib import Path

from .chunking import split_passages
from .evaluate import evaluate, format_report
from .export import to_cypher, to_html
from .extract import DEFAULT_MODEL, CacheMiss, ClaudeExtractor, Extractor
from .graph import StoryGraph


def build(text: str, extractor: Extractor, max_chars: int = 1500) -> StoryGraph:
    graph = StoryGraph()
    passages = split_passages(text, max_chars)
    for i, passage in enumerate(passages):
        extraction = extractor.extract(passage, graph.known_entities(), graph.active_relations())
        graph.add_passage(passage, extraction)
        added = sum(1 for r in graph.relations if r.valid_from == i)
        ended = sum(1 for r in graph.relations if r.valid_to == i)
        logging.info("passage %d/%d: %d entities, +%d / -%d relations",
                     i + 1, len(passages), len(graph.entities), added, ended)
    return graph


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="storygraph", description="Build an evolving knowledge graph of a story.")
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="extract a graph from a text file")
    b.add_argument("story", type=Path)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--gold", type=Path, help="gold labels to score against")
    b.add_argument("--model", default=DEFAULT_MODEL)
    b.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    b.add_argument("--max-chars", type=int, default=1500,
                   help="passage size in characters; 0 = one passage per paragraph")
    b.add_argument("--cache", type=Path, help="response cache dir (default: OUT/cache)")
    b.add_argument("--replay", action="store_true", help="use cached responses only; never call the API")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    extractor = ClaudeExtractor(args.model, args.effort, args.cache or args.out / "cache", args.replay)
    try:
        graph = build(args.story.read_text(encoding="utf-8"), extractor, args.max_chars)
    except CacheMiss as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "graph.json").write_text(json.dumps(graph.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / "graph.cypher").write_text(to_cypher(graph), encoding="utf-8")
    (args.out / "graph.html").write_text(to_html(graph, args.story.stem.replace("_", " ").title()), encoding="utf-8")
    u = extractor.usage
    print(f"{len(graph.passages)} passages, {len(graph.entities)} entities, {len(graph.relations)} relations, "
          f"{len(graph.rejections)} rejected proposals")
    print(f"API calls: {u.calls} (cached: {u.cached}), tokens in/out: {u.input_tokens}/{u.output_tokens}")
    print(f"wrote {args.out}/graph.json, graph.cypher, graph.html")

    if args.gold:
        report = format_report(evaluate(graph, json.loads(args.gold.read_text(encoding="utf-8"))))
        (args.out / "eval.md").write_text(report + "\n", encoding="utf-8")
        print("\n" + report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
