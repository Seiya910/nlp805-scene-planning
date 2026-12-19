import argparse
from collections import Counter
import json
from pathlib import Path

from .cases import paraphrase_cases, template_cases
from .extraction import parse_cases, summarize
from .layouts import order_checks, paired_example, propagation


# 只统计提示词里的表达 / this inventory does not score images.
def direction_counts(path):
    phrases = {
        "left of": "horizontal", "right of": "horizontal",
        "on the top of": "vertical", "on the bottom of": "vertical",
        "above": "vertical", "below": "vertical", "under": "vertical",
        "near": "unsigned", "next to": "unsigned", "beside": "unsigned",
        "on side of": "unsigned", "on the side of": "unsigned",
    }
    counts = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            text = f" {line.strip().lower()} "
            types = {kind for phrase, kind in phrases.items() if f" {phrase} " in text}
            if len(types) == 1:
                counts[types.pop()] += 1
            else:
                counts["mixed" if types else "other"] += 1
    return dict(counts)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--parser", metavar="◇", help="local dependency parser or installed package")
    cli.add_argument("--prompts", metavar="◆", type=Path, help="optional file with one prompt per line")
    args = cli.parse_args()

    report = {}
    if args.parser:
        import spacy

        parser = spacy.load(args.parser, disable=["ner"])
        if not parser.has_pipe("parser"):
            cli.error("◇ must include a dependency parser")
        templates = parse_cases(parser, list(template_cases()))
        report["templates"] = summarize(templates)
        report["paraphrases"] = summarize(parse_cases(parser, list(paraphrase_cases())))
        report["propagation"] = propagation(templates)
        report["example"] = paired_example(templates)
    report["order"] = order_checks()
    if args.prompts:
        report["directions"] = direction_counts(args.prompts)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
