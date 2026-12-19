from collections import Counter

from .cases import INVERSE, SCENES, canonical, head


NEAREST, DEPENDENCY, EXTENDED = "①", "②", "③"
RULES = (NEAREST, DEPENDENCY, EXTENDED)
NOUNS = {head(phrase) for scene in SCENES for phrase in scene}


# 定位关系的主语和目标 / compare how each rule chooses the subject.
def extract(doc, rule):
    relations = set()
    for cue in doc:
        if cue.lower_ not in INVERSE:
            continue
        before = [t for t in doc[cue.sent.start:cue.i] if t.lower_ in NOUNS]
        after = [t for t in doc[cue.i + 1:cue.sent.end] if t.lower_ in NOUNS]
        if not after:
            continue

        subject = None
        if rule == NEAREST:
            subject = before[-1] if before else None
        else:
            if rule == DEPENDENCY:
                verb = next((t for t in cue.ancestors if t.lower_ == "is"), None)
            else:
                verb = next((t for t in cue.ancestors if t.pos_ in ("AUX", "VERB")), None)

            if verb is not None:
                if verb.dep_ == "relcl":
                    subject = verb.head
                else:
                    subject = next(
                        (t for t in verb.children if t.dep_ == "nsubj" and t.lower_ in NOUNS),
                        None,
                    )
                if rule == EXTENDED and not before and verb.i > after[0].i:
                    subject = next((t for t in after if t.i > verb.i), None)

            if rule == EXTENDED and subject is None and before:
                subject = before[-1]

        if subject is not None and subject.lower_ in NOUNS:
            if rule != EXTENDED or subject != after[0]:
                relations.add(canonical(subject.lower_, cue.lower_, after[0].lower_))
    return relations


def parse_cases(parser, cases):
    docs = parser.pipe((case.text for case in cases), batch_size=32)
    return [(case, {rule: extract(doc, rule) for rule in RULES}) for case, doc in zip(cases, docs)]


# 两条都正确才计为匹配 / compare the complete sets after direction normalization.
def summarize(rows):
    report = {}
    for rule in RULES:
        totals, matches, misses = Counter(), Counter(), set()
        tp = possible = empty = 0
        for case, by_rule in rows:
            guess = by_rule[rule]
            totals[case.form] += 1
            matches[case.form] += guess == case.gold
            if guess != case.gold:
                misses.add(case.scene)
            tp += len(guess & case.gold)
            possible += len(guess) + len(case.gold)
            empty += not guess
        scenes = {case.scene for case, _ in rows}
        report[rule] = {
            "matches": sum(matches.values()),
            "prompts": len(rows),
            "empty": empty,
            "micro_f1": round(2 * tp / possible, 5) if possible else 0,
            "all_wordings_correct": len(scenes - misses),
            "by_form": {
                form: {"matches": matches[form], "prompts": count}
                for form, count in totals.items()
            },
        }
    return report
