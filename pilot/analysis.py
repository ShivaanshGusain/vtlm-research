"""Paired inference. Uses the standard library so runs can be audited off-device."""
import json
import math
import random
import statistics
import sys
from pathlib import Path

ARMS = ("native", "blind", "static", "static8", "ridge", "ridge8", "native8", "trueV", "trueK")
TIMED = ("native", "static", "static8", "ridge", "ridge8")


def contrast(a, b, draws=10000):
    diff = [x-y for x, y in zip(a, b, strict=True)]
    rng = random.Random(1729)
    means = sorted(100*sum(rng.choices(diff, k=len(diff)))/len(diff) for _ in range(draws))
    return dict(pp=100*sum(diff)/len(diff), lower=means[int(.025*draws)],
                upper=means[math.ceil(.975*draws)-1], wins=diff.count(1), losses=diff.count(-1))


def decision(native_accuracy, signal, gap, gain):
    if signal["lower"] <= 0 or native_accuracy < 60:
        return "check teacher, data and prompting"
    if gap["upper"] < 5:
        return "deprioritize static gap"
    if gap["pp"] < 5 or gap["lower"] <= 0:
        return "gap inconclusive"
    if gain["upper"] < 1:
        return "stop this values-only recipe"
    if gain["lower"] > 0 and gain["pp"] >= 2 and gain["pp"] >= .30*gap["pp"]:
        return "replicate values-only recovery"
    return "recovery inconclusive"


def summarize(rows, manifest, draws=10000):
    pairs = manifest["evaluation"]
    expected = [r for pair in pairs for r in pair]
    if len(rows) != len(expected):
        raise ValueError("Incomplete run")
    for record, sample in zip(rows, expected):
        if any(record[k] != sample[k] for k in ("question_id", "image_id", "label")):
            raise ValueError("Evaluation manifest mismatch")
    scores, strict = {}, {}
    for arm in ARMS:
        preds = [r["arms"][arm] for r in rows]
        correct = [int(p["answer"] == r["label"]) for r, p in zip(rows, preds)]
        strict[arm] = [a*b for a, b in zip(correct[::2], correct[1::2])]
        scores[arm] = dict(individual_pct=100*sum(correct)/len(rows),
                           pair_pct=100*sum(strict[arm])/len(pairs))
        if arm in TIMED:
            times = sorted(p["ms"] for p in preds)
            scores[arm].update(median_ms=statistics.median(times),
                               p95_ms=times[math.ceil(.95*len(times))-1],
                               peak_allocated_mib=max(p["peak_mib"] for p in preds))
    diffs = {}
    for left, right in (("native", "blind"), ("native", "static"), ("native", "native8"),
                        ("native", "static8"), ("static", "static8"), ("native8", "static8"),
                        ("ridge", "static"), ("ridge8", "static8"), ("trueK", "static"),
                        ("trueV", "static")):
        diffs[left+"-"+right] = contrast(strict[left], strict[right], draws)
    gap, gain = diffs["native-static"], diffs["ridge-static"]
    outcome = decision(scores["native"]["individual_pct"], diffs["native-blind"], gap, gain)
    result = dict(pairs=len(pairs), scores=scores, paired_differences=diffs,
                  decision="smoke only" if manifest["smoke"] else outcome)
    if not manifest["smoke"] and gap["pp"] >= 5 and gap["lower"] > 0 and not outcome.startswith("check"):
        result["fraction_recovered"] = gain["pp"]/gap["pp"]
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    print(json.dumps(summarize([json.loads(line) for line in (root/"predictions.jsonl").read_text().splitlines()],
                               json.loads((root/"manifest.json").read_text())), indent=2))
