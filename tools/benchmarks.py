"""Report Flickr30k test scores. Never imported by training or validation models."""
import csv
import json
import math
from pathlib import Path

METRICS = ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "SPICE")
FAST = tuple(k for k in METRICS if k not in ("METEOR", "SPICE"))
REGISTRY = Path(__file__).resolve().parents[1] / "benchmarks/flickr30k.json"


def checked_scores(result, dataset):
    values = result["scores_x100"]
    if set(values) != set(METRICS) or not all(math.isfinite(x) for x in values.values()):
        raise ValueError("Expected all eight finite test scores")
    if dataset == "flickr30k" and result["images"] != 1000:
        raise ValueError("Flickr30k comparison requires the full 1,000-image test split")
    return {k: values[k] for k in METRICS}


def references():
    data = json.loads(REGISTRY.read_bytes())
    if (data["dataset"], data["images"]) != ("flickr30k", 1000):
        raise ValueError("Wrong benchmark registry")
    for name, item in data["methods"].items():
        values = item["scores_x100"]
        if not set(values) <= set(METRICS) or not all(math.isfinite(x) for x in values.values()):
            raise ValueError(f"Invalid metrics for {name}")
        if item["group"] == "local" and set(values) != set(METRICS):
            raise ValueError(f"Incomplete local baseline {name}")
    return data


def compare(scores):
    data = references()
    for item in data["methods"].values():
        # Larger encoders, generated images and transductive fitting are context only.
        if item["group"] in ("local", "text B/32"):
            item["delta_x100"] = {k: round(scores[k] - v, 4) for k, v in item["scores_x100"].items()
                                  if k in scores}
    return data


def report(out, scores, label):
    """Save a snapshot so historical deltas survive changes to the registry."""
    data = compare(scores)
    data.update(current=label, scores_x100=scores, delta_definition="current minus reference, points x100")
    output = out / "benchmark.json"
    output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("\nFlickr30k test x100. Blank = unreported. Delta = current minus reference.")
    print(f"{'Method':26} {'Group':17}" + "".join(f"{k:>9}" for k in METRICS))
    with (out / "benchmark.csv").open("w", encoding="utf-8-sig", newline="") as f:
        csv_out = csv.writer(f)
        csv_out.writerow(["Method", "Group", *METRICS, *["Delta " + k for k in METRICS], "Notes", "Source or SHA256"])

        def row(name, item):
            values = item["scores_x100"]
            delta = item.get("delta_x100", {})
            numbers = [f"{values[k]:.4f}" if k in values else "" for k in METRICS]
            diffs = [f"{delta[k]:+.4f}" if k in delta else "" for k in METRICS]
            csv_out.writerow([name, item["group"], *numbers, *diffs, item.get("notes", ""),
                              item.get("source", item.get("sha256", ""))])
            print(f"{name:26} {item['group']:17}" + "".join(f"{v:>9}" for v in numbers))
            if name in ("repro-02", "IFCap-author", "IFCap paper", "eval-consensus-01", "repair-02"):
                print(f"{'  delta':43}" + "".join(f"{v:>9}" for v in diffs))
        row("Current", dict(group="test", scores_x100=scores, notes=label))
        for name, item in data["methods"].items():
            row(name, item)
    print("Flickr30k comparison:", out / "benchmark.csv", flush=True)
