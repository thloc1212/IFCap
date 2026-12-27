"""Score IFCap-format JSON with the toolkit from the pinned evaluation archive."""
import json
import math
import subprocess
from pathlib import Path
import sys
import tempfile

from assets import DATA

sys.path.insert(0, str(DATA / "evaluation"))
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge


def spice_score(gt, hyp):
    """Run the archive's SPICE 1.0 without its Nashorn JSON pretty-printer.

    jdk4py ships a JRE without Nashorn or javac. Read the same native scores
    directly, without a shared LMDB cache or a separately compiled helper.
    """
    # The Java parser retains its input handle. Let the worker exit before
    # deleting the temporary directory, including on Windows.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "captions.json"
        path.write_text(json.dumps([{"image_id": k, "test": hyp[k][0], "refs": gt[k]}
                                    for k in sorted(gt)]), encoding="utf-8")
        output = Path(tmp) / "scores.json"
        subprocess.run([sys.executable, str(Path(__file__).with_name("spice_json.py")),
                        str(path), str(output)], check=True)
        rows = json.loads(output.read_bytes())
    if len(rows) != len(gt) or {r["image_id"] for r in rows} != set(gt):
        raise ValueError("SPICE returned incomplete image IDs")
    return math.fsum(r["scores"]["All"]["f"] for r in rows) / len(rows)


def tokenize(strings):
    data = {key: [{"caption": text} for text in texts] for key, texts in strings.items()}
    tokens = PTBTokenizer().tokenize(data)
    if tokens.keys() != data.keys() or any(len(tokens[k]) != len(v) for k, v in data.items()):
        raise ValueError("Tokenization lost one or more captions")
    return tokens


def score(path, full):
    rows = json.loads(path.read_bytes())
    refs = {item["image_name"]: item["captions"] for item in rows}
    preds = {item["image_name"]: [item["prediction"]] for item in rows}
    if not rows or len(rows) != len(refs):
        raise ValueError("Empty results or duplicate image names")
    gt, hyp = tokenize(refs), tokenize(preds)
    scores = {f"BLEU-{i}": v for i, v in enumerate(Bleu(4).compute_score(gt, hyp)[0], 1)}
    scores["ROUGE-L"] = Rouge().compute_score(gt, hyp)[0]
    scores["CIDEr"] = Cider().compute_score(gt, hyp)[0]
    if full:
        from pycocoevalcap.meteor.meteor import Meteor
        print(f"Test: computing METEOR 1.5 on {len(rows)} images", flush=True)
        scores["METEOR"] = Meteor().compute_score(gt, hyp)[0]
        print(f"METEOR {100*scores['METEOR']:.4f}. Computing SPICE 1.0 on CPU.", flush=True)
        scores["SPICE"] = spice_score(gt, hyp)
    if not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("Non-finite caption metric")
    return {"source": path.name, "images": len(rows),
            "scores_x100": {key: round(float(value) * 100, 4) for key, value in scores.items()}}


if __name__ == "__main__":
    results = score(Path(sys.argv[1]), "--full" in sys.argv)
    payload = json.dumps(results, indent=2, allow_nan=False)
    target = Path(sys.argv[2])
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(payload + "\n", encoding="utf-8")
    tmp.replace(target)
    print(payload)
