"""Score IFCap-format JSON with the toolkit from the pinned evaluation archive."""
import json
from pathlib import Path
import sys

from assets import DATA

sys.path.insert(0, str(DATA / "evaluation"))
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge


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
        from pycocoevalcap.spice.spice import Spice
        scores["METEOR"] = Meteor().compute_score(gt, hyp)[0]
        scores["SPICE"] = Spice().compute_score(gt, hyp)[0]
    return {"source": path.name, "images": len(rows),
            "scores_x100": {key: round(float(value) * 100, 4) for key, value in scores.items()}}


if __name__ == "__main__":
    results = score(Path(sys.argv[1]), "--full" in sys.argv)
    payload = json.dumps(results, indent=2, allow_nan=False)
    Path(sys.argv[2]).write_text(payload + "\n", encoding="utf-8")
    print(payload)
