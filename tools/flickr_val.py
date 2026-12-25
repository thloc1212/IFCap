"""Build Flickr30k validation retrieval without using any reference caption as a query."""
from collections import Counter
import json
import os
import pickle

from assets import DATA

NAME = "flickr30k_val_vitb32_top7.json"
VAL_SIZE = 1014
TEST_SIZE = 1000


def check_predictions(prediction_path, split):
    base = DATA / "annotations/flickr30k"
    refs = json.loads((base / f"{split}_captions.json").read_bytes())
    rows = json.loads(prediction_path.read_bytes())
    if (len(rows) != len(refs) or len(rows) != {"val": VAL_SIZE, "test": TEST_SIZE}[split]
            or {r["image_name"] for r in rows} != set(refs)
            or any(r["captions"] != refs[r["image_name"]] for r in rows)):
        raise ValueError(f"Unexpected Flickr30k {split} IDs or reference captions")


def build():
    import torch
    import torch.nn.functional as F

    annotations = DATA / "annotations"
    ds = annotations / "flickr30k"
    with (ds / "val_captions_ViT-B32.pickle").open("rb") as f:
        val = pickle.load(f)
    ids = [row[0] for row in val]
    if len(ids) != VAL_SIZE or set(ids) != set(json.loads((ds / "val_captions.json").read_bytes())):
        raise ValueError("Unexpected validation IDs")
    for split in ("train", "test"):
        if set(ids).intersection(json.loads((ds / f"{split}_captions.json").read_bytes())):
            raise ValueError(f"Validation overlaps {split}")
    with (ds / "flickr30k_texts_features_ViT-B32.pickle").open("rb") as f:
        train = pickle.load(f)
    if len(train) != 145000:
        raise ValueError("Unexpected training caption count")
    # The release includes image-to-text retrieval for test only. For validation,
    # rank training texts against validation images in their shared ViT-B/32 space.
    texts = F.normalize(torch.stack([row[2] for row in train]).float(), dim=-1)
    images = F.normalize(torch.stack([row[1] for row in val]).float(), dim=-1)
    captions, entities = {}, {}
    for start in range(0, len(val), 32):
        scores = images[start:start + 32] @ texts.T
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite retrieval scores")
        indices = scores.topk(7, dim=1).indices.tolist()
        for image_id, neighbors in zip(ids[start:start + 32], indices):
            captions[image_id] = [train[i][1] for i in neighbors]
            counts = Counter(noun for i in neighbors for noun in set(train[i][0]))
            entities[image_id] = sorted(((n, noun) for noun, n in counts.items()), reverse=True)
    for folder, values in [("retrieved_sentences", captions), ("retrieved_entity", entities)]:
        path = annotations / folder / NAME
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(values, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    print(f"Flickr30k ready: {len(train)} train captions, {len(ids)} validation images, {TEST_SIZE} test images")


if __name__ == "__main__":
    build()
