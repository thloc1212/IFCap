"""Reference-conditioned stress test, separate from ordinary caption evaluation."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import pickle

import clip
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from ClipCap import ClipCaptionModel
from reliance import Pair, TERMS, contexts, encode, mentioned, text_bank, words


def examples(annotations, limit):
    # A fixed protocol shared by both checkpoints. References never enter the
    # clean evaluation. A foil is a text mismatch, not verified image absence.
    results = []
    for key, feature, refs in sorted(annotations, key=lambda item: item[0]):
        tokens = [words(s) for s in refs]
        for name in sorted(TERMS):
            if sum(name in t for t in tokens) < 2:
                continue
            negatives = [n for n in TERMS[name] if n != name and
                         not any(mentioned(n, t) for t in tokens)]
            if negatives:
                results.append((key, feature, name, negatives[len(results) % len(negatives)]))
                break
        if len(results) == limit:
            break
    if not results:
        raise ValueError("No eligible validation examples")
    return results


def greedy(model, tok, inputs, lengths):
    # Group by prefix length to avoid a padding-dependent decoding position.
    groups = defaultdict(list)
    for i, length in enumerate(lengths.tolist()):
        groups[length].append(i)
    result = [None] * len(lengths)
    eos = [tok.encode(s)[-1] for s in (".", " .")]
    for length, ids in groups.items():
        e = inputs[ids, :length]
        done = torch.zeros(len(ids), device=e.device, dtype=torch.bool)
        tokens, past = [], None
        for _ in range(64):
            out = model.gpt.transformer(inputs_embeds=e, past_key_values=past, use_cache=True)
            past = out.past_key_values
            t = model.gpt.lm_head(out.last_hidden_state[:, -1]).argmax(-1)
            tokens.append(t)
            done |= (t == eos[0]) | (t == eos[1])
            if done.all():
                break
            e = model.word_embed(t[:, None])
        for j, seq in zip(ids, torch.stack(tokens, 1).tolist()):
            end = next((k+1 for k, v in enumerate(seq) if v in eos), len(seq))
            result[j] = tok.decode(seq[:end])
    return result


def summarize(rows):
    def rate(case, key):
        return sum(mentioned(r[key], words(r[case])) for r in rows) / len(rows)
    good = rate("neutral", "noun")
    bad = rate("neutral", "foil")
    return {"images": len(rows), "neutral_target": good,
            "support_gain": rate("plus", "noun") - good,
            "target_drop": good - rate("minus", "noun"),
            "distractor_adoption": rate("minus", "foil"),
            "excess_adoption": rate("minus", "foil") - bad}


@torch.inference_mode()
def run(args):
    ann = Path("annotations")
    with (ann/"flickr30k/val_captions_ViT-B32.pickle").open("rb") as f:
        data = examples(pickle.load(f), args.limit)
    caps = json.loads((ann/"retrieved_sentences"/args.retrieval).read_bytes())
    entities = json.loads((ann/"retrieved_entity"/args.retrieval).read_bytes())
    encoder, _ = clip.load("ViT-B/32", device=args.device, download_root=os.getenv("IFCAP_CLIP_DIR"))
    bank = text_bank(encoder.eval(), args.device)
    texts = [s for k, *_ in data for s in caps[k][:5]]
    rt = torch.cat([encoder.encode_text(clip.tokenize(texts[i:i+256], truncate=True).to(args.device))
                    for i in range(0, len(texts), 256)]).float().reshape(len(data), 5, -1)
    del encoder
    q = F.normalize(torch.stack([vec for _, vec, *_ in data]).float().to(args.device), dim=1)
    anchors = [[n for count, n in entities[key] if count >= 3] for key, *_ in data]
    tok = AutoTokenizer.from_pretrained(args.language_model)
    model = ClipCaptionModel(args, gpt_type=args.language_model, soft_prompt_first=True, k=5)
    model.to(args.device).eval()
    output = {}
    for label, path in (("repro-02", args.base), ("srr", args.student)):
        if path is None:
            continue
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state.get("model", state), strict=True)
        del state
        output[label] = {}
        for branch in ("hard", "soft"):
            rows = []
            for start in range(0, len(data), 32):
                part = data[start:start+32]
                pairs = [Pair(start+i, name, foil, 0, branch)
                         for i, (_, _, name, foil) in enumerate(part)]
                batch = contexts(q, rt, anchors, pairs, bank)
                inputs, lengths = encode(model, tok, *batch, [[]] * (3*len(part)))
                captions = greedy(model, tok, inputs, lengths)
                for i, (key, _, noun, foil) in enumerate(part):
                    plus, neutral, minus = captions[i::len(part)]
                    rows.append(dict(image=key, noun=noun, foil=foil, plus=plus,
                                     neutral=neutral, minus=minus))
            output[label][branch] = {"metrics": summarize(rows), "rows": rows}
            print("Validation stress test", label, branch, summarize(rows), flush=True)
    Path(args.out).write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", help="Optional checkpoint for a separate paired comparison")
    for name in ("student", "out", "language_model", "device", "retrieval"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--limit", type=int, default=128)
    run(parser.parse_args())
