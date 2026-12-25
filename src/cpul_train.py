"""Train just the CPUL head on counterfactual labels from a fixed Flickr30k model."""
import argparse
import json
import os
from pathlib import Path
import pickle
import random

import clip
import torch
from transformers import AutoTokenizer

from ClipCap import ClipCaptionModel
from cpul import (TRAIN, K, UtilityPredictor, candidates, counterfactual, encode_names,
                  objective, training_pool)
from training_state import restore_epoch, save_epoch
from utils import noise_injection

CHUNK = 16384
SEED = 30


def batches(pool, rows, rng, size):
    for offset in range(0, len(pool), size):
        batch = pool[offset:offset + size]
        chosen, context = [], []
        for _, indices in batch:
            items = candidates([rows[i][0] for i in indices])
            # Oversample common nouns but give every singleton a chance.
            item = rng.choice(items[:2] if rng.random() < .5 else items)
            others = [e.name for e in items if e != item]
            context.append(others[:rng.randrange(3)])
            chosen.append(item)
        yield batch, chosen, context


def load_frozen(args):
    model = ClipCaptionModel(args, gpt_type=args.language_model, soft_prompt_first=True, k=K)
    state = torch.load(args.base, weights_only=True, map_location="cpu", mmap=True)
    model.load_state_dict(state, strict=True)
    return model.to(args.device).requires_grad_(False).eval()


@torch.no_grad()
def generate(args, run, complete):
    """Noise is drawn once per example. Seeds are independent across resumable chunks."""
    import molab

    with TRAIN.open("rb") as stream:
        rows = pickle.load(stream)
    pool = training_pool(rows, json.loads(Path(args.rt_path).read_bytes()))
    if not pool:
        raise ValueError("No usable training retrieval")
    print(f"CPUL: {len(pool)} clean targets from {len(rows)} train captions", flush=True)
    random.Random(SEED).shuffle(pool)
    tokenizer = AutoTokenizer.from_pretrained(args.language_model)
    model = load_frozen(args)
    encoder, _ = clip.load("ViT-B/32", device=args.device, download_root=os.getenv("IFCAP_CLIP_DIR"))
    encoder.eval()
    names = sorted({n for nouns, _, _ in rows for n in nouns})
    if args.smoke:
        pool = pool[:args.label_batch]
        names = sorted({n for _, ids in pool for i in ids for n in rows[i][0]})
    index = {name: i for i, name in enumerate(names)}
    vectors = encode_names(names, encoder, args.device)
    del encoder
    parts = []
    for start in range(0, len(pool), CHUNK):
        part = f"labels-{start // CHUNK:03d}.pt"
        chunk = pool[start:start+CHUNK]
        if part in complete and not args.smoke:
            path = molab.fetch(run, part, complete[part])
            parts.append(torch.load(path, weights_only=True, map_location="cpu"))
            print("Restored", part, flush=True)
            continue
        seed = SEED + start
        torch.manual_seed(seed)
        values = []
        for step, (batch, chosen, context) in enumerate(batches(chunk, rows, random.Random(seed),
                                                               args.label_batch)):
            q = torch.stack([rows[i][2] for i, _ in batch]).to(args.device).float()
            q = noise_injection(q, variance=0.016, device=args.device)
            rt = torch.stack([rows[i][2] for _, ids in batch for i in ids])
            rt = rt.reshape(len(batch), K, -1).to(args.device).float()
            targets = tokenizer([rows[i][1] for i, _ in batch], add_special_tokens=False)["input_ids"]
            entities = vectors[[index[item.name] for item in chosen]]
            x, y = counterfactual(model, tokenizer, q, rt, chosen, context,
                                  [torch.tensor(t) for t in targets], entities)
            if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
                raise ValueError("Non-finite utility batch")
            values.append((x.half().cpu(), y.cpu()))
            if step % 50 == 0:
                print(f"CPUL labels {start + step * args.label_batch + len(batch)}/{len(pool)}",
                      flush=True)
        x, y = (torch.cat(group) for group in zip(*values))
        parts.append((x, y))
        if not args.smoke:
            tmp = run / (part + ".part")
            torch.save((x, y), tmp)
            os.replace(tmp, run / part)
            molab.push(run, part)
            complete[part] = molab.digest(run / part)
            molab.write_json(run / "labels.json", {"parts": complete, "count": len(pool)})
            molab.push(run, "labels.json")
            print("Verified", part, "positive utility:", (y[:, 0] > 0).float().mean().item(),
                  flush=True)
    return parts


def labels(args, run):
    import molab

    if not args.smoke and "labels.json" in molab.listing(run):
        index = json.loads(molab.fetch(run, "labels.json").read_bytes())
        parts = index["parts"]
        expected = [f"labels-{i:03d}.pt" for i in range((index["count"] + CHUNK - 1) // CHUNK)]
        if list(parts) != expected[:len(parts)]:
            raise ValueError("Invalid CPUL chunk order")
        if len(parts) == len(expected):
            data = [torch.load(molab.fetch(run, name, parts[name]), weights_only=True,
                               map_location="cpu") for name in expected]
            if sum(len(x) for x, _ in data) != index["count"]:
                raise ValueError("Incomplete CPUL cache")
            return data
    else:
        parts = {}
    return generate(args, run, parts)


def train(args):
    run = Path(args.out_dir)
    data = labels(args, run)
    x, y = (torch.cat(group).to(args.device).float() for group in zip(*data))
    del data
    print("CPUL targets, mean U and I:", y.mean(0).tolist(), "std:", y.std(0, unbiased=False).tolist())
    torch.manual_seed(SEED)
    predictor = UtilityPredictor().to(args.device)
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=args.lr, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    state = predictor, optimizer, scheduler, scaler
    start = restore_epoch(args.resume_state, *state) if args.resume_state else 0
    for epoch in range(start + 1, args.epochs + 1):
        total = x.new_zeros(())
        for ids in torch.randperm(len(x), device=x.device).split(args.bs):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(predictor(x[ids]), y[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(ids)
            if args.smoke:
                print("CPUL smoke: one counterfactual batch + optimizer step, loss", loss.item())
                return
        scheduler.step()
        avg = total.item() / len(x)
        print(f"CPUL epoch {epoch}/{args.epochs}, regression loss {avg:.6f}", flush=True)
        save_epoch(run, epoch, avg, *state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "device", "language_model", "rt_path", "out_dir"):
        parser.add_argument("--" + name, required=True)
    for name in ("bs", "label_batch", "epochs"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--resume_state")
    parser.add_argument("--smoke", action="store_true")
    train(parser.parse_args())
