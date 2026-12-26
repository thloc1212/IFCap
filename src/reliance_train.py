"""Single-stage Flickr30k training with paired retrieval contexts."""
import argparse
from collections import Counter
import math
import os
import pickle
import random

import clip
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from ClipCap import ClipCaptionModel
from reliance import (TERMS, choose_pairs, clean_loss, contexts, options,
                      reliance_loss, targeted_scores, text_bank)
from training_state import restore_epoch, save_epoch
from utils import noise_injection


def batch_loss(model, tok, q, rt, hard, targets, pairs, bank, weight):
    # The ordinary caption path retains GPT dropout. Disable it for matched
    # interventions so the comparison cannot depend on three dropout masks.
    ce = clean_loss(model, tok, q, rt, hard, targets)
    use = resist = ce.new_zeros(())
    if pairs and weight:
        # The CE graph already owns its GPT gradients. Build the SRR graph
        # with constant GPT weights, including the tied embedding / output head.
        # no_grad() would also cut the path back into the soft prompt.
        training = model.training
        trainable = [p for p in model.gpt.parameters() if p.requires_grad]
        model.eval()
        try:
            for p in trainable:
                p.requires_grad_(False)
            views = contexts(q, rt, hard, pairs, bank)
            scores = targeted_scores(model, tok, *views, targets, pairs)
            use, resist = reliance_loss(*scores)
        finally:
            for p in trainable:
                p.requires_grad_(True)
            model.train(training)
    return ce + weight * (use + resist), ce, use, resist


def train(args):
    random.seed(30)
    torch.manual_seed(30)
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    bf16 = gpu and torch.cuda.is_bf16_supported()
    with open("annotations/flickr30k/flickr30k_texts_features_ViT-B32.pickle", "rb") as f:
        data = pickle.load(f)
    unique = {}
    for nouns, text, vector in data:
        unique.setdefault(" ".join(text.casefold().split()), (set(nouns), text, vector))
    rows = list(unique.values())
    del data, unique
    if args.smoke:
        rows = rows[:max(256, 4 * args.bs)]
    tok = AutoTokenizer.from_pretrained(args.language_model)
    ids = tok([r[1] for r in rows], add_special_tokens=False)["input_ids"]
    token_ids = {}
    for noun in TERMS:
        pieces = tok.encode(" " + noun)
        if len(pieces) == 1:
            token_ids[noun] = pieces[0]
    choices = [options(s, nouns, y, token_ids) for (nouns, s, _), y in zip(rows, ids)]
    nouns = [r[0] for r in rows]
    text = torch.stack([r[2] for r in rows]).to(device).float()
    del rows
    norm = F.normalize(text, dim=-1)
    if gpu:
        norm = norm.half()
    print("Single-stage SRR: train captions", len(ids), "eligible for paired loss", sum(map(bool, choices)),
          "batch", args.bs, "BF16", bf16, flush=True)
    print(f"CE -> GPT-2 + mapping, SRR -> mapping only, weight={args.weight}, "
          f"GPT lr={args.gpt_lr}, mapping lr={args.mapping_lr}", flush=True)
    encoder, _ = clip.load("ViT-B/32", device=device, download_root=os.getenv("IFCAP_CLIP_DIR"))
    bank = text_bank(encoder.eval(), device)
    del encoder
    model = ClipCaptionModel(args, gpt_type=args.language_model, soft_prompt_first=True, k=5)
    model.to(device).train()
    batches = math.ceil(len(ids) / args.bs)
    steps = batches * args.epochs
    warmup = max(1, round(.05 * steps))
    opt = torch.optim.AdamW([{"params": model.gpt.parameters(), "lr": args.gpt_lr},
                             {"params": model.mapping_network.parameters(), "lr": args.mapping_lr}],
                            weight_decay=.01, fused=gpu)
    def schedule(step):
        if step < warmup:
            return (step+1)/warmup
        return .5 * (1 + math.cos(math.pi * (step-warmup) / max(1, steps-warmup)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    state = model, opt, sched, torch.amp.GradScaler("cuda", enabled=False)
    start = restore_epoch(args.resume_state, *state) if args.resume_state else 0
    for epoch in range(start+1, args.epochs+1):
        totals = torch.zeros(4, device=device)
        paired = 0
        order = torch.randperm(len(ids), device=device)
        for i, indices in enumerate(order.split(args.bs)):
            opt.zero_grad(set_to_none=True)
            q = noise_injection(text[indices], variance=.016, device=device)
            sim = q.to(norm.dtype) @ norm.T
            sim.scatter_(1, indices[:, None], -torch.inf)
            near = sim.topk(7, dim=1).indices
            del sim
            counts = [Counter(n for j in seq for n in nouns[j]) for seq in near.tolist()]
            anchors = [[n for freq, n in sorted(((v, k) for k, v in c.items()), reverse=True)
                        if freq >= 3] for c in counts]
            ix = indices.tolist()
            pairs = choose_pairs([choices[j] for j in ix], counts, args.pairs)
            targets = [ids[j] for j in ix]
            # Never reuse a trainable BF16 cast across the two gradient policies.
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
                losses = batch_loss(model, tok, q, text[near[:, :5]], anchors, targets,
                                    pairs, bank, args.weight)
            if args.smoke and not pairs:
                raise ValueError("No eligible training pair in smoke batch")
            losses[0].backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            sched.step()
            totals += torch.stack(losses).detach() * len(ix)
            paired += len(pairs)
            if i % 50 == 0 or i+1 == batches:
                avg, ce, use, resist = (totals / min(len(ids), (i+1)*args.bs)).tolist()
                print(f"SRR epoch {epoch}/{args.epochs} batch {i+1}/{batches} loss {avg:.5f} "
                      f"CE {ce:.5f} use {use:.5f} resist {resist:.5f} paired {paired}", flush=True)
            if args.smoke:
                print("SRR smoke passed. Gradient norm:", grad.item())
                return
        opt.zero_grad(set_to_none=True)
        save_epoch(args.out_dir, epoch, avg, *state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("device", "language_model", "out_dir"):
        parser.add_argument("--"+name, required=True)
    for name in ("epochs", "bs", "pairs"):
        parser.add_argument("--"+name, required=True, type=int)
    for name in ("gpt_lr", "mapping_lr", "weight"):
        parser.add_argument("--"+name, required=True, type=float)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume_state")
    train(parser.parse_args())
