"""Single-stage training and batched greedy evaluation of binding memory on Flickr30k."""
import argparse
import json
import math
from pathlib import Path
import pickle
import random

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from binding import Memory, attach, ACTIONS, COLORS
from ClipCap import ClipCaptionModel
from reliance import clean_loss, encode
from reliance_probe import greedy
from training_state import save_epoch, restore_epoch
from utils import noise_injection

DS = Path("annotations/flickr30k")


def train(args, model, tok, bank):
    gpu = bank.text.is_cuda
    bf16 = gpu and torch.cuda.is_bf16_supported()
    ids = tok(bank.texts[:args.bs] if args.smoke else bank.texts, add_special_tokens=False)["input_ids"]
    batches = math.ceil(len(ids)/args.bs)
    steps = args.epochs * batches
    warmup = max(1, round(.05 * steps))

    def lr(step):
        if step < warmup:
            return (step+1)/warmup
        return .5 * (1 + math.cos(math.pi * (step-warmup)/max(1, steps-warmup)))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01, fused=gpu)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr)
    state = model, opt, scheduler, torch.amp.GradScaler("cuda", enabled=False)
    signature = model.binding_signature.clone()
    start = restore_epoch(args.resume_state, *state) if args.resume_state else 0
    if not torch.equal(model.binding_signature, signature):
        raise ValueError("Training vocabulary changed since checkpoint")
    model.train()
    print(f"Single-stage binding CE, GPT-2 + mapping, batch {args.bs}, BF16={bf16}, "
          f"lr={args.lr}, starting epoch {start+1}", flush=True)
    for epoch in range(start+1, args.epochs+1):
        totals = bank.text.new_zeros(3)
        order = torch.randperm(len(ids), device=args.device)
        for i, ix in enumerate(order.split(args.bs), 1):
            opt.zero_grad(set_to_none=True)
            q = noise_injection(bank.text[ix], variance=.016, device=args.device)
            memory, hard, _ = bank.lookup(q, ix)
            targets = [ids[j] for j in ix.tolist()]
            with torch.autocast(bank.text.device.type, dtype=torch.bfloat16, enabled=bf16):
                loss = clean_loss(model, tok, q, memory, hard, targets)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if args.smoke:
                edge_grad = model.mapping_network.fusion[0].weight.grad
                if edge_grad is None or not edge_grad.norm().item() > 0 or not torch.isfinite(loss):
                    raise ValueError("Binding path did not receive a finite training signal")
            opt.step()
            scheduler.step()
            valid = (~memory[3]).float()
            totals += torch.stack([loss.detach()*len(ix), valid.sum(), valid.any(1).float().sum()])
            if i == 1 or i % 50 == 0 or i == batches:
                avg, edges, coverage = (totals/min(i*args.bs, len(ids))).tolist()
                print(f"Binding epoch {epoch}/{args.epochs} batch {i}/{batches} CE {avg:.5f} "
                      f"edges {edges:.2f} coverage {coverage:.2%} gain "
                      f"{model.mapping_network.gain.item():.4f}", flush=True)
            if args.smoke:
                print("Binding smoke passed. Gradient norm:", grad.item(), flush=True)
                return
        opt.zero_grad(set_to_none=True)
        if gpu:
            torch.cuda.empty_cache()
        save_epoch(args.out_dir, epoch, avg, *state)


def swap_pairs(memory, words):
    """Validation sensitivity only. Permute right words within relation type.
    Carry each right word's marginal evidence with it, hold joint evidence fixed.
    """
    sent, ends, stats, pad = memory
    swapped = ends.clone()
    features = stats.clone()
    for i, (row, masked) in enumerate(zip(ends.tolist(), pad.tolist())):
        groups = {}
        for j, (a, b) in enumerate(row):
            if not masked[j]:
                kind = 0 if words[a] in COLORS else (1 if words[a] in ACTIONS else 2)
                groups.setdefault(kind, []).append(j)
        for group in groups.values():
            # Only swap distinct left/right endpoints, never padded slots.
            while len(group) >= 2:
                j = group.pop(0)
                k = next((k for k in group if row[j][0] != row[k][0] and row[j][1] != row[k][1]), None)
                if k is not None:
                    group.remove(k)
                    swapped[i, [j,k], 1] = ends[i, [k,j], 1]
                    features[i, [j,k], 6:12] = stats[i, [k,j], 6:12]
    return sent, swapped, features, pad


@torch.inference_mode()
def evaluate(args, model, tok, bank):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    weights = state.get("model", state)
    if not torch.equal(weights["binding_signature"], model.binding_signature.cpu()):
        raise ValueError("Binding vocabulary mismatch")
    model.load_state_dict(weights, strict=True)
    del state, weights
    model.eval()
    with (DS / f"{args.split}_captions_ViT-B32.pickle").open("rb") as f:
        data = pickle.load(f)
    if args.debug:
        data = data[:1]
    outputs = []
    for start in range(0, len(data), args.bs):
        rows = data[start:start+args.bs]
        q = F.normalize(torch.stack([r[1] for r in rows]).float().to(args.device), dim=-1)
        memory, hard, _ = bank.lookup(q)
        original = memory[1]
        if args.swap:
            memory = swap_pairs(memory, bank.words)
        inputs, lengths = encode(model, tok, q, memory, hard, [[] for _ in rows])
        sentences = greedy(model, tok, inputs, lengths)
        changed = (memory[1] != original).any(-1).sum(-1).tolist()
        for i, (ends, mask) in enumerate(zip(memory[1].tolist(), memory[3].tolist())):
            key, _, refs = rows[i]
            pairs = [[bank.words[a], bank.words[b]] for (a,b), skip in zip(ends,mask) if not skip]
            outputs.append(dict(image_name=key, split=args.split, captions=refs, prediction=sentences[i],
                                detected_objects=hard[i], bindings=pairs, swapped_edges=changed[i]))
        if start == 0 or len(outputs) == len(data):
            print(f"Binding {args.split} swap={args.swap}: {len(outputs)}/{len(data)}", flush=True)
    path = Path(args.out_dir) / "flickr30k_generated_captions.json"
    path.write_text(json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("device", "language_model", "out_dir"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--bs", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume_state")
    parser.add_argument("--split", choices=("train","val","test"), default="train")
    parser.add_argument("--checkpoint")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--swap", action="store_true")
    args = parser.parse_args()
    if args.swap and args.split != "val":
        parser.error("Swap probe is restricted to validation")
    if args.split != "train" and not args.checkpoint:
        parser.error("Evaluation needs a checkpoint")
    random.seed(30)
    torch.manual_seed(30)
    print("Loading training text features and indexing lexical pairs...", flush=True)
    with (DS / "flickr30k_texts_features_ViT-B32.pickle").open("rb") as f:
        bank = Memory(pickle.load(f), args.device)
    print(f"Binding memory: {len(bank.texts)} texts, {len(bank.pairs)} pairs, "
          f"train vocabulary {bank.signature[:12]}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.language_model)
    model = ClipCaptionModel(args, gpt_type=args.language_model, soft_prompt_first=True, k=5)
    attach(model, tok, bank)
    model.to(args.device)
    if args.split == "train":
        train(args, model, tok, bank)
    else:
        evaluate(args, model, tok, bank)


if __name__ == "__main__":
    main()
