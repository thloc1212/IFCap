"""Text-only joint fine-tuning of IFCap with a differentiable CPUL prompt."""
import argparse
import math
import os
import pickle
import random
from copy import deepcopy

import clip
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from ClipCap import ClipCaptionModel
from cpul import K, TRAIN, candidates, counterfactual, encode_names, objective
from joint import Vocabulary, attach, caption_loss, mixed_inputs, retrieve, unique_rows
from training_state import restore_epoch, save_epoch
from utils import noise_injection


@torch.no_grad()
def online_targets(teacher, tokenizer, model, vocab, q, retrieved, groups, anchors, target, limit):
    # A random subset of this shuffled caption batch, using the exact same
    # noisy queries, top-five soft evidence and seven-caption noun support.
    ids = [j for j, group in enumerate(groups) if group][:limit]
    if not ids:
        return None
    chosen = [random.choice(groups[j][:2] if random.random() < .5 else groups[j])
              for j in ids]
    context = [[n for n in anchors[j] if n != item.name] for j, item in zip(ids, chosen)]
    vectors = model.noun_vectors[[vocab.index[item.name] for item in chosen]]
    return counterfactual(teacher, tokenizer, q[ids], retrieved[ids], chosen, context,
                          [torch.tensor(target[j]) for j in ids], vectors)


def build_optimizer(model, args, steps):
    groups = [
        {"params": model.gpt.parameters(), "lr": args.gpt_lr},
        {"params": model.mapping_network.parameters(), "lr": args.mapping_lr},
        {"params": model.utility.parameters(), "lr": args.utility_lr},
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01, fused=next(model.parameters()).is_cuda)
    warmup = max(1, round(steps * .05))

    def multiplier(step):
        if step < warmup:
            return (step + 1) / warmup
        ratio = (step - warmup) / max(1, steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * ratio))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def check_gradients(loss, model):
    # Inspect caption loss ALONE. Auxiliary regression could otherwise hide a
    # detached gate. Check a representative matrix on every trainable branch.
    parameters = {"GPT2": model.gpt.transformer.h[-1].mlp.c_proj.weight,
                  "mapping": model.mapping_network.linear.weight,
                  "cross_attention": model.mapping_network.crossatt.transformer.layers[0].attn.to_queries.weight,
                  "utility": model.utility.head.weight}
    grads = torch.autograd.grad(loss, list(parameters.values()), retain_graph=True)
    norms = {key: grad.float().norm().item() for key, grad in zip(parameters, grads)}
    if not all(math.isfinite(v) and v > 0 for v in norms.values()):
        raise ValueError(f"Caption gradient check failed: {norms}")
    print("Caption-only gradient norms:", norms, flush=True)


def train(args):
    random.seed(30)
    torch.manual_seed(30)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    bf16 = cuda and torch.cuda.is_bf16_supported()
    with TRAIN.open("rb") as stream:
        raw = pickle.load(stream)
    rows = unique_rows(raw)
    tokenizer = AutoTokenizer.from_pretrained(args.language_model)
    # A smoke batch only needs the nouns in its small training corpus.
    if args.smoke:
        rows = rows[:max(args.bs * 4, 64)]
        raw = rows
    vocab = Vocabulary(tokenizer, (row[0] for row in raw))
    del raw
    nouns = [r[0] for r in rows]
    captions = tokenizer([r[1] for r in rows], add_special_tokens=False)["input_ids"]
    bank = torch.stack([r[2] for r in rows]).to(device).float()
    del rows
    normalized = F.normalize(bank, dim=1)
    if cuda:
        normalized = normalized.half()
    print(f"Joint CPUL: {len(captions)} unique train texts, {len(vocab.names)} nouns, "
          f"batch {args.bs}, device {device}, BF16={bf16}", flush=True)

    # The checkpoint already contains the fixed CLIP noun vectors on resume.
    if args.resume_state:
        vectors = torch.empty(len(vocab.names), 512)
    else:
        encoder, _ = clip.load("ViT-B/32", device=device, download_root=os.getenv("IFCAP_CLIP_DIR"))
        vectors = encode_names(vocab.names, encoder.eval(), device).cpu()
        del encoder
    model = ClipCaptionModel(args, gpt_type=args.language_model, soft_prompt_first=True, k=K)
    model.load_state_dict(torch.load(args.base, weights_only=True, mmap=True, map_location="cpu"))
    teacher = deepcopy(model).requires_grad_(False).to(device).eval()
    attach(model, vectors)  # Fresh MLP. Resume restores only the student and its optimizer.
    model.to(device).train()
    print(f"Frozen Stage 1 teacher, online supervision for up to {args.teacher_batch} examples per batch")
    batches = math.ceil(len(captions) / args.bs)
    opt, sched = build_optimizer(model, args, args.epochs * batches)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    state = model, opt, sched, scaler
    start = restore_epoch(args.resume_state, *state) if args.resume_state else 0

    for epoch in range(start + 1, args.epochs + 1):
        totals = torch.zeros(3, device=device)
        order = torch.randperm(len(captions), device=device)
        for i, ids in enumerate(order.split(args.bs)):
            opt.zero_grad(set_to_none=True)
            q = noise_injection(bank[ids], variance=0.016, device=device)
            neighbors = retrieve(q, normalized, ids)
            retrieved = bank[neighbors[:, :K]]
            groups = [candidates([nouns[j] for j in near]) for near in neighbors.tolist()]
            anchors = [[e.name for e in group if sum(e.support) >= 3] for group in groups]
            target = [captions[j] for j in ids.tolist()]
            supervision = online_targets(teacher, tokenizer, model, vocab, q, retrieved,
                                         groups, anchors, target, args.teacher_batch)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                embeds, labels, _, _ = mixed_inputs(model, vocab, q, retrieved, groups, anchors, target)
                ce = caption_loss(model, embeds, labels)
            if supervision is not None:
                features, targets = supervision
                aux = objective(model.utility(features), targets)
            else:
                aux = ce.new_zeros(())
            loss = ce + args.aux_weight * aux
            if args.smoke:
                check_gradients(ce, model)
                replay_grad, = torch.autograd.grad(args.aux_weight * aux, model.utility.head.weight,
                                                   retain_graph=True)
                print("Weighted auxiliary gradient norm on utility head:", replay_grad.norm().item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            sched.step()
            totals += torch.stack([loss, ce, aux]).detach() * len(ids)
            if args.smoke:
                print("Joint smoke passed, CE and auxiliary loss:", ce.item(), aux.item())
                return
            if i % 50 == 0 or i + 1 == batches:
                avg, caption, aux_mean = (totals / min(len(order), (i+1)*args.bs)).tolist()
                print(f"Joint epoch {epoch}/{args.epochs} batch {i+1}/{batches} "
                      f"loss {avg:.5f} CE {caption:.5f} auxiliary {aux_mean:.5f}", flush=True)
        opt.zero_grad(set_to_none=True)
        save_epoch(args.out_dir, epoch, avg, *state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("device", "base", "language_model", "out_dir"):
        parser.add_argument("--" + flag, required=True)
    for flag in ("epochs", "bs", "teacher_batch"):
        parser.add_argument("--" + flag, required=True, type=int)
    for flag in ("gpt_lr", "mapping_lr", "utility_lr", "aux_weight"):
        parser.add_argument("--" + flag, required=True, type=float)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume_state")
    train(parser.parse_args())
