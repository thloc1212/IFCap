"""One-stage Flickr30k IFCap with semantic supervision on the query only."""
import json
import os
from pathlib import Path
import pickle

import clip
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from CaptionsDataset import collate
from ClipCap import ClipCaptionModel
from reliance import encode
from reliance_probe import greedy
from semantic import (PAIRS, SemanticAdapter, clip_text, directions, labels,
                      retrieval_recall, train_views)
from training_state import restore_epoch, save_epoch


def frozen_clip(device):
    return clip.load("ViT-B/32", device=device, download_root=os.getenv("IFCAP_CLIP_DIR"))[0].eval().requires_grad_(False)


def caption_loss(model, query, ids, targets, mask, retrieved):
    """IFCap soft-first CE. Skip the large vocabulary projection at ignored positions."""
    soft = model.mapping_network(query, retrieved)
    inputs = torch.cat((soft.float(), model.word_embed(ids)), dim=1)
    hidden = model.gpt.transformer(inputs_embeds=inputs, attention_mask=mask,
                                   use_cache=False).last_hidden_state
    keep = targets.ne(0) & targets.ne(model.gpt.config.eos_token_id)
    return F.cross_entropy(model.gpt.lm_head(hidden[keep]).float(), targets[keep])


def train(args, dataset, model):
    if not (args.using_clip_features and args.soft_prompt_first and args.using_hard_prompt
            and not args.only_hard_prompt and not args.frozen_gpt and args.k == 5
            and args.clip_model == "ViT-B/32" and args.noise_variance == .016):
        raise ValueError("Semantic v1 requires the original Flickr30k settings and Gaussian variance 0.016")
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    bf16 = gpu and torch.cuda.is_bf16_supported()
    size = len(dataset)
    batches = size // args.bs
    if not batches or (not args.smoke and size != 145000):
        raise ValueError("Expected the full 145,000-caption train split")
    targets = labels(dataset.captions).to(device)
    covered = targets.ne(0).any(dim=1).sum().item()
    if not covered:
        raise ValueError("No usable semantic contrasts")
    # Same membership checks as IFCap without repeatedly scanning the vocabulary.
    dataset.objects_vocabs = set(dataset.objects_vocabs)
    dataset.stopwords = set(dataset.stopwords)
    print(f"Semantic v1: {covered}/{size} train captions with contrasts, "
          f"{targets.size(1)} axes, Gaussian variance {args.noise_variance}, BF16={bf16}", flush=True)
    axes = directions(frozen_clip(device), device)
    model.adapter = SemanticAdapter()
    model.to(device).train()
    opt = torch.optim.AdamW([{"params": model.mapping_network.parameters()},
                             {"params": model.gpt.parameters()},
                             {"params": model.adapter.parameters(), "lr": args.adapter_lr}],
                            lr=args.lr, weight_decay=0., eps=1e-6, fused=gpu)
    schedule = get_linear_schedule_with_warmup(opt, 0 if args.smoke else args.warmup_steps,
                                              args.epochs * batches)
    state = model, opt, schedule, torch.amp.GradScaler("cuda", enabled=False)
    start = restore_epoch(args.resume_state, *state) if args.resume_state else 0
    if not args.smoke and not args.state_dir:
        raise ValueError("Semantic training needs --state_dir for epoch backups")
    for epoch in range(start + 1, args.epochs + 1):
        order = torch.randperm(size)[:batches * args.bs].view(batches, args.bs)
        total = torch.zeros(5, device=device)
        for step, ix in enumerate(order, 1):
            # Use the original entity filtering, random mask, GPT targets and cache.
            batch = collate([dataset[j] for j in ix.tolist()])
            x, ids, y, mask, _, rt = batch
            end = int(mask.sum(1).max().item())
            ids = ids[:, :end-args.continuous_prompt_length].to(device)
            y, mask = y[:, :end].to(device), mask[:, :end].to(device)
            opt.zero_grad(set_to_none=True)
            query, aux, hits, count = train_views(
                model.adapter, x.to(device).float(), targets[ix.to(device)], axes,
                args.noise_variance, args.semantic_margin)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                ce = caption_loss(model, query, ids, y, mask, rt.to(device).float())
            loss = ce + args.semantic_weight * aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if args.smoke:
                grad = model.adapter.delta[-1].weight.grad
                if grad is None or grad.norm().item() <= 0 or not count or not torch.isfinite(loss):
                    raise ValueError("Semantic smoke failed: missing gradient, labels or finite loss")
            opt.step()
            schedule.step()
            total += torch.stack((loss.detach(), ce.detach(), aux.detach(), hits, count))
            if step == 1 or step % 50 == 0 or step == batches:
                mean, caption, semantic, ok, n = total.tolist()
                print(f"Semantic epoch {epoch}/{args.epochs} batch {step}/{batches} "
                      f"loss {mean/step:.5f} CE {caption/step:.5f} rank {semantic/step:.5f} "
                      f"both views correct {ok/max(1,n):.2%} gain {model.adapter.gain().item():.4f}",
                      flush=True)
            if args.smoke:
                print("Smoke passed with adapter gradient", grad.norm().item(), flush=True)
                return
        opt.zero_grad(set_to_none=True)
        if gpu:
            torch.cuda.empty_cache()
        save_epoch(args.state_dir, epoch, mean / batches, *state)


@torch.no_grad()
def diagnostic(rows, raw, adapted, encoder):
    """Validation only, after captions have already been generated."""
    texts = [s for _, _, refs in rows for s in refs]
    owner = torch.tensor([i for i, row in enumerate(rows) for _ in row[2]], device=raw.device)
    vectors = clip_text(encoder, texts, raw.device)
    axes = directions(encoder, raw.device)
    evidence = labels(texts).to(raw.device)
    votes = torch.zeros(len(raw), len(axes), device=raw.device)
    votes.index_add_(0, owner, evidence.float())
    # Require at least two agreeing references and no opposing reference.
    support = torch.zeros_like(votes).index_add_(0, owner, evidence.abs().float())
    valid = (votes.abs() >= 2) & (votes.abs() == support)
    n = int(valid.sum())
    groups = {kind: [j for j, pair in enumerate(PAIRS) if pair[0] == kind]
              for kind in sorted({pair[0] for pair in PAIRS})}
    result = {"images": len(rows), "phrases_with_consensus": n,
              "by_type": {kind: {"pairs": int(valid[:, idx].sum())}
                          for kind, idx in groups.items()}}
    for name, queries in (("raw", raw), ("adapted", adapted)):
        metrics = retrieval_recall(queries, vectors, owner)
        hits = (queries @ axes.T * votes > 0) & valid
        metrics["contrast_accuracy"] = round(100 * hits.sum().item() / n, 4) if n else None
        for kind, idx in groups.items():
            block = result["by_type"][kind]
            total = block["pairs"]
            block[name] = round(100 * hits[:, idx].sum().item() / total, 4) if total else None
        result[name] = metrics
    return result


@torch.inference_mode()
def evaluate(args):
    if not (args.name_of_datasets == "flickr30k" and args.using_image_features and args.k == 5
            and args.K == 3 and args.using_greedy_search and args.entity_filtering
            and args.soft_prompt_first and args.using_hard_prompt and args.clip_model == "ViT-B/32"):
        raise ValueError("Unexpected semantic evaluation flags")
    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.language_model)
    model = ClipCaptionModel(args, gpt_type=args.language_model, soft_prompt_first=True, k=5)
    model.adapter = SemanticAdapter()
    state = torch.load(args.weight_path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state.get("model", state), strict=True)
    del state
    model.to(device).eval()
    source = Path(args.path_of_val_datasets)
    split = {"val_captions": "val", "test_captions": "test"}[source.stem]
    with source.with_name(source.stem + "_ViT-B32.pickle").open("rb") as f:
        rows = pickle.load(f)
    if args.debug:
        rows = rows[:1]
    sentences = json.loads((Path("annotations/retrieved_sentences") / args.retrieved_info).read_bytes())
    entities = json.loads((Path("annotations/retrieved_entity") / args.retrieved_info).read_bytes())
    encoder = frozen_clip(device)
    text = [s for key, _, _ in rows for s in sentences[key][:5]]
    # IFCap uses raw retrieved vectors for cross-attention, normalized queries only.
    rt = torch.cat([encoder.encode_text(clip.tokenize(text[i:i+256], truncate=True).to(device))
                    for i in range(0, len(text), 256)]).float().reshape(len(rows), 5, 512)
    raw = F.normalize(torch.stack([v for _, v, _ in rows]).float().to(device), dim=-1)
    adapted = model.adapter(raw)
    if not torch.isfinite(adapted).all():
        raise ValueError("Non-finite adapted image features")
    out = Path(args.out_path)
    out.mkdir(parents=True, exist_ok=True)
    predictions = []
    for i in range(0, len(rows), 64):
        part = rows[i:i+64]
        hard = [[w for c, w in entities[k] if c >= 3] for k, _, _ in part]
        inputs, lengths = encode(model, tok, adapted[i:i+64], rt[i:i+64], hard, [[] for _ in part])
        generated = greedy(model, tok, inputs, lengths)
        for (k, _, refs), nouns, pred in zip(part, hard, generated, strict=True):
            predictions.append(dict(image_name=k, split=split, captions=refs,
                                    prediction=pred, detected_objects=nouns))
        if i == 0 or len(predictions) == len(rows):
            print(f"Semantic {split}: {len(predictions)}/{len(rows)}", flush=True)
    (out / "flickr30k_generated_captions.json").write_text(json.dumps(predictions), encoding="utf8")
    if split == "val":
        metrics = diagnostic(rows, raw, adapted, encoder)
        (out / "representation.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
        print("Validation representation (diagnostic only):", metrics, flush=True)
