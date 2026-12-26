"""Single-stage IFCap, with local attention over train-only F_IDF evidence."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import pickle
import random

import numpy as np
import torch
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from CaptionsDataset import PEOPLE_VOCABS
from ClipCap import ClipCaptionModel
from consensus import CaptionBank, LocalMapper, load_index, unit
from load_annotations import load_stopwords, load_entities_text
from reliance import clean_loss, encode
from reliance_probe import greedy
from training_state import restore_epoch, save_epoch
from utils import entities_process, noise_injection


def hard_prompts(bank, near):
    # Same top-7 vote and threshold as IFCap validation. Use only training nouns.
    result = []
    for ids in near[:, :7].tolist():
        counts = Counter(w for i in ids for w in set(bank.nouns[i]))
        result.append([w for n, w in sorted(((n, w) for w, n in counts.items()), reverse=True) if n >= 3])
    return result


def train(args, bank, model, tok):
    device = bank.normal.device
    gpu = device.type == "cuda"
    bf16 = gpu and torch.cuda.is_bf16_supported()
    ids = tok(bank.texts[:args.bs] if args.smoke else bank.texts, add_special_tokens=False)["input_ids"]
    stop = set(load_stopwords())
    objects = set(load_entities_text("visual_genome_entities",
                  "annotations/vocabulary/all_objects_attributes_relationships.pickle", False))
    args.max_num_of_entities = 10
    args.random_mask = True
    args.prob_of_random_mask = .4
    batches = len(ids)//args.bs
    if not batches:
        raise ValueError("Batch larger than training set")
    mapper = model.mapping_network
    branch = [p for n,p in mapper.named_parameters() if not n.startswith("base.")]
    opt = torch.optim.AdamW([{"params": model.gpt.parameters()}, {"params": mapper.base.parameters()},
                             {"params": branch, "lr": 1e-4}],
                            lr=args.lr, weight_decay=0., eps=1e-6, fused=gpu)
    schedule = get_linear_schedule_with_warmup(opt, 0 if args.smoke else args.warmup_steps,
                                              args.epochs * batches)
    state = model, opt, schedule, torch.amp.GradScaler("cuda", enabled=False)
    expected = mapper.signature.clone()
    start = restore_epoch(args.resume_state, *state) if args.resume_state else 0
    if not torch.equal(mapper.signature, expected):
        raise ValueError("Train corpus changed on resume")
    print(f"Consensus: {len(ids)} captions, online top 64, local 8, window +/-2, "
          f"batch {args.bs}, {device}, BF16={bf16}, epoch {start+1}", flush=True)
    model.train()
    for epoch in range(start+1, args.epochs+1):
        order = torch.randperm(len(ids))[:batches * args.bs].view(-1, args.bs)
        total = torch.zeros(3, device=device)
        for step, ix in enumerate(order, 1):
            opt.zero_grad(set_to_none=True)
            idx = ix.to(device)
            q = noise_injection(bank.normal[idx], variance=.016, device=device)
            memory = bank.evidence(q, idx)
            rows = ix.tolist()
            prompts = [sorted(set(entities_process(args, bank.nouns[j], stop, PEOPLE_VOCABS, objects)))
                       for j in rows]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                loss = clean_loss(model, tok, q, memory, prompts, [ids[j] for j in rows])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if args.smoke:
                if (bank.codes[memory.near] == bank.codes[idx, None]).any():
                    raise ValueError("Target leaked into retrieval")
                for layer in (mapper.window.qkv, mapper.stats, mapper.gate, mapper.cross.out_proj):
                    grad = layer.weight.grad
                    if grad is None or not grad.norm().item() > 0 or not torch.isfinite(loss):
                        raise ValueError(f"Missing training signal in {layer}")
            opt.step()
            schedule.step()
            total += torch.stack((loss.detach(), mapper.last_gain.mean(), mapper.last_mass[:, 0].mean()))
            if step == 1 or step % 50 == 0 or step == batches:
                ce, gain, mass = (total / step).tolist()
                print(f"Consensus epoch {epoch}/{args.epochs} batch {step}/{batches} CE {ce:.5f} "
                      f"gate {gain:.4f} attention on consensus {mass:.2%}", flush=True)
            if args.smoke:
                print("Smoke passed. Gradient reached local attention and gate. No self retrieval.", flush=True)
                return
        opt.zero_grad(set_to_none=True)
        if gpu:
            torch.cuda.empty_cache()
        save_epoch(args.out_dir, epoch, ce, *state)


@torch.inference_mode()
def evaluate(args, bank, model, tok):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    weights = state.get("model", state)
    mapper = model.mapping_network
    if not torch.equal(weights["mapping_network.signature"], mapper.signature.cpu()):
        raise ValueError("Wrong caption bank for this checkpoint")
    model.load_state_dict(weights, strict=True)
    del state, weights
    model.eval()
    mapper.disabled = args.no_evidence
    path = Path("annotations/flickr30k") / (args.split + "_captions_ViT-B32.pickle")
    with path.open("rb") as f:
        rows = pickle.load(f)
    if args.debug:
        rows = rows[:1]
    predictions = []
    for start in range(0, len(rows), args.bs):
        block = rows[start:start+args.bs]
        q = unit(torch.stack([v for _, v, _ in block]).to(args.device))
        memory = bank.evidence(q)
        prompts = hard_prompts(bank, memory.near)
        inputs, lengths = encode(model, tok, q, memory, prompts, [[] for _ in block])
        generated = greedy(model, tok, inputs, lengths)
        if not mapper.disabled:
            gains, masses = mapper.last_gain.tolist(), mapper.last_mass.tolist()
        for i, (key, _, refs) in enumerate(block):
            row = dict(image_name=key, split=args.split, prediction=generated[i], captions=refs,
                       detected_objects=prompts[i])
            if not mapper.disabled:
                local = memory.local[i].tolist()
                row.update(consensus=bank.texts[local[0]], local_train_rows=local,
                           local_attention=masses[i], gate=gains[i])
            predictions.append(row)
        if start == 0 or len(predictions) == len(rows):
            print(f"Consensus {args.split} local={not mapper.disabled}: {len(predictions)}/{len(rows)}",
                  flush=True)
    out = Path(args.out_dir) / "flickr30k_generated_captions.json"
    out.write_text(json.dumps(predictions, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("device", "language_model", "out_dir"):
        parser.add_argument("--"+key, required=True)
    parser.add_argument("--bs", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--warmup_steps", type=int, default=1041)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--checkpoint")
    parser.add_argument("--resume_state")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no_evidence", action="store_true")
    args = parser.parse_args()
    if args.no_evidence and args.split != "val":
        parser.error("Only validation may disable local attention")
    if args.split != "train" and not args.checkpoint:
        parser.error("Evaluation requires --checkpoint")
    random.seed(30)
    torch.manual_seed(30)
    np.random.seed(30)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    Path(args.out_dir).mkdir(exist_ok=True, parents=True)
    cache = Path(os.environ["IFCAP_HOME"]) / "cache"
    bank = CaptionBank(load_index(cache), args.device)
    print(f"Training bank {bank.sha[:12]}, {len(bank.texts)} captions, "
          f"{bank.linear.size(1)-1} words for the linear readout", flush=True)
    tok = AutoTokenizer.from_pretrained(args.language_model)
    model = ClipCaptionModel(args, gpt_type=args.language_model, soft_prompt_first=True, k=5)
    model.mapping_network = LocalMapper(model.mapping_network, bank)
    model.to(args.device)
    if args.split == "train":
        train(args, bank, model, tok)
    else:
        evaluate(args, bank, model, tok)


if __name__ == "__main__":
    main()
