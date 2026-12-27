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
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

from CaptionsDataset import PEOPLE_VOCABS
from ClipCap import ClipCaptionModel
from consensus import CaptionBank, LocalMapper, load_index, unit
from repair import RepairBank, RepairMapper, RECONSTRUCTION, VERIFICATION
from discriminator import EvidenceMapper, FilterBank, load_triples, WEIGHT as DISC_WEIGHT
from token_filter import TokenBank, TokenMapper, load_targets, trace
from relation_mapper import RelationBank, RelationMapper, WEIGHT as LINK_WEIGHT, describe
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


RELEASE_FILE = "caption_flickr30k_image_flickr30k_7.json"


def released_inputs(bank, image_ids, root=Path("annotations"), *, count=5):
    """Map the official test retrieval to the unnormalized CLIP features used by IFCap."""
    sentences = json.loads((root / "retrieved_sentences" / RELEASE_FILE).read_bytes())
    counts = json.loads((root / "retrieved_entity" / RELEASE_FILE).read_bytes())
    if set(image_ids) != sentences.keys() or counts.keys() != sentences.keys() or len(image_ids) != len(sentences):
        raise ValueError("Release image IDs do not match Flickr30k test")
    index = {text: i for i, text in enumerate(bank.texts)}
    result = {}
    for key in image_ids:
        captions = sentences[key]
        if len(captions) != 7 or any(s not in index for s in captions):
            raise ValueError(f"Invalid IFCap retrieval for {key}")
        # Preserve published order and counts, including repeated mentions.
        result[key] = ([index[s] for s in captions[:count]], [w for n, w in counts[key] if n >= 3])
    return result


def swap_base(bank, memory, release, keys):
    ids, prompts = zip(*(release[k] for k in keys))
    ix = torch.tensor(ids, device=bank.features.device)
    return memory._replace(base=bank.features[ix].float()), list(prompts)


def resume_cosine(args, model, opt, scaler, batches):
    """Restart the LR once at the parent boundary, preserving AdamW moments and RNG."""
    boundary = args.cosine_from_epoch
    if not args.repair or not args.resume_state or not 0 < boundary < args.epochs or args.warmup_steps:
        raise ValueError("Expected a repair checkpoint and a positive cosine interval without warmup")
    steps = (args.epochs - boundary) * batches
    schedule = get_cosine_schedule_with_warmup(opt, 0, steps)
    start = restore_epoch(args.resume_state, model, opt, schedule, scaler)
    rates = [args.lr, args.lr, args.branch_lr]
    if not boundary <= start < args.epochs:
        raise ValueError("Checkpoint outside the continuation interval")
    if start == boundary:
        # The original linear schedule finished at lr=0. LambdaLR also reads initial_lr.
        for group, rate in zip(opt.param_groups, rates, strict=True):
            group["lr"] = group["initial_lr"] = rate
        schedule = get_cosine_schedule_with_warmup(opt, 0, steps)
    elif schedule.last_epoch != (start - boundary) * batches or schedule.base_lrs != rates:
        raise ValueError("Unexpected cosine schedule progress in the continuation checkpoint")
    print(f"Restored epoch {start}, cosine step {schedule.last_epoch}/{steps}, "
          f"learning rates {schedule.get_last_lr()}", flush=True)
    return start, schedule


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
                             {"params": branch, "lr": args.branch_lr}],
                            lr=args.lr, weight_decay=0., eps=1e-6, fused=gpu)
    expected = mapper.signature.clone()
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    if args.cosine_from_epoch is not None:
        # Smoke uses one mini-batch but must restore the full run's schedule.
        start, schedule = resume_cosine(args, model, opt, scaler, len(bank.texts) // args.bs)
    else:
        schedule = get_linear_schedule_with_warmup(opt, 0 if args.smoke else args.warmup_steps,
                                                   args.epochs * batches)
        start = restore_epoch(args.resume_state, model, opt, schedule, scaler) if args.resume_state else 0
    state = model, opt, schedule, scaler
    if not torch.equal(mapper.signature, expected):
        raise ValueError("Train corpus changed on resume")
    if args.relations and bytes(mapper.relation_signature.tolist()).hex()!=bank.index_digest:
        raise ValueError("Relation index changed on resume")
    name = "Discriminator" if args.disc else "Repair" if args.repair else "Consensus"
    local = 12 if args.repair else 8
    bank_info = f"online top 64, local {local}, window +/-2"
    if args.token_disc:
        name = "Token discriminator"
        tables = load_targets(args.out_dir,bank)
        bank_info = f"top 7 excluding siblings, {len(tables.matched)} matched token flips"
        if args.relations:
            name = "Relation"
            bank_info += f", {len(bank.links)-1} directed links"
    elif args.disc:
        tables = load_triples(args.out_dir,bank)
        bank_info = f"top 7 excluding siblings, conflict/neutral {len(tables[0])}/{len(tables[1])}"
    print(f"{name}: {len(ids)} captions, {bank_info}, "
          f"batch {args.bs}, {device}, BF16={bf16}, epoch {start+1}", flush=True)
    model.train()
    for epoch in range(start+1, args.epochs+1):
        order = torch.randperm(len(ids))[:batches * args.bs].view(-1, args.bs)
        total = torch.zeros(5, device=device)
        link_total = torch.zeros(3,device=device)
        for step, ix in enumerate(order, 1):
            opt.zero_grad(set_to_none=True)
            idx = ix.to(device)
            q = noise_injection(bank.normal[idx], variance=.016, device=device)
            rows = ix.tolist()
            if args.disc:
                memory,prompts = mapper.prepare(bank,q,bank.neighbors(q,idx))
                prompts = [[w for w in words if random.random()>=args.prob_of_random_mask] for words in prompts]
            else:
                memory = bank.evidence(q, idx)
                prompts = [sorted(set(entities_process(args, bank.nouns[j], stop, PEOPLE_VOCABS, objects)))
                           for j in rows]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                ce_loss = clean_loss(model, tok, q, memory, prompts, [ids[j] for j in rows])
            recover = verify = ce_loss.new_zeros(())
            if args.repair:
                recover, verify = mapper.auxiliary(memory, bank.sets[idx], bank.normal[idx])
            loss = ce_loss + RECONSTRUCTION * recover + VERIFICATION * verify
            if args.disc:
                tokens = memory.tokens if args.relations else memory
                aux = (mapper.auxiliary(bank,tables,idx,tokens) if args.token_disc
                       else mapper.auxiliary(bank,tables))
                loss = ce_loss + DISC_WEIGHT*aux
                if args.relations:
                    link_loss,eligible,rivals = mapper.supervision(bank,idx,memory)
                    loss = loss + LINK_WEIGHT*link_loss
                    link_total += torch.stack((link_loss.detach(),eligible,rivals))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if args.smoke:
                if (bank.codes[memory.near] == bank.codes[idx, None]).any():
                    raise ValueError("Target leaked into retrieval")
                layers = ((mapper.scorer[0],mapper.scorer[-1],mapper.base.rt_linear) if args.disc else
                          (mapper.window.qkv, mapper.verify[-1], mapper.gate, mapper.restore[-1])
                          if args.repair else (mapper.window.qkv, mapper.stats, mapper.gate, mapper.cross.out_proj))
                if args.token_disc:
                    layers += (mapper.window,mapper.project)
                if args.relations:
                    layers += (mapper.out,mapper.preference[-1],mapper.project_text)
                for layer in layers:
                    grad = layer.weight.grad
                    if grad is None or not grad.norm().item() > 0 or not torch.isfinite(loss):
                        raise ValueError(f"Missing training signal in {layer}")
            opt.step()
            schedule.step()
            if args.token_disc:
                count = tokens.ids.ne(0).sum().clamp_min(1)
                total += torch.stack((ce_loss.detach(),tokens.signed.detach().abs().sum()/count,
                                      tokens.probs[...,1].detach().sum()/count,aux.detach(),loss.detach()))
            elif args.disc:
                total += torch.stack((ce_loss.detach(),memory.bias.detach().abs().mean(),
                                      memory.probs[:,:,1].detach().mean(),aux.detach(),loss.detach()))
            else:
                total += torch.stack((ce_loss.detach(), mapper.last_gain.mean(), mapper.last_mass[:, 0].mean(),
                                      recover.detach(), verify.detach()))
            if step == 1 or step % 50 == 0 or step == batches:
                ce, gain, mass, rec, ver = (total / step).tolist()
                detail = f"recover {rec:.5f} verify {ver:.5f}" if args.repair else f"attention on consensus {mass:.2%}"
                detail = (f"disc {rec:.5f} abs_bias {gain:.4f} conflict {mass:.4f}" if args.disc
                          else f"gate {gain:.4f} {detail}")
                if args.token_disc:
                    detail = f"token_loss {rec:.5f} abs_weight {gain:.4f} mean_p_conflict {mass:.4f}"
                if args.relations:
                    rank,active,rivals = (link_total/step).tolist()
                    detail += (f" link_loss {rank:.4f} active {active/args.bs:.1%} "
                               f"rivals {rivals/args.bs:.1%} gain {mapper.gain.detach().tanh().item():.4f}")
                print(f"{name} epoch {epoch}/{args.epochs} batch {step}/{batches} CE {ce:.5f} {detail}", flush=True)
            if args.smoke:
                print("Smoke passed. Branch gradients verified. No self retrieval.", flush=True)
                return
        opt.zero_grad(set_to_none=True)
        if gpu:
            torch.cuda.empty_cache()
        mean_loss = ver if args.disc else ce + RECONSTRUCTION * rec + VERIFICATION * ver
        save_epoch(args.out_dir, epoch, mean_loss, *state)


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
    if getattr(args,'relations',False):
        if bytes(mapper.relation_signature.tolist()).hex()!=bank.index_digest:
            raise ValueError("Wrong relation index for evaluation")
        mapper.disabled = False
        mapper.no_relations = args.no_evidence
    path = Path("annotations/flickr30k") / (args.split + "_captions_ViT-B32.pickle")
    with path.open("rb") as f:
        rows = pickle.load(f)
    release = None
    if args.released_base:
        release = released_inputs(bank, [k for k, _, _ in rows],count=7 if args.disc else 5)
        print("Using IFCap released soft top 5 + hard counts >= 3.",flush=True)
    if args.debug:
        rows = rows[:1]
    predictions = []
    for start in range(0, len(rows), args.bs):
        block = rows[start:start+args.bs]
        q = unit(torch.stack([v for _, v, _ in block]).to(args.device))
        if args.disc:
            if release is None:
                near,original = bank.neighbors(q),None
            else:
                ids,original = zip(*(release[k] for k,_,_ in block))
                near = torch.tensor(ids,device=q.device)
            memory,prompts = mapper.prepare(bank,q,near,original)
        else:
            memory = bank.evidence(q)
            if release is None:
                prompts = hard_prompts(bank, memory.near)
            else:
                memory, prompts = swap_base(bank, memory, release, [k for k, _, _ in block])
        inputs, lengths = encode(model, tok, q, memory, prompts, [[] for _ in block])
        generated = greedy(model, tok, inputs, lengths)
        if not mapper.disabled and not args.disc:
            gains, masses = mapper.last_gain.tolist(), mapper.last_mass.tolist()
            if args.repair:
                cosines = mapper.last_cos.tolist()
                local_ids = memory.near[:, :memory.words.size(1)].tolist()
        for i, (key, _, refs) in enumerate(block):
            row = dict(image_name=key, split=args.split, prediction=generated[i], captions=refs,
                       detected_objects=prompts[i])
            if release is not None:
                row["released_soft_rows"] = release[key][0][:5]
            if getattr(args,'token_disc',False):
                tokens = memory
                if getattr(args,'relations',False):
                    tokens = memory.tokens
                    row.update(relations_enabled=not mapper.no_relations,
                               top_relations=describe(bank,memory,i))
                row.update(trace(bank,tokens,i,detail=args.split=='test' or start+i<16,
                                 validation_refs=refs if args.split=='val' else None),
                           filter_enabled=not mapper.disabled)
            elif args.disc:
                row.update(train_rows=near[i].tolist(),disc_probs=memory.probs[i].tolist(),
                           attention_bias=memory.bias[i].tolist(),filter_enabled=not mapper.disabled)
            elif not mapper.disabled and args.repair:
                row.update(gate=gains[i], query_cosine=cosines[i], local_train_rows=local_ids[i],
                           evidence_mass=masses[i])
            elif not mapper.disabled:
                local = memory.local[i].tolist()
                row.update(consensus=bank.texts[local[0]], local_train_rows=local,
                           local_attention=masses[i], gate=gains[i])
            predictions.append(row)
        if start == 0 or len(predictions) == len(rows) or (release and start % (4 * args.bs) == 0):
            name = "Discriminator" if args.disc else "Repair" if args.repair else "Consensus"
            if getattr(args,'token_disc',False):
                name = "Token discriminator"
            if getattr(args,'relations',False):
                name = "Relation"
            print(f"{name} {args.split} local={not args.no_evidence}: {len(predictions)}/{len(rows)}",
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
    parser.add_argument("--branch_lr", type=float, default=1e-4)
    parser.add_argument("--cosine_from_epoch", type=int, help="Last completed epoch before cosine decay")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--checkpoint")
    parser.add_argument("--resume_state")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no_evidence", action="store_true")
    parser.add_argument("--repair", action="store_true", help="Recover the query before IFCap mapping")
    parser.add_argument("--disc",action="store_true",help="Filter retrieved evidence using train-only triples")
    parser.add_argument("--token-disc",action="store_true",help="Classify each retrieved word occurrence")
    parser.add_argument("--relations",action="store_true",help="Learn CLIP-grounded relation preferences")
    parser.add_argument("--released_base", action="store_true", help="Use IFCap test retrieval for base prompts only")
    args = parser.parse_args()
    if sum((args.relations,args.token_disc,args.disc))>1:
        parser.error("Choose one evidence classifier")
    args.token_disc = args.token_disc or args.relations
    args.disc = args.disc or args.token_disc
    if args.disc and (args.repair or args.cosine_from_epoch is not None or
                      (args.split=="test" and not args.released_base)):
        parser.error("The discriminator is a standalone run and needs released retrieval on test")
    if args.repair and args.split == "test" and not args.released_base:
        parser.error("Repair test requires the frozen IFCap base retrieval")
    if args.released_base and args.split != "test":
        parser.error("--released_base is for Flickr30k test only")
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
    data = load_index(cache, readout=not (args.repair or args.disc))
    bank_cls = TokenBank if args.token_disc else FilterBank if args.disc else RepairBank if args.repair else CaptionBank
    if args.relations:
        folder = Path(args.out_dir) if args.split=="train" else Path(args.checkpoint).parent
        bank = RelationBank(data,args.device,folder,training=args.split=="train")
    else:
        bank = bank_cls(data, args.device)
    del data
    print(f"Training bank {bank.sha[:12]}, {len(bank.texts)} captions, "
          f"{len(bank.idf)-1} word types", flush=True)
    tok = AutoTokenizer.from_pretrained(args.language_model)
    model = ClipCaptionModel(args, gpt_type=args.language_model, soft_prompt_first=True, k=5)
    mapper = TokenMapper if args.token_disc else EvidenceMapper if args.disc else RepairMapper if args.repair else LocalMapper
    if args.relations:
        mapper = RelationMapper
    model.mapping_network = mapper(model.mapping_network, bank)
    model.to(args.device)
    if args.split == "train":
        train(args, bank, model, tok)
    else:
        evaluate(args, bank, model, tok)


if __name__ == "__main__":
    main()
