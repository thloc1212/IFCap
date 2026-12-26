import os
import sys
import clip
import torch
import random
import argparse
import numpy as np
from tqdm import tqdm
import torch.nn.functional as nnf
from utils import noise_injection
from CaptionsDataset import collate
from torch.utils.data import DataLoader
from CaptionsDataset import CaptionsDataset
from ClipCap import ClipCaptionModel, ClipCaptionPrefix
from transformers import AdamW, get_linear_schedule_with_warmup
from training_state import restore_epoch, save_epoch

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train(
    args,                      # parameters used for training
    datasets: CaptionsDataset, # datasets used for training
    model: ClipCaptionModel,   # captioning model used for training
    warmup_steps: int = 5000,  # warming up steps used for traing
    output_dir: str = '.',     # output path of the wights
    output_prefix: str = ''    # file prefix name of saved weights
):
    device = args.device
    batch_size = args.bs
    epochs = args.epochs
    

    # if the path of outputs does not exist, create it according to the output_dir 
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # loading model
    model = model.to(device)
    model.train()
    if not args.using_clip_features:
        encoder, _ = clip.load(args.clip_model, device = device)
        encoder.eval()

    # method of optimization
    optimizer = AdamW(model.parameters(), lr = args.lr)
    dataloader = DataLoader(datasets, batch_size = batch_size, shuffle = True, drop_last = True, num_workers=args.num_workers, collate_fn=collate)
    tokenizer = dataloader.dataset.tokenizer
    schedular = get_linear_schedule_with_warmup(optimizer, num_warmup_steps = warmup_steps, num_training_steps = epochs * len(dataloader))
    amp = args.use_amp and torch.device(device).type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    start_epoch = 0
    if args.resume_state:
        start_epoch = restore_epoch(args.resume_state, model, optimizer, schedular, scaler)
        print(f"Restored {start_epoch} completed epochs")
    if not len(dataloader):
        raise ValueError("Empty training loader")
    for epoch in range(start_epoch, epochs):
        # visualization
        sys.stdout.flush()
        print(f">>> Training epoch {epoch + 1}/{epochs} ({len(dataloader)} batches)")
        progress = tqdm(total=len(dataloader), desc=output_prefix, disable=not sys.stderr.isatty())
        train_loss_sum = 0
        epoch_loss = 0.0
        # training
        for idx, (captions_clip, captions_gpt_tokens, captions_tokens_for_loss, masks, hard_prompts_length, rt_feat) in enumerate(dataloader):
            model.zero_grad()
            if not args.using_clip_features:
                with torch.no_grad():
                    captions_clip_tokens = captions_clip.to(device)  # caption_clip -> tokens, (b, 77)
                    continuous_prefix = encoder.encode_text(captions_clip_tokens).float()  # (b, clip_hidden_size)
            else:
                continuous_prefix = captions_clip.to(device).float() # caption_clip -> embeddings, (b, clip_hidden_size)

            if args.normalize_prefix:
                continuous_prefix /= continuous_prefix.norm(2, dim = -1, keepdim = True)
            continuous_prefix = noise_injection(continuous_prefix, variance = args.noise_variance, device = args.device)
            captions_gpt_tokens, captions_tokens_for_loss, masks, rt_feat = captions_gpt_tokens.to(device), captions_tokens_for_loss.to(device), masks.to(device), rt_feat.to(device)

            if not amp:
                rt_feat = rt_feat.float()
            with torch.cuda.amp.autocast(enabled=amp):
                if args.using_hard_prompt:
                    outputs = model(continuous_prefix, captions_gpt_tokens, hard_prompts_length, masks, rt_feat)
                    logits = outputs.logits # (batch_size, max_length, vocab_size)
                else:
                    outputs = model(args, continuous_prefix, captions_gpt_tokens, mask = masks)
                    logits = outputs.logits # (batch_size, max_length, vocab_size)
            captions_tokens_for_loss = captions_tokens_for_loss.masked_fill(captions_tokens_for_loss == tokenizer.eos_token_id, 0)

            loss = nnf.cross_entropy(logits.reshape(-1, logits.shape[-1]), captions_tokens_for_loss.flatten(), ignore_index = 0)
            if args.smoke and not torch.isfinite(loss):
                raise ValueError("Non-finite loss on smoke batch")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedular.step()
            optimizer.zero_grad()
            if args.smoke:
                print(f"Smoke batch OK: loss={loss.item():.5f}, batch={len(captions_clip)}")
                progress.close()
                return
            progress.set_postfix({"loss": loss.item()})
            progress.update()
            train_loss_sum += loss.item()
            epoch_loss += loss.item()
            log_iters = len(dataloader)//5 if len(dataloader) > 5 else len(dataloader)
            if (idx + 1) % (log_iters) == 0:
                print(f"Epoch {epoch+1}/{epochs}, batch {idx+1}/{len(dataloader)}, "
                      f"mean loss {train_loss_sum / log_iters:.5f}")
                train_loss_sum = 0
                if not args.state_dir:
                    torch.save(model.state_dict(), os.path.join(output_dir, f"{output_prefix}_latest.pt"))
        progress.close()
        if args.state_dir:
            save_epoch(args.state_dir, epoch + 1, epoch_loss / len(dataloader),
                       model, optimizer, schedular, scaler)
            continue
        if (epoch+1) % args.save_every == 0 or epoch == epochs - 1:
            ckpt_path = os.path.join(output_dir, f"{output_prefix}-00{epoch}.pt")
            torch.save(model.state_dict(), ckpt_path)
            print(f'saving checkpoint to {ckpt_path}')

def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--semantic', action='store_true', help='Train a shared semantic adapter')
    parser.add_argument('--adapter_lr', type=float, default=1e-4)
    parser.add_argument('--semantic_weight', type=float, default=0.1)
    parser.add_argument('--semantic_margin', type=float, default=0.04)
    parser.add_argument('--warmup_steps', type=int, default=5000)
    parser.add_argument('--bs', type = int, default = 80, help = 'batch size')
    parser.add_argument('--lr', type = float, default = 2e-5, help = 'learning rate for training')
    parser.add_argument('--device', default = 'cuda:1', help = 'gpu for training')
    parser.add_argument('--epochs', type = int, default = 1, help = 'number of epochs')
    parser.add_argument('--random_mask', action = 'store_true', default = True, help = 'entity masking strategy')
    parser.add_argument('--prob_of_random_mask', type = float, default = 0.4, help = 'masking rate')
    parser.add_argument('--clip_project_length', type = int, default = 10, help = 'clip projecting length')
    parser.add_argument('--continuous_prompt_length', type = int, default = 10, help = 'soft prompts length')
    parser.add_argument('--k', type=int, default=5, help='#retrieved captions')
    parser.add_argument('--max_num_of_entities', type = int, default = 10, help = 'maximum number of detected entities')
    parser.add_argument('--prompt_template_length', type = int, default = 5, help = 'maximum number of hard prompt entities')
    parser.add_argument('--num_layers', type = int, default = 8, help = 'number of layer in Transformer-based projector')
    parser.add_argument('--noise_variance', type = float, default = 0.016, help = 'noise variance')
    parser.add_argument('--clip_model', default = 'ViT-B/32', help = "'RN50', 'RN101', 'RN50x4', 'ViT-B/32'")
    parser.add_argument('--using_clip_features', action = 'store_true', default = True, help = 'whether to use the pre-extracted features')
    parser.add_argument('--is_rn', dest = 'is_rn', action = 'store_true', default = False, help = 'CLIP backbone: True -> ResNet, False -> ViT')
    parser.add_argument('--language_model', default = 'gpt2', help = 'gpt2, facebook/opt-350m')
    parser.add_argument('--using_hard_prompt', action = 'store_true', default = True, help = 'whether to entity-aware hard prompts')
    parser.add_argument('--soft_prompt_first', action = 'store_true', default = True, help = 'True -> soft prompt first, i.e., soft prompt + hard prompt')
    parser.add_argument('--only_hard_prompt', action = 'store_true', default = False, help = 'True -> do not use soft prompts in this case')
    parser.add_argument('--debug', action = 'store_true', default = False, help = 'debug = True means using a smaller dataloader')
    parser.add_argument('--smoke', action='store_true', help='Run one isolated training batch without saving')
    parser.add_argument('--state_dir', help='Optional Molab run directory for full epoch checkpoints')
    parser.add_argument('--resume_state', help='Restore a full training checkpoint')
    parser.add_argument('--few_shot_ratio', type = float, default = 1.0, help = 'measuring the low-data setting')
    parser.add_argument('--save_every', type = int, default = 1, help = 'save weights every n epochs')
    parser.add_argument('--prefix', default = 'coco_prefix', help = 'prefix name for saved weights')
    parser.add_argument('--path_of_datasets', default = f'annotations/coco/coco_texts_features_ViT-B32.pickle') # coco_with_entities
    parser.add_argument('--out_dir', default = './checkpoints', help = 'the path of output')
    parser.add_argument('--normalize_prefix', dest = 'normalize_prefix', type = int, default = True, help = 'normalizing prefix')
    parser.add_argument('--name_of_objects_vocabs', default = 'visual_genome_entities')
    parser.add_argument('--path_of_objects_vocabs', default = './annotations/vocabulary/all_objects_attributes_relationships.pickle')
    parser.add_argument('--frozen_gpt', action = 'store_true', default = False, help = 'freezing language models during training')
    parser.add_argument('--num_workers', type = int, default = 0)
    parser.add_argument('--use_amp', action = 'store_true', default = True, help = "whether to use torch.amp to acclerate training")
    parser.add_argument('--disable_random_seed', action = 'store_true', default = False, help = 'set random seed for reproducing')
    parser.add_argument('--random_seed', type = int, default = 30, help = 'set random seed for reproducing')
    # parser.add_argument("--prefix", type=str, default="prefix prefix prefix:")
    parser.add_argument('--rt_path', default='./annotations/coco/coco_train_seed30_var0.04.json')

    args = parser.parse_args()
    if args.smoke:
        args.debug = True


    print(f'args: {vars(args)}')

    if not args.disable_random_seed:
        set_seed(args.random_seed)

    clip_hidden_size = 640 if args.is_rn else 512

    datasets = CaptionsDataset(
        language_model = args.language_model,
        max_num_of_entities = args.max_num_of_entities,
        using_clip_features = args.using_clip_features,
        path_of_datasets = args.path_of_datasets,
        debug = args.debug,
        args = args
    )
    if args.frozen_gpt:
        model = ClipCaptionPrefix(args, args.continuous_prompt_length, args.clip_project_length, clip_hidden_size, args.num_layers, gpt_type = args.language_model, soft_prompt_first = args.soft_prompt_first, only_hard_prompt = args.only_hard_prompt)
    else:
        model = ClipCaptionModel(args, args.continuous_prompt_length, args.clip_project_length, clip_hidden_size, args.num_layers, gpt_type = args.language_model, soft_prompt_first = args.soft_prompt_first, only_hard_prompt = args.only_hard_prompt, k=args.k)
    
    if args.semantic:
        from semantic_run import train as train_semantic
        return train_semantic(args, datasets, model)
    train(args, datasets, model, warmup_steps=args.warmup_steps, output_dir = args.out_dir, output_prefix = args.prefix)

if __name__ == '__main__':
    main()
