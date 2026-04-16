#!/usr/bin/env python3
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import torch
from diffusers import StableDiffusionPipeline

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
RECE_ROOT = os.path.join(REPO_ROOT, "RECE")
if RECE_ROOT not in sys.path:
    sys.path.insert(0, RECE_ROOT)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from RECE.erase_methods import edit_model_adversarial
from RECE.utils.embedding_calculation import close_form_emb, close_form_emb_regzero
from src.utils import seed_everything


def parse_target_list(raw_text):
    return [item.strip() for item in raw_text.split(";") if item.strip()]


def parse_optional_list(raw_text, expected_len):
    values = [item.strip() for item in raw_text.split(";")]
    if len(values) == 1:
        values = values * expected_len
    if len(values) != expected_len:
        raise ValueError(
            f"length mismatch: expected {expected_len}, but got {len(values)} from {raw_text!r}"
        )
    return values


def parse_old_target_list(raw_text, expected_len):
    if raw_text is None:
        return [None] * expected_len

    values = [item.strip() for item in raw_text.split(";")]
    if len(values) == 1:
        values = values * expected_len
    if len(values) != expected_len:
        raise ValueError(
            f"length mismatch: expected {expected_len}, but got {len(values)} from {raw_text!r}"
        )

    parsed = []
    for item in values:
        if item.lower() == "none":
            parsed.append(None)
        else:
            parsed.append(item)
    return parsed


def load_retain_texts(csv_path, column_name, prepend_uncond=True):
    retain_texts = [""] if prepend_uncond else []
    if not csv_path:
        return retain_texts

    df = pd.read_csv(csv_path)
    if "id" not in df.columns or column_name not in df.columns:
        raise ValueError(f"{csv_path} must contain columns: id, {column_name}")

    df = df.sort_values("id").copy()
    df[column_name] = df[column_name].fillna("").astype(str).str.strip()
    df_retain = df[df["id"].between(201, 600)]
    retain_concepts = [x for x in df_retain[column_name].tolist() if x]
    retain_texts.extend(retain_concepts)
    return retain_texts


def load_pipeline(sd_ckpt, device, torch_dtype, edit_ckpt=None):
    pipe = StableDiffusionPipeline.from_pretrained(sd_ckpt, torch_dtype=torch_dtype)
    pipe.safety_checker = None
    pipe.feature_extractor = None
    pipe.vae = None
    pipe = pipe.to(device)

    if edit_ckpt:
        if not os.path.exists(edit_ckpt):
            raise FileNotFoundError(f"edit checkpoint not found: {edit_ckpt}")
        print(f"[INFO] Loading previous edit: {edit_ckpt}")
        prev_state = torch.load(edit_ckpt, map_location="cpu")
        pipe.unet.load_state_dict(prev_state, strict=False)

    return pipe


def build_new_embeddings(pipe, guide_concepts, device):
    new_embeddings = []
    for guide_text in guide_concepts:
        guide_ids = pipe.tokenizer(
            guide_text,
            padding="max_length",
            max_length=pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)
        guide_embedding = pipe.text_encoder(guide_ids)[0]
        new_embeddings.append(guide_embedding[0])
    return new_embeddings


def build_adv_embeddings(args, pipe, pipe_ref, target_concepts, old_target_concepts):
    adv_embeddings = []
    for concept, old_target in zip(target_concepts, old_target_concepts):
        if args.emb_computing == "close_surrogatereg":
            _, adv_embedding = close_form_emb(
                pipe,
                pipe_ref,
                concept,
                with_to_k=True,
                save_path=None,
                old_target_concept=None,
                regeular_scale=args.regular_scale,
                seed=args.seed,
                reg_item=args.reg_item,
            )
        elif args.emb_computing == "close_standardreg":
            _, adv_embedding = close_form_emb(
                pipe,
                pipe_ref,
                concept,
                with_to_k=True,
                save_path=None,
                old_target_concept=old_target,
                regeular_scale=args.regular_scale,
                seed=args.seed,
                reg_item=args.reg_item,
            )
        elif args.emb_computing == "close_regzero":
            _, adv_embedding = close_form_emb_regzero(
                pipe,
                pipe_ref,
                concept,
                with_to_k=True,
                save_path=None,
                regeular_scale=args.regular_scale,
                seed=args.seed,
            )
        else:
            raise NotImplementedError(f"unsupported emb_computing: {args.emb_computing}")

        adv_embeddings.append(adv_embedding[0])
    return adv_embeddings


def main():
    parser = argparse.ArgumentParser(
        prog="TrainRECEInstance",
        description="RECE sequential instance editing entrypoint",
    )
    parser.add_argument(
        "--sd_ckpt",
        type=str,
        default="/home/lzh/xpz/model_weight/SD/models--CompVis--stable-diffusion-v1-4/snapshots/133a221b8aa7292a167afc5127cb63fb5005638b",
    )
    parser.add_argument("--edit_ckpt", type=str, default=None)
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument("--target_concepts", type=str, required=True)
    parser.add_argument("--guide_concepts", type=str, default=" ")
    parser.add_argument("--old_target_concepts", type=str, default=None)
    parser.add_argument("--retain_path", type=str, default=None)
    parser.add_argument("--heads", type=str, default="concept")
    parser.add_argument("--technique", type=str, default="replace")
    parser.add_argument(
        "--emb_computing",
        type=str,
        default="close_regzero",
        choices=["close_standardreg", "close_surrogatereg", "close_regzero"],
    )
    parser.add_argument("--reg_item", type=str, default="1st", choices=["1st", "2nd", "both"])
    parser.add_argument("--regular_scale", type=float, default=1e-3)
    parser.add_argument("--erase_scale", type=float, default=1.0)
    parser.add_argument("--preserve_scale", type=float, default=0.1)
    parser.add_argument("--lamb", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", type=str, default="float32", choices=["float16", "float32"])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--prepend_uncond_retain", action="store_true")
    parser.add_argument("--no_prepend_uncond_retain", action="store_false", dest="prepend_uncond_retain")
    parser.set_defaults(prepend_uncond_retain=True)
    args = parser.parse_args()

    device = args.device
    torch_dtype = torch.float16 if args.dtype == "float16" else torch.float32

    seed_everything(args.seed, deterministic=True)

    target_concepts = parse_target_list(args.target_concepts)
    if not target_concepts:
        raise ValueError("empty target_concepts")

    guide_concepts = parse_optional_list(args.guide_concepts, len(target_concepts))
    old_target_concepts = parse_old_target_list(args.old_target_concepts, len(target_concepts))
    retain_texts = load_retain_texts(
        args.retain_path,
        args.heads,
        prepend_uncond=args.prepend_uncond_retain,
    )

    print(f"[INFO] target_concepts: {target_concepts}")
    print(f"[INFO] guide_concepts: {guide_concepts}")
    print(f"[INFO] old_target_concepts: {old_target_concepts}")
    print(f"[INFO] retain_texts: {len(retain_texts)} items")

    pipe = load_pipeline(args.sd_ckpt, device, torch_dtype, edit_ckpt=args.edit_ckpt)
    pipe_ref = load_pipeline(args.sd_ckpt, device, torch_dtype, edit_ckpt=args.edit_ckpt)

    new_embeddings = build_new_embeddings(pipe, guide_concepts, device)
    adv_embeddings = build_adv_embeddings(args, pipe, pipe_ref, target_concepts, old_target_concepts)

    pipe = edit_model_adversarial(
        pipe,
        adv_embeddings,
        new_embeddings,
        retain_texts,
        technique=args.technique,
        preserve_scale=args.preserve_scale,
        erase_scale=args.erase_scale,
        lamb=args.lamb,
    )

    os.makedirs(args.save_path, exist_ok=True)
    save_file = os.path.join(args.save_path, "weight.pt")
    torch.save(pipe.unet.state_dict(), save_file)
    print(f"[DONE] Saved {save_file}")


if __name__ == "__main__":
    main()
