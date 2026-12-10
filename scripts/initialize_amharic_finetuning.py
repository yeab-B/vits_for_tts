"""Initialize Amharic VITS training: from scratch, pretrained fine-tuning, or resume."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import utils
from languages import get_language
from models import MultiPeriodDiscriminator, SynthesizerTrn


def _latest_ckpt(model_dir: Path, pattern: str) -> Path | None:
    files = glob.glob(str(model_dir / pattern))
    if not files:
        return None
    files.sort(key=lambda f: int("".join(filter(str.isdigit, os.path.basename(f))) or "0"))
    return Path(files[-1])


def initialize_training(
    config_path: Path,
    model_dir: Path,
    mode: str = "auto",
    pretrained_g: Path | None = None,
    pretrained_d: Path | None = None,
    language_code: str = "am",
) -> dict[str, Any]:
    hps = utils.get_hparams_from_file(str(config_path))
    lang = get_language(language_code)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Save resolved config snapshot for train.py / train_ms.py
    (model_dir / "config.json").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")

    existing_g = _latest_ckpt(model_dir, "G_*.pth")
    existing_d = _latest_ckpt(model_dir, "D_*.pth")

    if mode == "auto":
        if existing_g is not None and existing_d is not None:
            mode = "resume"
        elif pretrained_g is not None and pretrained_g.is_file():
            mode = "finetune"
        else:
            mode = "scratch"

    if mode == "resume":
        if existing_g is None or existing_d is None:
            raise FileNotFoundError(f"Cannot resume: missing G_*.pth or D_*.pth in {model_dir}")
        return {
            "mode": "resume",
            "model_dir": str(model_dir),
            "g_checkpoint": str(existing_g),
            "d_checkpoint": str(existing_d),
        }

    net_g = SynthesizerTrn(
        lang.vocab_size,
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=getattr(hps.data, "n_speakers", 0),
        **dict(hps.model),
    )
    net_d = MultiPeriodDiscriminator(hps.model.use_spectral_norm)

    if mode == "scratch":
        return {
            "mode": "scratch",
            "model_dir": str(model_dir),
            "vocab_size": lang.vocab_size,
            "n_speakers": getattr(hps.data, "n_speakers", 0),
            "message": "Initialized fresh Amharic VITS weights for training from scratch.",
        }

    if mode == "finetune":
        if pretrained_g is None or not pretrained_g.is_file():
            raise FileNotFoundError(f"Pretrained generator checkpoint not found: {pretrained_g}")

        ckpt_g = torch.load(str(pretrained_g), map_location="cpu", weights_only=False)
        saved_g = ckpt_g.get("model", ckpt_g)
        target_g = net_g.state_dict()

        matched, shape_mismatched, missing_in_ckpt = [], [], []
        new_state_g = {}
        for k, v in target_g.items():
            if k not in saved_g:
                missing_in_ckpt.append(k)
                new_state_g[k] = v
            elif saved_g[k].shape == v.shape:
                matched.append(k)
                new_state_g[k] = saved_g[k]
            else:
                shape_mismatched.append({"key": k, "saved": list(saved_g[k].shape), "target": list(v.shape)})
                # Safely initialize mismatched embedding layers (e.g., enc_p.emb.weight, emb_g.weight)
                if k == "enc_p.emb.weight":
                    init_w = torch.empty_like(v)
                    torch.nn.init.normal_(init_w, 0.0, hps.model.hidden_channels ** -0.5)
                    n_copy = min(saved_g[k].shape[0], v.shape[0])
                    if saved_g[k].shape[1] == v.shape[1]:
                        init_w[:n_copy] = saved_g[k][:n_copy]
                    new_state_g[k] = init_w
                else:
                    new_state_g[k] = v

        net_g.load_state_dict(new_state_g)
        optim_g = torch.optim.AdamW(net_g.parameters(), hps.train.learning_rate, betas=hps.train.betas, eps=hps.train.eps)
        utils.save_checkpoint(net_g, optim_g, hps.train.learning_rate, 1, str(model_dir / "G_0.pth"))

        d_status = "fresh"
        if pretrained_d is not None and pretrained_d.is_file():
            ckpt_d = torch.load(str(pretrained_d), map_location="cpu", weights_only=False)
            saved_d = ckpt_d.get("model", ckpt_d)
            net_d.load_state_dict(saved_d, strict=False)
            d_status = str(pretrained_d)
        optim_d = torch.optim.AdamW(net_d.parameters(), hps.train.learning_rate, betas=hps.train.betas, eps=hps.train.eps)
        utils.save_checkpoint(net_d, optim_d, hps.train.learning_rate, 1, str(model_dir / "D_0.pth"))

        return {
            "mode": "finetune",
            "model_dir": str(model_dir),
            "pretrained_g": str(pretrained_g),
            "pretrained_d": d_status,
            "matched_params": len(matched),
            "shape_mismatched": shape_mismatched,
            "missing_in_ckpt": missing_in_ckpt,
        }

    raise ValueError(f"Unknown initialization mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize Amharic VITS training.")
    parser.add_argument("-c", "--config", type=Path, default=Path("configs/amharic_base.json"))
    parser.add_argument("-m", "--model", type=str, default="amharic_base")
    parser.add_argument("--mode", choices=["auto", "scratch", "finetune", "resume"], default="auto")
    parser.add_argument("--pretrained-g", type=Path, default=None)
    parser.add_argument("--pretrained-d", type=Path, default=None)
    parser.add_argument("--language", type=str, default="am")
    args = parser.parse_args()

    result = initialize_training(
        config_path=args.config,
        model_dir=Path("logs") / args.model,
        mode=args.mode,
        pretrained_g=args.pretrained_g,
        pretrained_d=args.pretrained_d,
        language_code=args.language,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
