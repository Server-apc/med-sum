"""
LoRA fine-tuning of BioBART-v2-large on the Claude-authored TALE references.

  python -m tale.train_lora --run lora_lag            # with lexicon term hints (full TALE)
  python -m tale.train_lora --run lora_plain --no_hints   # ablation: same data, no hints

Only the LoRA adapters (~1-2% of parameters) are trained, so a run fits an 8 GB Pascal GPU
and the adapter can be merged back for CPU-only inference (tale.pipeline).
"""

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          EarlyStoppingCallback, Seq2SeqTrainer, Seq2SeqTrainingArguments)

from tale.lexicon import Lexicon
from tale.modeling import build_input

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("tale.train")


def load_pairs(split, lexicon, tokenizer, max_src):
    reports = {json.loads(l)["uid"]: json.loads(l) for l in open(ROOT / "data/reports_split.jsonl")}
    refs = [json.loads(l) for l in open(ROOT / "gold/references.jsonl")]
    rows = []
    for r in refs:
        if r["split"] != split:
            continue
        src = reports[r["uid"]]["source"]
        rows.append({"uid": r["uid"], "input": build_input(src, tokenizer, lexicon, max_src),
                     "target": r["explanation"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="lora_lag")
    ap.add_argument("--base", default="GanjinZero/biobart-v2-large")
    ap.add_argument("--no_hints", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max_src", type=int, default=1024)
    ap.add_argument("--max_tgt", type=int, default=320)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out_dir = ROOT / "models" / a.run
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out_dir / "train.log")])
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(a.base)
    lexicon = None if a.no_hints else Lexicon.load(ROOT / "lexicon/tale_lexicon.json")
    train = load_pairs("train", lexicon, tok, a.max_src)
    val = load_pairs("val", lexicon, tok, a.max_src)
    log.info("train=%d val=%d hints=%s", len(train), len(val), not a.no_hints)
    log.info("example input:\n%s", train[0]["input"][-700:])

    model = AutoModelForSeq2SeqLM.from_pretrained(a.base)
    model.config.use_cache = False
    lcfg = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    if torch.cuda.is_available():
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    def tokenize(b):
        enc = tok(b["input"], max_length=a.max_src, truncation=True)
        enc["labels"] = tok(text_target=b["target"], max_length=a.max_tgt, truncation=True)["input_ids"]
        return enc

    tr = Dataset.from_list(train).map(tokenize, batched=True, remove_columns=["uid", "input", "target"])
    va = Dataset.from_list(val).map(tokenize, batched=True, remove_columns=["uid", "input", "target"])

    args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir / "ckpt"), num_train_epochs=a.epochs, learning_rate=a.lr,
        lr_scheduler_type="cosine", warmup_steps=max(1, int(0.05 * a.epochs * len(train) // (a.batch * a.accum))), weight_decay=0.01, label_smoothing_factor=0.1,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.accum, eval_strategy="epoch", save_strategy="epoch",
        logging_steps=20, save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False, report_to="none",
        seed=a.seed, dataloader_num_workers=0)
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=tr, eval_dataset=va,
                             data_collator=DataCollatorForSeq2Seq(tok, model=model), processing_class=tok,
                             callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
    trainer.train()

    model.save_pretrained(out_dir / "adapter")
    tok.save_pretrained(out_dir / "adapter")
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged.save_pretrained(out_dir / "merged")
    tok.save_pretrained(out_dir / "merged")
    json.dump({"args": vars(a), "log_history": trainer.state.log_history},
              open(out_dir / "train_summary.json", "w"), indent=1)
    log.info("saved adapter + merged model to %s", out_dir)


if __name__ == "__main__":
    main()
