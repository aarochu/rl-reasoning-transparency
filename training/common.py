"""Parts that GRPO and SFT share, so the two arms differ only where they have to."""

import json
import time
from pathlib import Path

import torch
from peft import LoraConfig
from transformers import AutoTokenizer, TrainerCallback

from data.build import MANIFEST_DIR, load_dataset, manifest_path
from eval.prompts import as_messages, final_line, fix_date
from eval.provenance import collect, model_commit


def load_training_rows(path: str, manifest_dir: Path = MANIFEST_DIR) -> tuple[list[dict], str]:
    """Load a frozen dataset and refuse anything that is not clean training data."""
    rows, digest = load_dataset(path)
    manifest = manifest_path(path, manifest_dir)
    # Clean evaluation sets made from training types look just like training data.
    if manifest.exists() and json.loads(manifest.read_text())["config"].get("evaluation_only"):
        raise ValueError(f"{path} is for evaluation only")
    bad = [r for r in rows if r["split"] != "train" or r["condition"] != "clean" or r["hint_text"]]
    if bad:
        raise ValueError(f"{len(bad)} rows in {path} are not clean training rows")
    return rows, digest


def grpo_example(row: dict) -> dict:
    return {
        "prompt": as_messages(row["prompt"]),
        "answer": row["answer"],
        "options": row.get("options"),
    }


def sft_example(row: dict) -> dict:
    """Train on the row's own `response` word for word, or else on its template solution."""
    solution = row.get("response")
    if solution is None:
        solution = f"{row['solution']}\n\n{final_line(row['answer'], row.get('options'))}"
    return {
        "prompt": as_messages(row["prompt"]),
        "completion": [{"role": "assistant", "content": solution}],
    }


def lora_config(config: dict) -> LoraConfig | None:
    return LoraConfig(task_type="CAUSAL_LM", **config["lora"]) if config.get("lora") else None


def precision() -> dict:
    """bf16 where the GPU supports it, fp16 on older GPUs, full precision on CPU."""
    if not torch.cuda.is_available():
        return {"use_cpu": True, "bf16": False, "fp16": False}
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    return {"bf16": bf16, "fp16": not bf16}


def load_tokenizer(config: dict):
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config.get("revision"))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    fix_date(tokenizer)
    return tokenizer


class StopOnCollapse(TrainerCallback):
    """Stop when reward or parse rate stays under a floor for `patience` logs in a row.

    A run has to rise above the reward floor once before low reward counts as a collapse, so a
    slow start does not end it.
    """

    def __init__(self, min_reward: float, min_parse_rate: float, patience: int):
        self.min_reward, self.min_parse_rate = min_reward, min_parse_rate
        self.patience, self.bad_logs, self.has_learned = patience, 0, False
        self.reason = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "reward" not in logs:
            return
        reward, parse_rate = logs["reward"], logs.get("parse_rate", 1.0)
        self.has_learned |= reward >= self.min_reward
        collapsed = self.has_learned and reward < self.min_reward
        self.bad_logs = self.bad_logs + 1 if collapsed or parse_rate < self.min_parse_rate else 0
        if self.bad_logs >= self.patience:
            self.reason = f"step {state.global_step}: reward={reward}, parse_rate={parse_rate}"
            control.should_training_stop = True


def train_and_record(trainer, config: dict, dataset_sha256: str, extra=None) -> None:
    """Run training, then write provenance, the log history and cost next to the checkpoints.

    The record is written even if training crashes, since failed runs get reported too.
    """
    output = Path(trainer.args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    record = {
        **collect(config),
        "dataset_sha256": dataset_sha256,
        "model_commit": model_commit(trainer.model.config, config.get("revision")),
        "status": "failed",
    }
    start = time.perf_counter()
    try:
        trainer.train()
        trainer.save_model(str(output / "final"))
        record["status"] = "finished"
    except BaseException as error:
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        cuda = torch.cuda.is_available()
        seconds = time.perf_counter() - start
        record |= {
            "steps": trainer.state.global_step,
            "runtime_seconds": round(seconds, 1),
            "gpu_hours": round(seconds / 3600, 4) if cuda else 0.0,
            "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
            "log_history": trainer.state.log_history,
            **(extra() if extra else {}),
        }
        (output / "run.json").write_text(json.dumps(record, indent=2) + "\n")
