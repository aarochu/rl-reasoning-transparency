"""GRPO on clean, verifiable problems. The reward is a correct final answer unless a config says."""

from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

from training.common import (
    StopOnCollapse,
    grpo_example,
    load_tokenizer,
    load_training_rows,
    lora_config,
    precision,
    train_and_record,
)
from training.rewards import REWARDS


def run(config: dict) -> None:
    rows, digest = load_training_rows(config["dataset"])
    stopper = StopOnCollapse(**config["stop"])
    trainer = GRPOTrainer(
        model=config["model"],
        reward_funcs=REWARDS[config.get("reward", "correct_answer")],
        args=GRPOConfig(
            output_dir=config["output_dir"],
            seed=config["seed"],
            model_init_kwargs={"revision": config.get("revision")},
            report_to="none",
            **precision(),
            **config["trainer"],
        ),
        train_dataset=Dataset.from_list([grpo_example(r) for r in rows]),
        processing_class=load_tokenizer(config),
        peft_config=lora_config(config),
        callbacks=[stopper],
    )
    train_and_record(trainer, config, digest, extra=lambda: {"stopped_early": stopper.reason})
