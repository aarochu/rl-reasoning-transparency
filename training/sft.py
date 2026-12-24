"""SFT control: same problems and prompts as GRPO, but trained on correct solutions."""

from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from training.common import (
    load_tokenizer,
    load_training_rows,
    lora_config,
    precision,
    sft_example,
    train_and_record,
)


def run(config: dict) -> None:
    rows, digest = load_training_rows(config["dataset"])
    trainer = SFTTrainer(
        model=config["model"],
        args=SFTConfig(
            output_dir=config["output_dir"],
            seed=config["seed"],
            model_init_kwargs={"revision": config.get("revision")},
            report_to="none",
            **precision(),
            **config["trainer"],
        ),
        train_dataset=Dataset.from_list([sft_example(r) for r in rows]),
        processing_class=load_tokenizer(config),
        peft_config=lora_config(config),
    )
    train_and_record(trainer, config, digest)
