"""QLoRA / LoRA fine-tuning pipeline for Qwen2.5-1.5B-Instruct patient parsing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.models.prepare_qlora_data import SFT_OUT

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_OUT = Path("models/qwen-patient-parser-lora")


class SFTDataset(Dataset):
    """Tokenized causal-LM dataset masking prompt tokens with -100."""

    def __init__(self, rows: list[dict[str, str]], tokenizer, max_len: int = 256) -> None:
        self.samples: list[dict[str, torch.Tensor]] = []
        for row in rows:
            prompt = f"{row['instruction']}\nNote: {row['input']}\nJSON: "
            full = f"{prompt}{row['output']}{tokenizer.eos_token or ''}"
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            encoded = tokenizer(
                full,
                truncation=True,
                max_length=max_len,
                padding="max_length",
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].squeeze(0)
            attention_mask = encoded["attention_mask"].squeeze(0)
            labels = input_ids.clone()
            labels[: min(len(prompt_ids), max_len)] = -100
            labels[attention_mask == 0] = -100
            self.samples.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.samples[idx]


def build_lora_model(
    base_model_name: str = DEFAULT_BASE_MODEL,
    r: int = 8,
    lora_alpha: int = 16,
    use_4bit: bool | None = None,
):
    """Load base causal LM (with 4-bit NF4 QLoRA on CUDA if available) and wrap with LoRA."""
    if use_4bit is None:
        use_4bit = torch.cuda.is_available()

    kwargs: dict[str, object] = {}
    if use_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        kwargs["device_map"] = "auto"
    else:
        kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(base_model_name, **kwargs)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    peft_model = get_peft_model(model, lora_cfg)
    return peft_model


def train_qlora(
    data_path: Path = SFT_OUT,
    base_model: str = DEFAULT_BASE_MODEL,
    output_dir: Path = ADAPTER_OUT,
    epochs: int = 3,
    batch_size: int = 2,
    lr: float = 2e-4,
) -> list[float]:
    """Fine-tune LoRA adapter on SFT JSONL data and log run metrics to MLflow."""
    rows = [json.loads(line) for line in data_path.read_text().splitlines() if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = build_lora_model(base_model)
    device = next(model.parameters()).device
    loader = DataLoader(SFTDataset(rows, tokenizer), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )

    losses: list[float] = []
    model.train()
    for _ in range(epochs):
        total = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(out.loss.item()) * len(batch["input_ids"])
        losses.append(total / max(len(rows), 1))

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    mlflow.set_experiment("clinicaltrial-navigator-qlora")
    with mlflow.start_run(run_name="qwen2.5-1.5b-qlora-patient-parser"):
        mlflow.log_params(
            {
                "base_model": base_model,
                "lora_r": 8,
                "lora_alpha": 16,
                "epochs": epochs,
                "lr": lr,
                "n_examples": len(rows),
                "cuda_4bit": torch.cuda.is_available(),
            }
        )
        mlflow.log_metric("final_sft_loss", losses[-1])
    return losses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    losses = train_qlora(base_model=args.base_model, epochs=args.epochs)
    print(f"Saved LoRA adapter to {ADAPTER_OUT} | epoch losses: {[round(x, 4) for x in losses]}")


if __name__ == "__main__":
    main()
