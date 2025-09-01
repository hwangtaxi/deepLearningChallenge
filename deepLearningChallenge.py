#colab에서 아랫부분 주석 해제 후 런타임 A100 GPU로 돌림, parquet 파일은 구글 drive에서 가져옴 
#라이브러리 모두 최신 버전에서 돌아가는거 확인
#!pip install -U bitsandbytes peft transformers accelerate datasets --quiet

import torch
from datasets import Dataset, load_from_disk
import pandas as pd
from PIL import Image, ImageFile
from io import BytesIO
import base64
import requests
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

from transformers import (
    Blip2Processor,
    Blip2ForConditionalGeneration,
    DefaultDataCollator,
    Trainer,
    TrainingArguments,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model

def make_prompt(data):
    if data["task"] == "captioning":
        prompt = "Describe the image."
    elif data["task"] == "vqa":
        prompt = data['question']
    elif data["task"] == "math_reasoning":
        prompt = f"Solve the following math problem step by step:\n{data['input']}"
    elif data["task"] == "summarization":
        prompt = f"Summarize the following text into a concise summary:\n{data['input']}"
    elif data["task"] == "text_qa":
        prompt = f"Answer the following question based on the context:\nContext: {data['input']}\nQuestion: {data['question']}"
    return prompt.strip()


def load_image(input):
    if isinstance(input, str) and input.startswith(("http://", "https://")):
        try:
            image = Image.open(BytesIO(requests.get(input).content)).convert('RGB')
            return image
        except:
            return Image.new("RGB", (224, 224), "white")
    elif isinstance(input, str):
        try:
            image = Image.open(BytesIO(base64.b64decode(input))).convert('RGB')
            return image
        except:
            return Image.new("RGB", (224, 224), "white")
    else:
        return Image.new("RGB", (224, 224), "white")


def preprocess_data(examples):
    images = []
    for input_type, input in zip(examples["input_type"], examples["input"]):
        images.append(load_image(input) if input_type == "image" else Image.new("RGB", (224, 224), "white"))

    encoding = processor(
        images=images,
        text=examples['prompt'],
        padding="max_length",
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )

    labels = processor.tokenizer(
        examples["output"],
        padding="max_length",
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )["input_ids"]

    labels[labels == processor.tokenizer.pad_token_id] = -100
    encoding["labels"] = labels
    encoding["task"] = examples["task"]

    return encoding


def scaled_loss(model, inputs):
    labels = inputs.pop("labels")
    task = inputs.pop("task")
    outputs = model(**inputs)
    logits = outputs.logits

    loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
    loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))

    if isinstance(task, list):
        scale_mask = [1.3 if t == "math_reasoning" else 1.4 if t == "text_qa" else 1.0 for t in task]
        scale_tensor = torch.tensor(scale_mask, device=loss.device)
        loss = loss * scale_tensor.mean()
    else:
        if task == "math_reasoning":
            loss = loss * 1.3
        elif task == "text_qa":
            loss = loss * 1.4

    return loss

from google.colab import drive
drive.mount('/content/drive')

df = pd.read_parquet("/content/drive/MyDrive/deep_chal_multitask_dataset.parquet")

def gen():
    for row in df.itertuples(index=False):
        row_dict = row._asdict()
        row_dict["prompt"] = make_prompt(row_dict)
        yield row_dict

Dataset = Dataset.from_generator(gen)

quant_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_threshold=6.0
)

processor = Blip2Processor.from_pretrained("Salesforce/blip2-flan-t5-xl")
model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-flan-t5-xl",
    quantization_config=quant_config,
    device_map="auto"
)

model.resize_token_embeddings(len(processor.tokenizer))

target_modules = [f"vision_model.encoder.layers.{i}.self_attn.qkv" for i in range(6)]
target_modules += [f"vision_model.encoder.layers.{i}.self_attn.projection" for i in range(6)]

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=target_modules,
    lora_dropout=0.05,
    bias="none",
    task_type="SEQ_2_SEQ_LM"
)

model = get_peft_model(model, lora_config)

processed_dataset = Dataset.map(
    preprocess_data,
    batched=True,
    batch_size=10,
    remove_columns=["input", "input_type", "output", "question", "prompt"]
)

training_args = TrainingArguments(
    output_dir="/content/drive/MyDrive/results",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=1.2e-5,
    fp16=True,
    logging_steps=10,
    save_steps=1000,
    save_total_limit=10,
    remove_unused_columns=False,
    report_to="none"
)


class CustomDataCollator(DefaultDataCollator):
    def __call__(self, features):
        tasks = [f.pop("task") for f in features]
        batch = super().__call__(features)
        batch["task"] = tasks

        if "labels" in batch and "decoder_input_ids" not in batch:
            batch["decoder_input_ids"] = batch["labels"].clone()
            batch["decoder_input_ids"][batch["decoder_input_ids"] == -100] = processor.tokenizer.pad_token_id

        return batch


class CustomTrainer(Trainer):
    def compute_loss(self, model, inputs, **kwargs):
        return scaled_loss(model, inputs)


trainer = CustomTrainer(
    model=model,
    args=training_args,
    train_dataset=processed_dataset,
    data_collator=CustomDataCollator()
)

trainer.train()

df_test = pd.read_parquet("/content/drive/MyDrive/deep_chal_multitask_dataset_test.parquet")

df_test["id"] = df_test.index

model.eval()
batch_size = 8
outputs = []

for i in tqdm(range(0, len(df_test), batch_size)):
    batch = df_test.iloc[i:i+batch_size]

    prompts = [make_prompt(row) for _, row in batch.iterrows()]
    images = [
        load_image(row["input"]) if row["input_type"] == "image" else Image.new("RGB", (224, 224), "white")
        for _, row in batch.iterrows()
    ]

    inputs = processor(
        images=images,
        text=prompts,
        padding="max_length",
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )

    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=128,
            repetition_penalty=1.2,
            eos_token_id=processor.tokenizer.eos_token_id
        )

    generated_texts = processor.batch_decode(generated_ids, skip_special_tokens=True)
    outputs.extend([text.strip() for text in generated_texts])
    torch.cuda.empty_cache()

submission = pd.DataFrame({
    "id": df_test["id"],
    "output": outputs
})

submission.to_csv("/content/drive/MyDrive/submission.csv", index=False, encoding="utf-8-sig")