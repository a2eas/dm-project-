# Tiny AI Dungeon Master experiment
# Goal:
# - fine-tune TinyLlama with LoRA
# - try a few random hyperparams
# - compare against a baseline
#
# honestly this is mostly for quick experimentation in Colab

!pip install -q transformers accelerate peft bitsandbytes datasets

import os
import random
import torch

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)

# --------------------------------------------------
# config stuff
# --------------------------------------------------

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# keeping this tiny because Colab VRAM gets angry fast
NUM_SYNTHETIC_SAMPLES = 200

random.seed(42)

# --------------------------------------------------
# synthetic D&D dataset
# --------------------------------------------------

print("Making fake D&D training data...")

player_actions = [
    "I check the room for traps.",
    "I attack the goblin with my sword.",
    "I cast a fireball at the spider.",
    "I try to pick the lock.",
    "I negotiate with the guard.",
    "I search the corpse for loot."
]

scene_pool = [
    "torch-lit dungeon, 3 goblins nearby",
    "dark forest, 2 spiders hiding",
    "castle hallway, a locked door ahead"
]

dm_replies = [
    "As you check, you notice a tripwire glinting in the torchlight.",
    "You swing your sword and the goblin staggers back, wounded.",
    "The fireball erupts, incinerating the spider and scorching the walls.",
    "After a tense moment, the lock clicks open.",
    "The guard nods and steps aside, allowing you to pass.",
    "You find 12 gold pieces and a mysterious key."
]

records = []

for idx in range(NUM_SYNTHETIC_SAMPLES):

    chosen_action = random.choice(player_actions)
    chosen_scene = random.choice(scene_pool)

    # maybe later add rarity weighting or something
    reply = random.choice(dm_replies)

    prompt_text = (
        "### Instruction:\n"
        "You are the Dungeon Master. Describe the result.\n"
        f"### Input:\n"
        f"Player action: {chosen_action}\n"
        f"Scene: {chosen_scene}\n"
        f"### Response:\n"
        f"{reply}"
    )

    records.append({
        "text": prompt_text
    })

dataset = Dataset.from_list(records)

# 90/10 split is fine for this tiny test
dataset = dataset.train_test_split(test_size=0.1)

train_ds = dataset["train"]
eval_ds = dataset["test"]

print("train size:", len(train_ds))
print("eval size:", len(eval_ds))

# --------------------------------------------------
# tokenizer
# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

# TinyLlama doesn't always have a pad token configured
tokenizer.pad_token = tokenizer.eos_token

def tokenize_row(example):
    return tokenizer(
        example["text"],
        truncation=True,
        max_length=256
    )

tokenized_train = train_ds.map(
    tokenize_row,
    remove_columns=train_ds.column_names
)

tokenized_eval = eval_ds.map(
    tokenize_row,
    remove_columns=eval_ds.column_names
)

# --------------------------------------------------
# model training helper
# --------------------------------------------------

def build_quant_config():
    """
    Separate helper because I kept rewriting this
    while testing different setups.
    """

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

def train_and_score(lr_value, rank_value, epochs=1):

    print("\nloading model...")
    
    quant_cfg = build_quant_config()

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quant_cfg,
        device_map="auto",
        torch_dtype=torch.bfloat16
    )

    model = prepare_model_for_kbit_training(model)

    # NOTE:
    # only targeting q_proj/v_proj for speed
    # full attention tuning would be heavier
    peft_config = LoraConfig(
        r=rank_value,
        lora_alpha=rank_value * 2,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, peft_config)

    # commented this out earlier during debugging
    # model.config.use_cache = False

    train_args = TrainingArguments(
        output_dir="./tmp_dm_run",

        num_train_epochs=epochs,

        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,

        gradient_accumulation_steps=4,

        learning_rate=lr_value,

        logging_steps=10,

        # I switched between fp16 and bf16 a few times
        fp16=True,

        save_strategy="no",

        evaluation_strategy="steps" if epochs == 1 else "epoch",
        eval_steps=20 if epochs == 1 else None,

        remove_unused_columns=False,

        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=DataCollatorForLanguageModeling(
            tokenizer,
            mlm=False
        )
    )

    trainer.train()

    metrics = trainer.evaluate()

    eval_loss = metrics["eval_loss"]

    # quick cleanup because Colab memory can become cursed
    del trainer
    torch.cuda.empty_cache()

    return model, tokenizer, eval_loss

# --------------------------------------------------
# baseline training
# --------------------------------------------------

print("\n========== baseline run ==========")

baseline_learning_rate = 2e-4
baseline_rank = 8

baseline_model, baseline_tok, baseline_eval_loss = train_and_score(
    baseline_learning_rate,
    baseline_rank,
    epochs=1
)

print(f"\nbaseline loss -> {baseline_eval_loss:.4f}")

# --------------------------------------------------
# random search
# --------------------------------------------------

print("\n========== hyperparam search ==========")

best_loss_seen = 999999
best_lr = None
best_rank = None

# intentionally tiny search because this is expensive
for trial_num in range(5):

    sampled_lr = 10 ** random.uniform(-5, -3)

    sampled_rank = random.choice([8, 16, 32])

    print(f"\ntrial {trial_num + 1}")
    print("lr:", sampled_lr)
    print("rank:", sampled_rank)

    try:

        # don't keep these temporary models
        _m, _t, current_loss = train_and_score(
            sampled_lr,
            sampled_rank,
            epochs=1
        )

        print("eval loss:", current_loss)

        if current_loss < best_loss_seen:

            print("new best setup found")

            best_loss_seen = current_loss
            best_lr = sampled_lr
            best_rank = sampled_rank

    except Exception as err:

        # Colab OOMs happen sometimes
        print("trial failed")
        print(err)

        torch.cuda.empty_cache()

print("\nsearch finished")
print("best lr:", best_lr)
print("best rank:", best_rank)
print("best loss:", best_loss_seen)

# --------------------------------------------------
# final optimized training
# --------------------------------------------------

print("\n========== final optimized training ==========")

optimized_model, optimized_tok, optimized_loss = train_and_score(
    best_lr,
    best_rank,
    epochs=3
)

print("\noptimized eval loss:", optimized_loss)

# --------------------------------------------------
# text generation helper
# --------------------------------------------------

def generate_dm_text(model, tok, prompt, max_new_tokens=50):

    encoded = tok(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():

        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            pad_token_id=tok.eos_token_id
        )

    decoded = tok.decode(
        generated[0],
        skip_special_tokens=True
    )

    return decoded

# --------------------------------------------------
# compare outputs
# --------------------------------------------------

comparison_prompt = (
    "### Instruction:\n"
    "You are the Dungeon Master. Describe the result.\n"
    "### Input:\n"
    "Player action: I try to sneak past the sleeping dragon.\n"
    "Scene: a treasure cave with a mighty red dragon\n"
    "### Response:\n"
)

print("\n========== OUTPUT COMPARISON ==========")

print("\nprompt used:")
print(comparison_prompt)

baseline_output = generate_dm_text(
    baseline_model,
    baseline_tok,
    comparison_prompt
)

print("\n--- baseline model ---")
print(baseline_output)

optimized_output = generate_dm_text(
    optimized_model,
    optimized_tok,
    comparison_prompt
)

print("\n--- optimized model ---")
print(optimized_output)

# --------------------------------------------------
# save final adapter
# --------------------------------------------------

save_dir = "./ai_dm_optimised"

if not os.path.exists(save_dir):
    os.makedirs(save_dir)

optimized_model.save_pretrained(save_dir)
optimized_tok.save_pretrained(save_dir)

print("\nDone.")
print("saved model to:", save_dir)