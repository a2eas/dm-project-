# Tiny AI Dungeon Master (LoRA + TinyLlama)

A small weekend project where I tried training a lightweight AI Dungeon Master using TinyLlama + LoRA fine-tuning.

The idea was pretty simple:

- generate some fake D&D-style interactions
- fine-tune a small chat model on them
- randomly test a few hyperparameter combinations
- compare the "optimized" setup against a default baseline

Nothing super scientific here honestly — mostly just experimenting with parameter-efficient fine-tuning on Colab without needing a giant GPU.

---

## What this project does

This notebook/script:

- Creates a tiny synthetic D&D dataset
- Loads TinyLlama in 4-bit mode
- Applies LoRA adapters using PEFT
- Trains a baseline model
- Runs a small random-search hyperparameter sweep
- Retrains using the best combination found
- Generates sample Dungeon Master responses for comparison

The final model gets saved locally at:

ai_dm_optimised
Example prompt
Player action: I try to sneak past the sleeping dragon.
Scene: a treasure cave with a mighty red dragon

Example generated output might look something like:

You carefully step between scattered gold coins while the dragon snores softly.
For a moment it seems like you've succeeded...
until its glowing eye slowly opens.

Results vary a lot because the dataset is tiny and mostly nonsense 😅

Why TinyLlama?

Mainly because:

it's lightweight
runs reasonably well in Colab
LoRA training is fast enough for experiments
I didn't want to wait 9 years for training

Could definitely swap in another small instruct/chat model later.

Setup

Clone the repo or just download the notebook/script.

Then install dependencies:

pip install -r requirements.txt
Running

If you're using Colab:

enable GPU runtime
run all cells
wait patiently while VRAM suffers

If running locally:

python train_dm.py

(assuming you renamed the script to train_dm.py)

Notes / Things I noticed
4-bit loading helps a lot with memory
random search actually found noticeably better settings sometimes
LoRA rank 16 or 32 usually worked better than 8 for this toy dataset
TinyLlama occasionally starts repeating phrases after a while
Colab can randomly explode with CUDA OOM errors depending on the moon cycle
Project structure

Future ideas

Maybe later:

use a real RPG dataset
add memory/history between turns
generate quests + NPC dialogue
test QLoRA vs normal LoRA
add simple evaluation metrics besides loss
maybe turn it into a Discord bot eventually
Known issues

A few rough edges currently:

synthetic data is extremely small
outputs can become repetitive
no checkpoint saving during search runs
random search is intentionally brute-force and inefficient
training/eval split is tiny so losses bounce around a lot
Credits

Built using:

Hugging Face Transformers
PEFT
BitsAndBytes
TinyLlama

And some coffe .