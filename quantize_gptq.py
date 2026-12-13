
import os

# Use plain HTTPS downloads. The faster Xet downloader hung on this PC.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier

MODEL_ID = "Qwen/Qwen3-0.6B"
SAVE_DIR = "./Qwen3-0.6B-GPTQ-W4A16"
NUM_SAMPLES = 512
MAX_SEQ_LEN = 2048






# 1. Load model and tokenizer in native precision
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype="auto")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# 2. Prepare chat-formatted calibration data
ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=f"train_sft[:{NUM_SAMPLES}]")
ds = ds.map(lambda x: {"text": tokenizer.apply_chat_template(x["messages"], tokenize=False)})

# 3. Configure GPTQ (W4A16 = smallest, W8A16 = larger but closer to the original)
recipe = GPTQModifier(
    targets="Linear",
    scheme="W4A16",
    ignore=["lm_head"],
)

# 4. Run GPTQ Hessian calibration and export compressed-tensors
oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    max_seq_length=MAX_SEQ_LEN,
    num_calibration_samples=NUM_SAMPLES,
    output_dir=SAVE_DIR,
)









# vllm serve ./Qwen3-0.6B-GPTQ-W4A16 --dtype auto --max-model-len 8192
# Run this in a Linux or WSL terminal (vLLM does not support native Windows) 