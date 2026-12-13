# QuantQwen: Shrinking a 596-Million-Number Brain

`quantize_gptq.py` takes **Qwen3-0.6B**, a small open language model, and compresses its weights from 16 bits to 4 bits using **GPTQ**. The result is a model about **64% smaller on disk** that can still hold a conversation.

The surprising part: the script changes hundreds of millions of numbers, throws away most of their precision, and the model still answers questions. This guide explains how, line by line.

## Contents

1. [The big idea](#1-the-big-idea)
2. [The complete flow](#2-the-complete-flow)
3. [Before vs after quantization](#3-before-vs-after-quantization)
4. [How GPTQ works](#4-how-gptq-works)
5. [Line-by-line walkthrough](#5-line-by-line-walkthrough)
6. [Every parameter](#6-every-parameter)
7. [Are these the best choices?](#7-are-these-the-best-choices)
8. [Problems found and fixes made](#8-problems-found-and-fixes-made)
9. [How to run it](#9-how-to-run-it)
10. [Glossary](#10-glossary)

---

## 1. The big idea

A language model is mostly a giant collection of numbers called **weights**. Qwen3-0.6B has **596,049,920** of them, and each one is stored in 16 bits.

Imagine a painter with **65,536 shades** of color. Quantization takes those away and leaves only **16 shades**. If you simply swap each color for the closest remaining shade, the picture gets ugly bands. A skilled painter instead adjusts nearby strokes so that, from a normal distance, the picture still looks right.

**GPTQ is that skilled painter.** It rounds one weight, measures the damage, and adjusts the weights it has not rounded yet to compensate.

| Bits per weight | Possible values | Analogy |
|---:|---:|---|
| 16 | 65,536 | Studio-quality photo |
| 8 | 256 | High-quality JPEG |
| **4 (this project)** | **16** | Small JPEG, carefully compressed |
| 2 | 4 | Rough sketch |

### Why this is useful

- **Less storage:** 1.5 GB becomes 0.54 GB.
- **Cheaper hosting:** on a GPU server, a smaller model leaves more memory for other work.
- **Faster downloads:** there is about 1 GB less to transfer.
- **No retraining:** compression takes minutes or hours, while training a model takes far more.
- **Real serving:** the output format is designed to work with vLLM, a production model server.

---

## 2. The complete flow

```text
             Qwen/Qwen3-0.6B
       596M weights, 16-bit, 1,503 MB
                     |
                     v
  [1] LOAD model + tokenizer
                     |
                     v
  [2] LOAD 512 real conversations
      Format them as Qwen chat text
                     |
                     v
  [3] WRITE THE RECIPE
      "Quantize Linear layers to 4 bits, skip lm_head"
                     |
                     v
  [4] oneshot() runs the recipe
      +---------------------------------------------+
      | For each of the 28 transformer layers:      |
      |   a. Tokenize and feed in the conversations |
      |   b. Record what each Linear layer receives |
      |   c. Build its Hessian (importance map)     |
      |   d. Round weights to 4 bits                |
      |   e. Push rounding error onto later weights |
      |   f. Pass the result to the next layer      |
      +---------------------------------------------+
                     |
                     v
  [5] SAVE to ./Qwen3-0.6B-GPTQ-W4A16
      Packed 4-bit weights, scales, config, tokenizer
                     |
                     v
  [6] SERVE with vLLM (Linux or WSL)
```

Step 4f matters: each layer is calibrated using the output of the already-compressed layers before it, so later layers can adapt to earlier damage.

---

## 3. Before vs after quantization

These are **real measurements from this PC** (CPU only, 7.7 GB RAM).

> **Important:** the "after" model came from a **small test run** with only 4 calibration conversations cut to 128 tokens. Its size is final, but its quality is not a fair estimate of a full 512-conversation run. The full run has not been performed yet.

| Measurement | Before | After | Change |
|---|---:|---:|---|
| Weights file | **1,503 MB** | **538 MB** | **64% smaller** |
| Bits per Linear weight | 16 | 4 | 4x fewer |
| Distinct values in a sample group of 128 weights | 118 | **16** | Exactly the 4-bit limit |
| Prediction loss on unseen text (lower is better) | 2.509 | 2.654 | 5.8% worse |
| Perplexity on unseen text (lower is better) | 12.29 | 14.21 | 15.7% worse |
| Next-token predictions matching the original | 100% | **78.4%** | Over 4,080 tokens |
| Peak RAM in Transformers | 1.72 GB | 1.71 GB | No real change |
| CPU generation speed | 2.98 tokens/s | 2.52 tokens/s | Not conclusive |

Two results deserve an honest explanation:

- **RAM did not drop.** Transformers unpacks the model back into 16-bit numbers on its first use. You get the memory benefit only with a server that runs quantized weights directly, such as vLLM.
- **Speed is not conclusive.** The *same original model* measured 5.31 tokens/s in one run and 2.98 in another on this PC, so the difference above is smaller than the normal noise.

### The same questions, before and after

| Question | Original | Quantized |
|---|---|---|
| Capital of France? | The capital of France is Paris. | The capital of France is Paris. |
| 12 apples, give away 5? | If I have 12 apples and give away 5, there are 12 - 5 = 7 apples left. | 12 - 5 = 7 apples left. |
| What is a neural network? | A neural network is a type of artificial intelligence that uses layers of interconnected nodes (neurons) to process data and learn patterns. | A neural network is a way the brain uses to process information, using patterns and connections between neurons. It allows for complex data processing and learning from experience. |

The first two answers are correct. The third shows real quality damage: the quantized model confuses artificial neural networks with the brain. Run the full calibration and test again before trusting this model.

### Inside one real layer

These are the first six weights of `model.layers.10.mlp.up_proj`:

| Position | Before | After | Steps of 0.00458 |
|---:|---:|---:|---:|
| 1 | 0.00102 | 0.00000 | 0 |
| 2 | -0.00032 | 0.00000 | 0 |
| 3 | **0.02014** | **0.01373** | **3** |
| 4 | 0.01758 | 0.01831 | 4 |
| 5 | 0.01904 | 0.01831 | 4 |
| 6 | -0.00476 | -0.00458 | -1 |

Look at position 3. Plain rounding would pick 4 steps (0.01831), because 0.02014 / 0.00458 is about 4.4. **GPTQ chose 3 steps.** It deliberately picked a "worse" value for that one weight because that reduces the error of the whole layer. That is the skilled painter at work.

### Why 64% smaller instead of 75%?

4 bits is one quarter of 16 bits, so you might expect a 75% reduction. The word embedding table is not a `Linear` layer, so it stays at 16 bits:

| Part | Numbers | Storage | Size |
|---|---:|---|---:|
| Word embeddings (151,936 x 1,024) | 155.6M | 16-bit | 311 MB |
| Linear weights | 440.5M | 4-bit | 220 MB |
| Scales (one per 128 weights) | 3.4M | 16-bit | 7 MB |
| **Total** | | | **538 MB** |

More than half of the final file is the embedding table.

---

## 4. How GPTQ works

GPTQ stands for **Generalized Post-Training Quantization** ([paper](https://arxiv.org/abs/2210.17323)).

**Goal:** a layer computes `output = W × X`, where `W` is its weights and `X` is its input. GPTQ wants a low-precision `Ŵ` whose output stays close:

```text
minimize  || W×X - Ŵ×X ||²
```

It does **not** try to keep each weight close. It tries to keep the layer's **output** close. That one idea is why it beats plain rounding.

**The algorithm for each layer:**

1. **Watch.** Run sample conversations and record the inputs `X`.
2. **Build the Hessian.** Compute `H = XᵀX`. This matrix shows how the input columns relate, so it reveals which errors matter and which can cancel out.
3. **Stabilize.** Add a little to the diagonal of `H` (dampening) so it can be inverted safely.
4. **Round a block.** Quantize 128 columns at a time.
5. **Compensate.** Use the inverse of `H` to spread the rounding error onto columns not yet quantized.
6. **Repeat** until every column is done.

The numbers in the log such as `GPTQ | METRIC - error 287.48` are this reconstruction error for each layer. Compare them only within similar layers, because their scale varies widely.

---

## 5. Line-by-line walkthrough

Line numbers match the current `quantize_gptq.py`.

### Download setting (lines 2 to 5)

```python
import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
```

- `import os` gives Python access to environment variables.
- `os.environ` is the set of settings passed to the running program.
- `setdefault` sets the value **only if you have not already set it**, so you can still override it.
- `HF_HUB_DISABLE_XET=1` tells Hugging Face to use plain HTTPS. The Xet downloader stalled here for 45 minutes at 0 bytes.
- It sits **above the other imports** so the setting exists before the Hugging Face libraries load.

### Imports (lines 7 to 10)

```python
from datasets import load_dataset
```

Brings in the function that downloads and reads datasets efficiently.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
```

- `AutoModelForCausalLM` reads the model's config and builds the right architecture automatically. **Causal LM** means a language model that predicts the next token from earlier tokens.
- `AutoTokenizer` loads the matching converter between text and token numbers.

```python
from llmcompressor import oneshot
```

The main function that applies a compression recipe in a single pass, with no training loop.

```python
from llmcompressor.modifiers.quantization import GPTQModifier
```

The object describing the GPTQ step. A **modifier** is one compression action.

### Settings (lines 12 to 15)

```python
MODEL_ID = "Qwen/Qwen3-0.6B"            # Which model to download
SAVE_DIR = "./Qwen3-0.6B-GPTQ-W4A16"    # Where to save the result
NUM_SAMPLES = 512                       # How many conversations to learn from
MAX_SEQ_LEN = 2048                      # Longest conversation, in tokens
```

UPPERCASE names are a Python convention for constants. Keeping them at the top means you can experiment without digging through the code.

### Step 1: Load the model (lines 20 to 21)

```python
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype="auto")
```

- `from_pretrained` downloads the model once, caches it, and loads it.
- `dtype="auto"` keeps the precision stored in the checkpoint, which is `bfloat16` here. Without it, the model could load as 32-bit and use about twice the RAM.

```python
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
```

Loads the vocabulary and chat template. The model only understands numbers, so the tokenizer translates for it.

### Step 2: Prepare calibration data (lines 24 to 25)

```python
ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=f"train_sft[:{NUM_SAMPLES}]")
```

- `ultrachat_200k` is a large collection of multi-turn conversations.
- `split` picks which part to use. `train_sft` is the training portion, and `[:512]` takes the first 512 rows.
- The `f` before the string inserts `NUM_SAMPLES` into the text.
- **Why real chats?** GPTQ learns which errors matter from its sample data, so the samples should look like what the model will see in use.

```python
ds = ds.map(lambda x: {"text": tokenizer.apply_chat_template(x["messages"], tokenize=False)})
```

- `map` runs a function on every row.
- `lambda x:` defines a tiny unnamed function, where `x` is one row.
- `x["messages"]` is the list of user and assistant turns.
- `apply_chat_template` converts it into Qwen's exact format:

```text
<|im_start|>user
These instructions apply to section-based themes...<|im_end|>
<|im_start|>assistant
...
```

- `tokenize=False` returns text rather than numbers, because `oneshot` tokenizes the `text` column later.

### Step 3: Write the recipe (lines 28 to 32)

```python
recipe = GPTQModifier(
    targets="Linear",
    scheme="W4A16",
    ignore=["lm_head"],
)
```

- `targets="Linear"` compresses all fully connected layers, which hold most of the model's weights.
- `scheme="W4A16"` means **4-bit weights, 16-bit activations**. In practice, activations are left alone.
- `ignore=["lm_head"]` skips the final layer that scores every word in the vocabulary. It is very sensitive to errors, and in this model it shares its weights with the embedding table.

### Step 4: Run compression (lines 35 to 42)

```python
oneshot(
    model=model,                           # Model to compress
    dataset=ds,                            # Conversations for calibration
    recipe=recipe,                         # What to do
    max_seq_length=MAX_SEQ_LEN,            # Cut longer samples
    num_calibration_samples=NUM_SAMPLES,   # How many to use
    output_dir=SAVE_DIR,                   # Where to save
)
```

This one call tokenizes the data, runs the layer-by-layer calibration, quantizes the weights, and saves everything.

The output folder contains:

| File | Purpose |
|---|---|
| `model.safetensors` | Packed 4-bit weights and scales |
| `config.json` | Architecture and quantization settings |
| `recipe.yaml` | Exact record of how the model was compressed |
| `tokenizer.json`, `tokenizer_config.json` | Tokenizer |
| `chat_template.jinja` | Chat format |
| `generation_config.json` | Default generation settings |

### Serving (line 52)

```bash
vllm serve ./Qwen3-0.6B-GPTQ-W4A16 --dtype auto --max-model-len 8192
```

- `vllm serve` starts an OpenAI-compatible API server.
- `--dtype auto` uses the precision saved with the model.
- `--max-model-len 8192` limits prompt plus response to 8,192 tokens. A lower limit reserves less memory.

---

## 6. Every parameter

### Used directly in `quantize_gptq.py`

| Parameter | Value | What it does | Raise it | Lower it |
|---|---|---|---|---|
| `dtype` | `"auto"` | Loading precision | n/a | n/a |
| `split` | `train_sft[:512]` | Data slice | More data | Faster |
| `tokenize` | `False` | Return text | n/a | n/a |
| `targets` | `"Linear"` | Layers to compress | n/a | n/a |
| `scheme` | `"W4A16"` | Bit precision | W8A16: better quality, larger | W2A16: smaller, much worse |
| `ignore` | `["lm_head"]` | Layers to skip | Safer, larger | Smaller, riskier |
| `max_seq_length` | `2048` | Tokens per sample | More context, more RAM | Faster, less context |
| `num_calibration_samples` | `512` | Samples used | Usually better, slower | Faster, less reliable |
| `output_dir` | Folder path | Save location | n/a | n/a |

### Useful defaults you did not set

| Parameter | Default | Meaning |
|---|---|---|
| `block_size` | `128` | Columns quantized per pass |
| `dampening_frac` | `0.01` | Hessian stabilizer. Raise it if inversion fails. |
| `actorder` | `static` | Quantizes important columns first, which improves accuracy |
| `batch_size` | `1` | Calibration samples per forward pass |
| `shuffle_calibration_samples` | `True` | Mixes the data before calibrating |
| `text_column` | `"text"` | Column to tokenize. This is why step 2 creates `text`. |
| `pipeline` | `"independent"` | Automatically chose the layer-by-layer `SequentialPipeline` here |
| `data_collator` | `"truncation"` | Trims samples to fit a batch |
| `save_compressed` | `True` | Saves in packed form |

W4A16 itself expands to: 4-bit integers, symmetric around zero, with a separate scale for every group of 128 weights.

---

## 7. Are these the best choices?

They are **solid, standard choices for a GPU server**. For this CPU-only PC, a different format would serve better.

| Choice | Verdict | Alternatives | When to switch |
|---|---|---|---|
| **GPTQ** | Strong default | **AWQ**, **round-to-nearest** | AWQ can preserve 4-bit quality better. Round-to-nearest needs no data, but is less accurate. |
| **W4A16** | Good size | **W8A16** | Use W8A16 when quality matters more than size. |
| **LLM Compressor** | Best fit for vLLM | **llama.cpp**, **GPTQModel** | Use llama.cpp for CPU use. |
| **compressed-tensors** | Native to vLLM | **GGUF** | GGUF is the better format for laptops and CPUs. |
| **vLLM** | Excellent on GPUs | **llama.cpp**, **Ollama**, **SGLang** | Use llama.cpp or Ollama on this PC. |
| **UltraChat** | Good for chat | Your own real prompts | Your own data is best if you have a specific use. |
| **512 samples** | Common standard | 128 to 1,024 | Use fewer for quick tests. |

**Recommendation:**

- **To learn GPTQ or deploy on a GPU:** keep this project as it is.
- **To chat with the model on this PC:** use a GGUF build through llama.cpp or Ollama, because they are built for CPU inference.
- **If W4A16 quality is not good enough after the full run:** try `scheme="W8A16"` first. It is a one-word change.

---

## 8. Problems found and fixes made

### Fixed in `quantize_gptq.py`

| Problem | Impact | Fix |
|---|---|---|
| Xet download hung | Script stuck for 45 minutes | Disabled Xet |
| `torch_dtype` is deprecated | Warning now, may break later | Changed to `dtype` |
| Comment said W4A16 is for "max speed" | Misleading, since its main benefit is size | Corrected comment |
| Serve comment said to use bash | Native Windows cannot run vLLM | Now says Linux or WSL |

### Still worth knowing

- **The full run is untested.** Only tiny runs were completed. With no GPU and 7.7 GB of RAM, 512 samples at 2,048 tokens may take a long time or run out of memory.
- **vLLM is not installed**, and it needs Linux or WSL.
- **All 1.6 GB of the dataset is downloaded**, even though only 512 rows are used. It is cached, so this happens once.
- **Downloads can drop.** One run failed with `WinError 10054`. Run the script again and it reuses completed files.
- **The Hub warns about anonymous downloads.** A free `HF_TOKEN` gives higher rate limits, but it is optional.

---

## 9. How to run it

Open PowerShell in this folder:

```powershell
.\venv\Scripts\Activate.ps1
python quantize_gptq.py
```

**Recommended first run on this PC.** Edit the settings in `quantize_gptq.py`:

```python
NUM_SAMPLES = 64
MAX_SEQ_LEN = 512
```

If that finishes comfortably, raise them step by step toward 512 and 2048.

**Test the result:**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "./Qwen3-0.6B-GPTQ-W4A16"
model = AutoModelForCausalLM.from_pretrained(path, dtype="auto")
tokenizer = AutoTokenizer.from_pretrained(path)

text = tokenizer.apply_chat_template(
    [{"role": "user", "content": "What is 2+2? Answer briefly."}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
inputs = tokenizer(text, return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=20, do_sample=False)
print(tokenizer.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

**Serve it on Linux or WSL:**

```bash
pip install vllm
vllm serve ./Qwen3-0.6B-GPTQ-W4A16 --dtype auto --max-model-len 8192
```

---

## 10. Glossary

| Term | Meaning |
|---|---|
| **Weight** | A learned number inside the model |
| **Activation** | A temporary value produced while the model runs |
| **Quantization** | Storing numbers with fewer bits |
| **Calibration** | Running sample data to guide compression |
| **Token** | A piece of text, often part of a word |
| **Tokenizer** | Converts text to tokens and back |
| **Linear layer** | A layer that multiplies its input by a weight matrix |
| **Embedding** | The table that turns each token into a vector |
| **`lm_head`** | Final layer that scores every possible next token |
| **Hessian** | Matrix describing how sensitive output is to weight errors |
| **Dampening** | A small addition that keeps the Hessian stable |
| **Scale** | Multiplier that converts a small integer back to a real weight |
| **Symmetric** | Quantization levels are centered on zero |
| **Group size** | How many weights share one scale |
| **Loss** | How wrong predictions are. Lower is better. |
| **Perplexity** | Loss expressed as an effective number of guesses. Lower is better. |
| **bfloat16** | A 16-bit decimal number format common in AI |
| **safetensors** | A safe, fast file format for weights |
| **vLLM** | A high-performance model server |
| **GGUF** | A model file format used by llama.cpp |
