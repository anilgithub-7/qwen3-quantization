# QuantQwen: a 4-bit Qwen3 that runs fast on a plain Windows CPU

`quantize_gguf.py` takes **Qwen3-0.6B**, a small open language model, and turns it into a **4-bit GGUF file** using **llama.cpp**. On this PC (4 CPU threads, no GPU) the result is:

- **68% smaller:** 1,509 MB down to 484 MB
- **3.3x faster at writing text:** 11 to 37 tokens per second
- **7.6x faster at reading the prompt:** 47 to 361 tokens per second
- **Slightly less accurate:** perplexity 8.33 rises to 9.28 (11% worse)

You need no compiler, GPU or WSL. The script downloads ready-made llama.cpp tools and does everything else itself.

> The earlier GPTQ / vLLM experiment (`quantize_gptq.py`) is documented in [GPTQ.md](GPTQ.md).

## Contents

1. [What was built](#1-what-was-built)
2. [Results](#2-results)
3. [How the pipeline works](#3-how-the-pipeline-works)
4. [What Q4_K_M means](#4-what-q4_k_m-means)
5. [The code, function by function](#5-the-code-function-by-function)
6. [How to run it](#6-how-to-run-it)
7. [Using the model afterwards](#7-using-the-model-afterwards)
8. [Settings you can change](#8-settings-you-can-change)
9. [Problems hit and how they were fixed](#9-problems-hit-and-how-they-were-fixed)
10. [Files in this folder](#10-files-in-this-folder)

---

## 1. What was built

A single Python script that runs this pipeline from start to finish:

| Step | What happens | Tool |
|---|---|---|
| 1 | Download prebuilt llama.cpp for Windows, plus its source code | GitHub releases |
| 2 | Download Qwen3-0.6B | Hugging Face Hub |
| 3 | Convert the model to a 16-bit GGUF file | `convert_hf_to_gguf.py` |
| 4 | Shrink it to 4 bits (Q4_K_M) | `llama-quantize.exe` |
| 5 | Start a local chat server, ask one question, print the answer and speed | `llama-server.exe` |

Every step checks whether its output already exists and skips itself if it does. Running the script a second time goes straight to the chat test.

**GGUF** is llama.cpp's model file format. It holds the weights, the tokenizer and the chat template in one file, and it is built for running models on ordinary CPUs. Ollama, LM Studio and many other apps read it too.

---

## 2. Results

All numbers were measured on this PC with llama.cpp build `b12670`, CPU only, 4 threads.

| Measurement | F16 (original) | Q4_K_M (quantized) | Change |
|---|---:|---:|---|
| File size | 1,509 MB | **484 MB** | **68% smaller** |
| Average bits per weight | 16 | ~5.2 | 3.1x fewer |
| Prompt reading speed (`pp128`) | 47 tokens/s | **361 tokens/s** | **7.6x faster** |
| Text writing speed (`tg64`) | 11 tokens/s | **37 tokens/s** | **3.3x faster** |
| Perplexity (lower is better) | 8.33 | 9.28 | 11% worse |

How these were measured:

```powershell
# Speed
.\llama.cpp\llama-bench.exe -m Qwen3-0.6B-F16.gguf -m Qwen3-0.6B-Q4_K_M.gguf -p 128 -n 64 -r 3

# Quality
.\llama.cpp\llama-perplexity.exe -m Qwen3-0.6B-Q4_K_M.gguf -f Qwen3-0.6B-hf\LICENSE -c 512
```

> **Caveat on quality:** the perplexity test used only about 2,000 tokens of license text, and the error bars (about ±0.9) overlap. It shows the damage is small, not exactly how small. For a fairer number, run `llama-perplexity` on a larger text such as WikiText-2.

### Why is it faster?

On a CPU, generating text is limited mostly by **how fast weights can be read from memory**, not by arithmetic. Every new token needs every weight to be read once. A file that is 3x smaller means about 3x less data to move per token, so the speedup in writing speed roughly matches the size reduction.

### A real answer from the quantized model

**Q:** Explain quantization of LLMs in 3 sentences.

**A:** Quantization of large language models refers to the process of compressing high-dimensional data, such as text, into a smaller, more compact representation. This is done by reducing the number of parameters and the size of the model, which improves efficiency and computational cost while preserving the model's ability to make accurate predictions. Quantization is a key part of training and deploying LLMs, especially in environments where processing power and memory are constrained. *(…plus a second paragraph)*

*163 tokens in 5.8 s (28.3 tokens/s, including server overhead)*

The answer is fluent but **not fully correct**. Quantization lowers the precision of each number; it does not reduce the number of parameters. The model also ignored "3 sentences". A 0.6-billion-parameter model makes mistakes like this even before quantization, so do not treat it as a reliable source of facts.

---

## 3. How the pipeline works

```text
 GitHub: newest llama.cpp release          Hugging Face: Qwen/Qwen3-0.6B
   |                     |                              |
   v                     v                              v
 llama.cpp\          llama.cpp-src\               Qwen3-0.6B-hf\
 (.exe tools)        (converter script)           (safetensors, bf16)
   |                     |                              |
   |                     +--------------+---------------+
   |                                    v
   |                     [3] convert_hf_to_gguf.py --outtype f16
   |                                    |
   |                                    v
   |                          Qwen3-0.6B-F16.gguf   1,509 MB
   |                                    |
   +-------> [4] llama-quantize.exe ... Q4_K_M
   |                                    |
   |                                    v
   |                          Qwen3-0.6B-Q4_K_M.gguf  484 MB
   |                                    |
   +-------> [5] llama-server.exe  <----+
                  |
                  v
          POST /v1/chat/completions  ->  answer + tokens/s
```

**Why convert to F16 first?** `llama-quantize` only reads GGUF files. The converter translates the Hugging Face format into GGUF without losing any precision, then the quantizer compresses it.

**Why download the source as well as the tools?** The prebuilt zip contains only `.exe` files. The converter is a Python script that lives in the source code. The script downloads the source **from the same release tag** so the converter and the quantizer agree on the file format.

---

## 4. What Q4_K_M means

| Part | Meaning |
|---|---|
| **Q4** | Weights are stored as 4-bit integers (16 possible values) |
| **K** | "K-quants": weights are grouped in blocks of 256, split into sub-blocks of 32, and each sub-block has its own scale. Scales are themselves quantized to save space. |
| **M** | "Medium" mix: the most sensitive tensors (parts of the attention and feed-forward layers) are kept at 6 bits, everything else at 4 bits |

That mix is why the average is about **5.2 bits per weight** (484 MB × 8 ÷ 751.6 M weights) instead of exactly 4, and why the file is 68% smaller rather than 75%.

### Q4_K_M versus the GPTQ approach in `quantize_gptq.py`

| | `quantize_gguf.py` (llama.cpp) | `quantize_gptq.py` (GPTQ) |
|---|---|---|
| Method | Round-to-nearest with smart block scales | Rounds, then corrects errors using calibration data |
| Needs calibration data | No | Yes, 512 conversations |
| Time on this PC | About 1 minute | Long, may run out of memory |
| Output size | 484 MB | 538 MB |
| Runs fast on this CPU | **Yes** | No. Transformers unpacks it back to 16 bits. |
| Best server | llama.cpp, Ollama, LM Studio | vLLM on Linux with a GPU |

For a Windows PC without a GPU, the GGUF route is the practical one.

---

## 5. The code, function by function

The script is organised as **settings → helpers → one function per pipeline step**.

### Settings

```python
MODEL_ID = "Qwen/Qwen3-0.6B"
QUANT_TYPE = "Q4_K_M"            # Q4_K_M | Q5_K_M | Q6_K | Q8_0
LLAMA_BUILD = "bin-win-cpu-x64"  # which prebuilt llama.cpp zip to download
PORT = 8089
PROMPT = "Explain quantization of LLMs in 3 sentences."
```

These are the only lines you normally need to edit. The paths below them are derived from the script's own folder, so the script works wherever you put the project.

```python
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
```

Forces plain HTTPS downloads from Hugging Face. The faster Xet downloader stalled at 0 bytes on this PC. It is set **before** `huggingface_hub` is imported so the library sees it.

### Helpers

| Function | What it does |
|---|---|
| `http_get(url)` | Opens a URL with a `User-Agent` header (GitHub's API rejects requests without one) and a timeout, so a dead connection cannot hang the script forever |
| `download(url, dest)` | Streams a file to disk 1 MB at a time |
| `extract_zip(zip, dest, strip_top_folder)` | Unzips a file and deletes the zip. With `strip_top_folder=True`, `llama.cpp-b12670/convert_hf_to_gguf.py` lands directly at `llama.cpp-src/convert_hf_to_gguf.py`. |
| `find_tool(name)` | Finds a `.exe` anywhere under `llama.cpp\`, because the zip layout can change between releases |
| `run(cmd)` | Prints a command and runs it. `check=True` stops the script if the command fails. |

### Step 1: `setup_llama_cpp()`

1. Returns immediately if both the tools and the converter already exist.
2. Asks GitHub for the 20 newest llama.cpp releases.
3. Picks the **newest release that contains a zip matching `LLAMA_BUILD`**. It does not use GitHub's "latest release", which currently points at a placeholder with no binaries.
4. Downloads and extracts the tools into `llama.cpp\`.
5. Downloads the source zip for **the same tag** and extracts it into `llama.cpp-src\`.

### Step 2: `download_model()`

Calls `snapshot_download`, which fetches every file of the model repository into `Qwen3-0.6B-hf\`. It skips the download if `config.json` is already there.

### Step 3: `convert_to_f16()`

1. Checks that `numpy`, `torch` and `sentencepiece` can be imported, and if not, exits with the exact `pip install` command. The converter needs these even for Qwen3, which does not use sentencepiece.
2. Sets `PYTHONPATH` to `llama.cpp-src\gguf-py`, so the converter uses the GGUF library that shipped with it rather than an older one from pip.
3. Runs `convert_hf_to_gguf.py` with `--outtype f16`.

### Step 4: `quantize()`

Runs `llama-quantize.exe <input> <output> Q4_K_M`, then prints both file sizes.

### Step 5: `test_model()`

1. Starts `llama-server.exe` in the background with a 4,096-token context. Its log goes to `llama-server.log` so it does not clutter the output.
2. `wait_until_ready()` polls `/health` once a second until the server answers `"ok"`. It stops early with a clear message if the server crashes or takes longer than 120 seconds.
3. `chat()` sends one OpenAI-style request to `/v1/chat/completions`. It passes `enable_thinking: False` because Qwen3 otherwise writes out a long `<think>` section before answering.
4. Prints the answer and the speed in tokens per second.
5. The `try / finally` block **always shuts the server down**, even if something fails, so it never keeps running in the background.

---

## 6. How to run it

### First time on a new PC

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install huggingface_hub numpy torch transformers sentencepiece
python quantize_gguf.py
```

The first run downloads about 1.6 GB (llama.cpp tools, its source and the model) and takes a few minutes.

### On this PC

Everything is already downloaded and built:

```powershell
.\venv\Scripts\Activate.ps1
python quantize_gguf.py
```

### Expected output

```text
Qwen3-0.6B-F16.gguf: 1,509 MB
Qwen3-0.6B-Q4_K_M.gguf: 484 MB

=== 5. Test with llama-server ===
Q: Explain quantization of LLMs in 3 sentences.
A: Quantization of large language models refers to ...

163 tokens in 5.8s (28.3 tokens/s)
```

On a fresh PC you also see sections `1` to `4` with download and conversion progress.

---

## 7. Using the model afterwards

### Chat in the terminal

```powershell
.\llama.cpp\llama-cli.exe -m Qwen3-0.6B-Q4_K_M.gguf
```

### Run a local API server

```powershell
.\llama.cpp\llama-server.exe -m Qwen3-0.6B-Q4_K_M.gguf --port 8080
```

Then open <http://127.0.0.1:8080> for a built-in chat page, or call it from any OpenAI-compatible client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
reply = client.chat.completions.create(
    model="qwen3",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)
print(reply.choices[0].message.content)
```

> The server has no password. It listens only on `127.0.0.1`, which is your own PC, so keep it that way unless you add `--api-key`.

### Use it in Ollama or LM Studio

Both apps can load the `.gguf` file directly. In Ollama, create a file named `Modelfile` containing `FROM ./Qwen3-0.6B-Q4_K_M.gguf`, then run `ollama create qwen3-q4 -f Modelfile`.

---

## 8. Settings you can change

| Setting | Options | Effect |
|---|---|---|
| `QUANT_TYPE` | `Q4_K_M` (default) | Good balance of size and quality |
| | `Q5_K_M` | Slightly larger, slightly better |
| | `Q6_K` | Nearly indistinguishable from the original |
| | `Q8_0` | About half the original size, practically lossless |
| `LLAMA_BUILD` | `bin-win-cpu-x64` (default) | Any x64 CPU |
| | `bin-win-vulkan-x64` | Most AMD, Intel or NVIDIA GPUs |
| | `bin-win-cuda-12.4-x64` | NVIDIA GPUs (also needs the matching `cudart` zip) |
| `MODEL_ID` | Any Hugging Face model llama.cpp supports | Also rename `HF_DIR` and the GGUF filenames |
| `PROMPT` | Any text | The test question |

Changing `QUANT_TYPE` creates a new output file and reuses the existing F16 file, so it takes about a minute. To switch `LLAMA_BUILD`, delete the `llama.cpp\` folder first so the new build is downloaded.

---

## 9. Problems hit and how they were fixed

| Error | Cause | Fix |
|---|---|---|
| `StopIteration` while picking the llama.cpp zip | GitHub's "latest release" for llama.cpp is now a placeholder (`v1.0.0`) containing only `nightly-tag.txt` | List the 20 newest releases and take the first that has the Windows zip |
| `PermissionError: [WinError 5] Access is denied` when renaming `llama.cpp-b12670` | Windows Defender or VS Code was still scanning the files that had just been extracted, and Windows will not rename a folder while that happens | Extract directly into `llama.cpp-src\`, so nothing is renamed |
| `ModuleNotFoundError: No module named 'sentencepiece'` during conversion | The converter imports sentencepiece before checking whether the model needs it | `pip install sentencepiece`. The script now checks for it up front and prints the command. |
| Xet download stuck at 0 bytes | The Xet downloader stalled on this network | `HF_HUB_DISABLE_XET=1` |

The warning `control-looking token: 128247 '</s>' was not control-type` in the server log is harmless. llama.cpp corrects the token type itself.

---

## 10. Files in this folder

| Path | What it is | Safe to delete? |
|---|---|---|
| `quantize_gguf.py` | This pipeline | No |
| `quantize_gptq.py` | GPTQ / vLLM experiment ([GPTQ.md](GPTQ.md)) | No |
| `Qwen3-0.6B-Q4_K_M.gguf` | **The result**, 484 MB | No |
| `Qwen3-0.6B-F16.gguf` | 16-bit intermediate, 1,509 MB | Yes, if you will not try other `QUANT_TYPE` values |
| `Qwen3-0.6B-hf\` | Original model from Hugging Face | Yes, re-downloaded if needed |
| `llama.cpp\` | Prebuilt llama.cpp tools | Keep, needed to run the model |
| `llama.cpp-src\` | llama.cpp source, used only for conversion | Yes, after conversion |
| `llama-server.log` | Log from the last test run | Yes |
| `venv\` | Python environment | No |
