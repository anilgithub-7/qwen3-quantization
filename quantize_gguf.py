"""
Quantize Qwen3-0.6B to a 4-bit GGUF file with llama.cpp, then compare it
with the unquantized version.

Runs on plain Windows with only a CPU: no compiler, no GPU, no WSL.

Pipeline:
  1. Download prebuilt llama.cpp tools + the matching source (for the converter).
  2. Download the original model from Hugging Face (safetensors, 16-bit).
  3. Convert it to a 16-bit GGUF file          <- BEFORE quantization
  4. Quantize that file to QUANT_TYPE (Q4_K_M)  <- AFTER quantization
  5. Ask both models the same question and compare size, speed and answer.


"""


# Standard library first (alphabetical), then third-party in its own group. all imports kina gareko thaha huna paro.
import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

# Must be set BEFORE importing huggingface_hub, because it reads its settings
# at import time. Plain HTTPS downloads; the faster Xet downloader hung on this PC.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1") #Xet euta storage ho how it works 

from huggingface_hub import snapshot_download  #pip install huggingface_hub garera use gara 


# Everything you might want to change lives here, in one place.
MODEL_ID = "Qwen/Qwen3-0.6B"     # Hugging Face repo to download
QUANT_TYPE = "Q4_K_M"            # Q4_K_M | Q5_K_M | Q6_K | Q8_0 (bigger number -> closer to original)
PORT = 8089                      # local port for llama-server
PROMPT = "Explain cell membrane."

# Which prebuilt llama.cpp zip to download:
#   CPU only:          "bin-win-cpu-x64"
#   NVIDIA GPU:        "bin-win-cuda-12.4-x64" #baini le yo try gara in LLAMA_BUILD
#   AMD / Intel GPU:   "bin-win-vulkan-x64"
LLAMA_BUILD = "bin-win-cpu-x64"

RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20"
HEADERS = {"User-Agent": "quantqwen"}  # GitHub asks API clients to identify themselves #yo git ko rule haru bhuja kina update huncha 



# Path objects join correctly on Windows (ROOT / "x") and have .exists().
ROOT = Path(__file__).resolve().parent #yesle file name kasari hatayo with this function
HF_DIR = ROOT / "Qwen3-0.6B-hf"                      # original model from Hugging Face
LLAMA_BIN = ROOT / "llama.cpp"                       # prebuilt .exe tools
LLAMA_SRC = ROOT / "llama.cpp-src"                   # source code (has the converter script)
F16_GGUF = ROOT / "Qwen3-0.6B-F16.gguf"              # BEFORE quantization
QUANT_GGUF = ROOT / f"Qwen3-0.6B-{QUANT_TYPE}.gguf"  # AFTER quantization
SERVER_LOG = ROOT / "llama-server.log"



def http_get(url, timeout=60):
    """Open a URL with our User-Agent header and return the response.

    Use it in a `with` block so the connection is closed afterwards.
    """
    request = urllib.request.Request(url, headers=HEADERS)
    return urllib.request.urlopen(request, timeout=timeout)



# yesma 2 to the power 20 wala kura bhuja 
def download(url, dest: Path):
    """Download a URL to a file, 1 MB at a time.

    Reading in chunks keeps memory use small even for big files.
    """
    print(f"Downloading {url}")
    with http_get(url, timeout=300) as response, open(dest, "wb") as f:
        while chunk := response.read(1 << 20):  # 1 << 20 bytes = 1 MB
            f.write(chunk)


def download_and_extract_zip(url, dest_dir: Path, strip_top_folder=False):
    """Download a zip, extract it into dest_dir, then delete the zip.

    The zip is saved in ROOT, because dest_dir may not exist yet.

    With strip_top_folder=True, 'repo-tag/a/b' lands at 'dest_dir/a/b'.
    GitHub source zips wrap everything in one 'llama.cpp-<tag>/' folder,
    and we want the files directly in dest_dir. Extracting straight to the
    final place also avoids renaming a folder afterwards, which Windows
    refuses while antivirus is still scanning the new files.
    """
    zip_path = ROOT / "temp.zip"
    download(url, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if strip_top_folder:
                info.filename = info.filename.partition("/")[2]  # drop the first folder
                if not info.filename:  # this entry WAS the top folder itself
                    continue
            z.extract(info, dest_dir)
    zip_path.unlink()

#rglob ko use cases if aru cha 
def find_tool(name):
    """Return the path to a llama.cpp .exe, or None if it isn't there.

    rglob searches all subfolders, because some release zips put the .exe
    files at the top and others inside a subfolder.
    """
    return next(LLAMA_BIN.rglob(name), None)

#subprocess ko kaam k ho 
def run(cmd, **kwargs):
    """Print a command, then run it. Stops the script if it fails.

    Converts Path objects to strings (subprocess needs strings).
    check=True raises an error on a non-zero exit code, so the pipeline
    never continues with a missing file. **kwargs passes extras like env=.
    """
    cmd = [str(c) for c in cmd]
    print(">", " ".join(cmd))
    subprocess.run(cmd, check=True, **kwargs)


def step(title):
    """Print a section header so you can see which stage is running."""
    print(f"\n=== {title} ===")


def size_mb(path: Path):
    """File size in megabytes."""
    return path.stat().st_size / 1e6



def setup_llama_cpp():
    """Step 1: get the llama.cpp tools and the matching source code.

    - Tools (llama-quantize.exe, llama-server.exe) come from a release zip.
    - Source is needed only for convert_hf_to_gguf.py, which isn't in the
      tools zip.
    Both come from the SAME release tag, so the converter (which writes the
    GGUF format) and the quantizer (which reads it) agree on the format.

    We don't use 'releases/latest' because it sometimes points at a release
    whose zips aren't uploaded yet. Instead we take the newest release that
    actually contains the LLAMA_BUILD zip.
    """
    have_tools = find_tool("llama-quantize.exe") is not None
    have_source = (LLAMA_SRC / "convert_hf_to_gguf.py").exists()
    if have_tools and have_source:
        return  # already done, skip

    step("1. Get llama.cpp")
    with http_get(RELEASES_API) as r:
        releases = json.load(r)  # list of dicts, newest first

    # First (release, asset) pair whose asset name matches our build.
    match = next(
        ((rel, a) for rel in releases for a in rel["assets"]
         if LLAMA_BUILD in a["name"] and a["name"].endswith(".zip")),
        None,
    )
    if match is None:
        sys.exit(f"No recent llama.cpp release has a '{LLAMA_BUILD}' zip.")
    release, asset = match
    tag = release["tag_name"]  # e.g. "b6123"
    print(f"Using llama.cpp {tag}")

    if not have_tools:
        download_and_extract_zip(asset["browser_download_url"], LLAMA_BIN)

    if not have_source:
        src_url = f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{tag}.zip"
        download_and_extract_zip(src_url, LLAMA_SRC, strip_top_folder=True)


def download_model():
    """Step 2: download the original model from Hugging Face.

    snapshot_download fetches the whole repo: config.json (architecture),
    model.safetensors (the weights, 16-bit) and the tokenizer files.
    local_dir puts real files in HF_DIR instead of a hidden cache.
    If it gets interrupted, re-running resumes the download.
    """
    if (HF_DIR / "config.json").exists():
        return  # already downloaded
    step("2. Download model")
    snapshot_download(MODEL_ID, local_dir=HF_DIR)


def convert_to_f16():
    """Step 3 (BEFORE quantization): convert safetensors -> 16-bit GGUF.

    llama.cpp only reads GGUF: a single file holding the weights, the
    tokenizer and the model settings. This step changes the FILE FORMAT
    only. Every weight is still a 16-bit float, so quality is identical to
    the original. This file is the input for quantization.

    The converter is a command-line script, so we run it with the same
    Python as this script (sys.executable = your venv). PYTHONPATH points
    at the gguf-py library bundled with the same source, so an older
    pip-installed 'gguf' can't get mixed in.
    """
    if F16_GGUF.exists():
        return
    step("3. Convert to 16-bit GGUF (before quantization)")

    # The converter imports these even for models that don't need them.
    # Checking here gives one clear message instead of a long traceback.
    for module in ("numpy", "torch", "sentencepiece"):
        try:
            __import__(module)
        except ImportError:
            sys.exit(f"Missing package '{module}'. Run: pip install {module}")

    env = {**os.environ, "PYTHONPATH": str(LLAMA_SRC / "gguf-py")}
    run([sys.executable, LLAMA_SRC / "convert_hf_to_gguf.py", HF_DIR,
         "--outfile", F16_GGUF, "--outtype", "f16"], env=env)


def quantize():
    """Step 4 (the quantization itself): 16-bit GGUF -> QUANT_TYPE GGUF.

    What happens to the weights:
      - Weights are split into small blocks of 32 values, grouped into
        super-blocks of 256.
      - For each block, llama-quantize stores a scale and a minimum, then
        rounds every weight to one of 16 levels (4 bits) between them.
      - "_M" (medium) keeps some sensitive tensors (parts of attention and
        feed-forward) at 6 bits, so Q4_K_M averages roughly 5 bits per weight.

    Before: 16 bits per weight.  After: about 5 bits per weight.
    So the file is about 3x smaller, it loads faster, and it generates
    faster on a CPU (generation speed is limited by how fast the weights
    can be read from memory). The cost is a small rounding error in every
    weight, which slightly changes the model's answers.
    """
    if QUANT_GGUF.exists():
        return
    step(f"4. Quantize to {QUANT_TYPE}")
    run([find_tool("llama-quantize.exe"), F16_GGUF, QUANT_GGUF, QUANT_TYPE])


def report_sizes():
    """Print the before/after file sizes and the effective bits per weight.

    The F16 file uses 16 bits per weight, so the quantized file's bits per
    weight is about 16 x (quantized size / F16 size). It's approximate,
    because both files also contain the same tokenizer and metadata.
    """
    step("Before vs after quantization: size")
    before, after = size_mb(F16_GGUF), size_mb(QUANT_GGUF)
    print(f"Before  {F16_GGUF.name:<28} {before:7,.0f} MB   16.0 bits/weight")
    print(f"After   {QUANT_GGUF.name:<28} {after:7,.0f} MB   "
          f"~{16 * after / before:.1f} bits/weight")
    print(f"{before / after:.1f}x smaller, saves {before - after:,.0f} MB")



def wait_until_ready(server, base_url, timeout=120):
    """Poll llama-server's /health endpoint until the model is loaded.

    /health returns 503 while loading and {"status": "ok"} when ready.
    If the server process dies (server.poll() is not None), stop
    immediately and point at the log instead of waiting for the timeout.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if server.poll() is not None:
            sys.exit(f"llama-server exited early, see {SERVER_LOG}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                if json.load(r).get("status") == "ok":
                    return
        except OSError:  # not listening yet, or 503 while the model loads
            pass
        time.sleep(1)
    sys.exit(f"llama-server not ready after {timeout}s, see {SERVER_LOG}")


def chat(base_url, prompt):
    """Send one question to llama-server's OpenAI-style chat API.

    temperature=0 always picks the most likely next token, so differences
    between the two models come from quantization, not random sampling.
    Qwen3 "thinks" out loud by default; enable_thinking=False gives a
    direct answer.
    """
    body = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 512,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    request = urllib.request.Request(f"{base_url}/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as r:
        return json.load(r)


def ask_model(model_path: Path, label):
    """Start llama-server with one model, ask PROMPT, then stop the server.

    Returns tokens per second (or None). The server's output goes to
    SERVER_LOG. try/finally makes sure the server is stopped even if
    something fails, so it doesn't keep the port busy.
    """
    step(f"Ask the {label} model ({model_path.name})")
    base_url = f"http://127.0.0.1:{PORT}"
    with open(SERVER_LOG, "w") as log:
        server = subprocess.Popen(
            [str(find_tool("llama-server.exe")), "-m", str(model_path),
             "--port", str(PORT), "-c", "4096"],
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            wait_until_ready(server, base_url)
            start = time.time()
            response = chat(base_url, PROMPT)
            seconds = time.time() - start
        finally:
            server.terminate()
            server.wait()

    print(response["choices"][0]["message"]["content"].strip())
    tokens = response.get("usage", {}).get("completion_tokens")
    if not tokens:
        return None
    speed = tokens / seconds
    print(f"\n{tokens} tokens in {seconds:.1f}s ({speed:.1f} tokens/s)")
    return speed


def compare_models():
    """Step 5: ask the BEFORE (F16) and AFTER (quantized) models the same
    question, then compare their speed.

    What to expect: the quantized model is noticeably faster on a CPU, and
    its answer is similar but usually not word-for-word identical. Small
    models like this 0.6B lose a bit more quality at 4-bit than big ones.
    """
    print(f"\nQ: {PROMPT}")
    before = ask_model(F16_GGUF, "BEFORE (16-bit)")
    after = ask_model(QUANT_GGUF, f"AFTER ({QUANT_TYPE})")

    if before and after:
        step("Before vs after quantization: speed")
        print(f"Before (F16):     {before:6.1f} tokens/s")
        print(f"After  ({QUANT_TYPE}): {after:6.1f} tokens/s")
        print(f"{after / before:.1f}x faster")



if __name__ == "__main__":
    # Runs only when you start this file directly, not when it's imported.
    # Keep exactly ONE of these blocks, at the very bottom of the file:
    # Python runs the file top to bottom, so a block placed earlier would
    # run before the functions below it exist.
    setup_llama_cpp()
    download_model()
    convert_to_f16()
    quantize()
    report_sizes()
    compare_models()
    print(f"\nChat in the terminal:\n  {find_tool('llama-cli.exe')} -m {QUANT_GGUF}")
