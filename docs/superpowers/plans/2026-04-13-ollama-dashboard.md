# Ollama AI Control Center Dashboard — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Streamlit dashboard that shows live TPS, GPU VRAM usage, GPU utilisation %, CPU, and RAM while chatting with a local Ollama model (Gemma 4 26B).

**Architecture:** Single-page Streamlit app with a sidebar for system stats and a main chat panel. GPU stats are read via Windows Performance Counters (subprocess + PowerShell) for used VRAM and utilisation, plus `winreg` (Python stdlib) for total VRAM capacity — no third-party GPU SDK required, works with AMD. Accurate TPS comes from Ollama's own `eval_count`/`eval_duration` fields in the final streaming chunk.

**Hardware context:**
- GPU: AMD Radeon RX 7900 XTX — 24 GB GDDR6
- RAM: 64 GB system memory
- OS: Windows 11 Pro
- `pynvml` and `GPUtil` are NVIDIA-only — do NOT use them here

**VRAM budget note:** Gemma 4 26B at Q4_K_M quantisation ≈ 14 GB VRAM. At Q8 it exceeds 24 GB and will not fit. If Ollama pulls the Q8 variant and hangs, switch to Q4: `ollama pull gemma4:26b-q4_K_M`

**Tech Stack:** Python 3.14, Streamlit, ollama-python, psutil, winreg (stdlib), subprocess/PowerShell

**Claude Code note:** Claude Code is hardwired to Anthropic's API and cannot be redirected to a local Ollama instance. This dashboard monitors GPU VRAM at the hardware level — it will show usage regardless of which app is consuming the GPU (Ollama, other inference tools, etc.).

---

## File Structure

```
D:\playground\Local_AI_Control_Center_Ollama\
├── requirements.txt          ← pinned deps, reproducible installs
├── src\
│   └── dashboard.py          ← entire Streamlit app
├── venv\                     ← already created and pip installed
└── logs\                     ← already created (future use)
```

---

## Task 1: Create `requirements.txt` and install dependencies

**Files:**
- Create: `requirements.txt`

- [ ] **Step 1: Write `requirements.txt`**

Save as `D:\playground\Local_AI_Control_Center_Ollama\requirements.txt`:

```
streamlit>=1.35.0
ollama>=0.2.0
psutil>=5.9.0
```

No GPU-specific library needed — Windows Performance Counters and `winreg` are built into Windows and Python's stdlib.

- [ ] **Step 2: Install into the existing venv**

Run from `D:\playground\Local_AI_Control_Center_Ollama\`:
```bash
venv/Scripts/pip install -r requirements.txt
```

Expected output ends with:
```
Successfully installed streamlit-... ollama-... psutil-...
```

- [ ] **Step 3: Smoke-test PowerShell GPU counter access**

This verifies that Windows Performance Counters can see your AMD GPU before writing any app code:

```bash
powershell -NoProfile -Command "Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue | Select-Object -ExpandProperty CounterSamples | Select-Object InstanceName, CookedValue"
```

Expected output (instance names contain hardware IDs, values are bytes):
```
InstanceName                                          CookedValue
------------                                          -----------
luid_0x00000000_0x0000xxxx_phys_0\engtype_copy             0
luid_0x00000000_0x0000xxxx_phys_0                    5368709120
...
```

The row without an `\engtype_*` suffix is your GPU's total dedicated VRAM in use. If the command returns nothing, enable "GPU Performance Counters" in Windows: Settings → System → Display → Graphics Settings → Hardware-accelerated GPU scheduling (enable and reboot).

---

## Task 2: Write the GPU stats helper

**Files:**
- Create: `src/dashboard.py`

- [ ] **Step 1: Create `src/dashboard.py` with GPU and system helpers**

```python
import json
import subprocess
import winreg
import psutil


# ── Total VRAM from Windows registry (64-bit safe, avoids WMI's 4 GB cap) ────
def _read_vram_total_mb() -> int:
    """Read GPU total VRAM from registry. Returns MB, 0 on failure."""
    key_path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    best = 0
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as base:
            idx = 0
            while True:
                try:
                    name = winreg.EnumKey(base, idx)
                    with winreg.OpenKey(base, name) as sub:
                        try:
                            mem, _ = winreg.QueryValueEx(sub, "HardwareInformation.MemorySize")
                            if isinstance(mem, int) and mem > best:
                                best = mem
                        except FileNotFoundError:
                            pass
                    idx += 1
                except OSError:
                    break
    except Exception:
        pass
    return best // 1024 ** 2


def _read_gpu_name() -> str:
    """Read GPU display name from registry."""
    key_path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as base:
            idx = 0
            while True:
                try:
                    name = winreg.EnumKey(base, idx)
                    with winreg.OpenKey(base, name) as sub:
                        try:
                            desc, _ = winreg.QueryValueEx(sub, "DriverDesc")
                            if desc and ("AMD" in desc or "Radeon" in desc or "NVIDIA" in desc):
                                return desc
                        except FileNotFoundError:
                            pass
                    idx += 1
                except OSError:
                    break
    except Exception:
        pass
    return "GPU"


# ── Cached at import time (static values) ─────────────────────────────────────
_GPU_NAME = _read_gpu_name()
_VRAM_TOTAL_MB = _read_vram_total_mb()

# PowerShell script — runs in ~200 ms, called on each sidebar refresh
_PS_SCRIPT = r"""
$mem = Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue
$eng = Get-Counter '\GPU Engine(*)\Utilization Percentage' -ErrorAction SilentlyContinue

$vram_used = 0
if ($mem) {
    # Sum all instances that are NOT engtype sub-instances (top-level adapter rows)
    $vram_used = ($mem.CounterSamples |
        Where-Object { $_.InstanceName -notlike '*\*' } |
        Measure-Object CookedValue -Sum).Sum
}

$util = 0
if ($eng) {
    # 3D engine utilisation is the most relevant metric for inference
    $util = ($eng.CounterSamples |
        Where-Object { $_.InstanceName -like '*engtype_3d*' } |
        Measure-Object CookedValue -Maximum).Maximum
    if (-not $util) { $util = 0 }
}

[pscustomobject]@{
    vram_used_bytes = [long]$vram_used
    util_pct        = [int][math]::Round($util)
} | ConvertTo-Json -Compress
"""


def get_gpu_stats() -> dict:
    """Return GPU VRAM used/total (MB) and utilisation % via Windows perf counters."""
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _PS_SCRIPT],
            capture_output=True,
            text=True,
            timeout=6,
        )
        if result.returncode == 0 and result.stdout.strip():
            data = json.loads(result.stdout.strip())
            return {
                "name": _GPU_NAME,
                "vram_used_mb": data["vram_used_bytes"] // 1024 ** 2,
                "vram_total_mb": _VRAM_TOTAL_MB,
                "util_pct": data["util_pct"],
            }
    except Exception:
        pass
    return {"name": _GPU_NAME, "vram_used_mb": 0, "vram_total_mb": _VRAM_TOTAL_MB, "util_pct": 0}


def get_system_stats() -> dict:
    """Return CPU % and system RAM used/total."""
    vm = psutil.virtual_memory()
    return {
        "cpu_pct": psutil.cpu_percent(interval=None),
        "ram_used_gb": vm.used / 1024 ** 3,
        "ram_total_gb": vm.total / 1024 ** 3,
        "ram_pct": vm.percent,
    }
```

- [ ] **Step 2: Smoke-test the helpers**

```bash
venv/Scripts/python -c "
import sys; sys.path.insert(0, '.')
from src.dashboard import get_gpu_stats, get_system_stats, _GPU_NAME, _VRAM_TOTAL_MB
print('GPU name :', _GPU_NAME)
print('VRAM total:', _VRAM_TOTAL_MB, 'MB')
print('GPU stats :', get_gpu_stats())
print('Sys stats :', get_system_stats())
"
```

Expected (your values will differ):
```
GPU name : AMD Radeon RX 7900 XTX
VRAM total: 24576 MB
GPU stats : {'name': 'AMD Radeon RX 7900 XTX', 'vram_used_mb': 512, 'vram_total_mb': 24576, 'util_pct': 3}
Sys stats : {'cpu_pct': 8.0, 'ram_used_gb': 12.4, 'ram_total_gb': 64.0, 'ram_pct': 19.4}
```

If `vram_total_mb` returns `0`, the registry path wasn't found. Run this to diagnose:
```bash
powershell -Command "Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0000' | Select-Object DriverDesc, 'HardwareInformation.MemorySize'"
```

---

## Task 3: Write the Streamlit sidebar

**Files:**
- Modify: `src/dashboard.py`

- [ ] **Step 1: Append page config and `render_sidebar()` to `src/dashboard.py`**

```python
import streamlit as st

st.set_page_config(page_title="AI Control Center", layout="wide", page_icon="🖥️")


def render_sidebar(model_default: str = "gemma4:26b") -> str:
    """Render system stats sidebar. Returns chosen model name."""
    with st.sidebar:
        st.title("🖥️ System Monitor")

        gpu = get_gpu_stats()
        sys_s = get_system_stats()

        # GPU section
        st.subheader(f"GPU")
        st.caption(gpu["name"])
        vram_pct = (gpu["vram_used_mb"] / gpu["vram_total_mb"] * 100) if gpu["vram_total_mb"] else 0
        st.metric("VRAM Used", f"{gpu['vram_used_mb']:,} MB",
                  f"{vram_pct:.1f}% of {gpu['vram_total_mb']:,} MB")
        st.metric("GPU Utilisation", f"{gpu['util_pct']}%")
        st.progress(min(int(vram_pct), 100), text="VRAM")

        st.divider()

        # System section
        st.subheader("Host")
        st.metric("CPU", f"{sys_s['cpu_pct']}%")
        st.metric("RAM", f"{sys_s['ram_used_gb']:.1f} / {sys_s['ram_total_gb']:.0f} GB",
                  f"{sys_s['ram_pct']}%")
        st.progress(min(int(sys_s["ram_pct"]), 100), text="RAM")

        st.divider()

        # Settings
        st.subheader("⚙️ Settings")
        model = st.text_input("Model", value=model_default,
                              help="Any model shown by `ollama list`")
        if st.button("🔄 Refresh Stats"):
            st.rerun()

    return model
```

- [ ] **Step 2: Quick visual check — sidebar only**

```bash
venv/Scripts/python -m streamlit run src/dashboard.py
```

Expected: Browser opens at `http://localhost:8501`. Sidebar shows "AMD Radeon RX 7900 XTX", VRAM bar, CPU %, RAM used/total in GB. Main panel is blank. Confirm VRAM total reads ~24576 MB and RAM total reads ~64 GB. Stop with `Ctrl+C`.

---

## Task 4: Write the chat panel with accurate TPS tracking

**Files:**
- Modify: `src/dashboard.py`

**Key insight for TPS:** Ollama's final streaming chunk (where `chunk["done"] == True`) contains:
- `chunk["eval_count"]` — number of tokens generated
- `chunk["eval_duration"]` — nanoseconds spent on generation

`TPS = eval_count / (eval_duration / 1_000_000_000)`

This is the only accurate way. Counting chunks is wrong because one chunk can contain multiple tokens.

- [ ] **Step 1: Add imports at the very top of `src/dashboard.py`** (before existing code)

```python
import json
import subprocess
import winreg
import psutil
import ollama
```

Replace the existing `import json`, `import subprocess`, `import winreg`, `import psutil` lines with this single block (avoids duplicates).

- [ ] **Step 2: Append `main()` to `src/dashboard.py`**

```python
def main():
    model_name = render_sidebar()

    st.title("🚀 AI Control Center")

    # ── Session state ─────────────────────────────────────────────────────────
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_tps" not in st.session_state:
        st.session_state.last_tps = None
    if "last_tokens" not in st.session_state:
        st.session_state.last_tokens = None

    # ── Post-response metrics banner ──────────────────────────────────────────
    if st.session_state.last_tps is not None:
        gpu = get_gpu_stats()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("TPS", f"{st.session_state.last_tps:.2f} tok/s")
        c2.metric("Tokens", st.session_state.last_tokens)
        c3.metric("VRAM Used", f"{gpu['vram_used_mb']:,} MB")
        c4.metric("GPU Util", f"{gpu['util_pct']}%")

    st.divider()

    # ── Chat history ──────────────────────────────────────────────────────────
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ── Input ─────────────────────────────────────────────────────────────────
    if prompt := st.chat_input("Ask Gemma anything…"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            full_response = ""
            final_tps = None
            final_tokens = None

            try:
                stream = ollama.chat(
                    model=model_name,
                    messages=st.session_state.messages,
                    stream=True,
                )
                for chunk in stream:
                    delta = chunk["message"]["content"]
                    full_response += delta
                    placeholder.markdown(full_response + "▌")

                    if chunk.get("done"):
                        eval_count = chunk.get("eval_count", 0)
                        eval_duration_ns = chunk.get("eval_duration") or 1
                        final_tps = eval_count / (eval_duration_ns / 1_000_000_000)
                        final_tokens = eval_count

                placeholder.markdown(full_response)

            except ollama.ResponseError as exc:
                st.error(f"Ollama error: {exc}")
                st.info("Make sure Ollama is running: open a terminal and run `ollama serve`")
                return
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")
                return

        st.session_state.messages.append({"role": "assistant", "content": full_response})
        st.session_state.last_tps = final_tps
        st.session_state.last_tokens = final_tokens
        st.rerun()


main()
```

- [ ] **Step 3: Full end-to-end test**

Verify Ollama is running and the model is loaded:
```bash
ollama list
```
Expected: `gemma4:26b` appears in the list.

Launch dashboard:
```bash
venv/Scripts/python -m streamlit run src/dashboard.py
```

Test sequence:
1. Browser opens at `http://localhost:8501`
2. Type: `What is 2 + 2? Answer in one sentence.`
3. Watch streaming response appear with the cursor `▌`
4. After completion: verify the 4-metric banner shows TPS, token count, VRAM used, GPU util
5. Click "Refresh Stats" in sidebar — VRAM should reflect the loaded model (~14 GB for Gemma 4 26B Q4)

Expected TPS for Gemma 4 26B Q4 on AMD 7900 XTX: **8–25 tok/s** (AMD via ROCm/Vulkan backend in Ollama)

---

## Task 5: Commit

**Files:**
- New: `requirements.txt`, `src/dashboard.py`

- [ ] **Step 1: Initialise git and commit**

```bash
cd /d/playground/Local_AI_Control_Center_Ollama
git init
git add requirements.txt src/dashboard.py
git commit -m "feat: Ollama AI Control Center — AMD GPU VRAM, TPS, CPU/RAM monitoring"
```

Expected:
```
[main (root-commit) xxxxxxx] feat: Ollama AI Control Center — AMD GPU VRAM, TPS, CPU/RAM monitoring
 2 files changed, N insertions(+)
```

---

## Launch SOP

Every session:

```bash
# Git Bash from D:\playground\Local_AI_Control_Center_Ollama
source venv/Scripts/activate
streamlit run src/dashboard.py
# Open http://localhost:8501
```

PowerShell variant:
```powershell
.\venv\Scripts\Activate.ps1
streamlit run src/dashboard.py
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| VRAM always shows 0 MB | Run the `Get-Counter` smoke test from Task 1 Step 3. Enable Hardware-accelerated GPU Scheduling in Windows Settings and reboot. |
| VRAM total shows 0 | Run the registry diagnostic from Task 2 Step 2. Try subkey `0001` instead of `0000`. |
| TPS shows `None` after response | Ollama version too old — run `ollama update`. The `eval_count`/`eval_duration` fields require Ollama ≥ 0.1.20. |
| Model fails to load / hangs | Gemma 4 26B Q8 exceeds 24 GB. Switch to Q4: `ollama pull gemma4:26b-q4_K_M` then type `gemma4:26b-q4_K_M` in the model field. |
| PowerShell script times out | Increase `timeout=6` in `get_gpu_stats()` to `timeout=10`. |
