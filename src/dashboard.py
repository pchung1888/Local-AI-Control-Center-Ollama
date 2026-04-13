import json
import subprocess
import winreg
import psutil


# ── GPU name + total VRAM from registry (single pass, 64-bit safe) ────────────
def _read_gpu_info() -> tuple[str, int]:
    """Return (gpu_name, vram_mb) from the adapter subkey with the largest VRAM.
    Reads winreg once, skips non-adapter subkeys, avoids name/VRAM mismatch on
    multi-GPU systems. Uses qwMemorySize (Int64) to avoid the 4 GB UInt32 cap."""
    key_path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    best_vram = 0
    best_name = "GPU"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as base:
            idx = 0
            while True:
                try:
                    subkey_name = winreg.EnumKey(base, idx)
                    idx += 1
                    if not subkey_name.isdigit():
                        continue  # skip "Properties", "Configuration", etc.
                    with winreg.OpenKey(base, subkey_name) as sub:
                        # Read VRAM — prefer 64-bit field, fall back to 32-bit
                        vram = 0
                        for field in ("HardwareInformation.qwMemorySize",
                                      "HardwareInformation.MemorySize"):
                            try:
                                val, _ = winreg.QueryValueEx(sub, field)
                                if isinstance(val, int) and val > 0:
                                    vram = val
                                    break
                            except FileNotFoundError:
                                pass
                        if vram <= best_vram:
                            continue
                        # This adapter has more VRAM — also grab its name
                        try:
                            name, _ = winreg.QueryValueEx(sub, "DriverDesc")
                        except FileNotFoundError:
                            name = "GPU"
                        best_vram = vram
                        best_name = name
                except OSError:
                    break
    except Exception:
        pass
    return best_name, best_vram // 1024 ** 2


# ── Cached at import time (static values) ─────────────────────────────────────
_GPU_NAME, _VRAM_TOTAL_MB = _read_gpu_info()

# AMD GPU counters on Windows have a ~5 s natural sampling interval.
# Running Get-Counter synchronously blocks for that long and races the timeout.
# Solution: background thread polls continuously; get_gpu_stats() reads the cache instantly.

_PS_SCRIPT = r"""
$all = Get-Counter @(
    '\GPU Adapter Memory(*)\Dedicated Usage',
    '\GPU Engine(*)\Utilization Percentage'
) -ErrorAction SilentlyContinue

$vram_used = 0
$util = 0

if ($all -and $all.CounterSamples.Count -gt 0) {
    $mem_rows = $all.CounterSamples | Where-Object { $_.Path -like '*Adapter Memory*' -and $_.InstanceName -notlike '*engtype_*' }
    if ($mem_rows) {
        $s = ($mem_rows | Measure-Object CookedValue -Sum).Sum
        if ($s) { $vram_used = $s }
    }
    # Sum all 3D engine processes — gives total GPU 3D load across all apps, capped at 100
    $eng_rows = $all.CounterSamples | Where-Object {
        $_.Path -like '*Engine*' -and $_.InstanceName -like '*engtype_3d*'
    }
    if ($eng_rows) {
        $s = ($eng_rows | Measure-Object CookedValue -Sum).Sum
        if ($s) { $util = [int][math]::Min([math]::Round($s), 100) }
    }
}

[pscustomobject]@{ vram_used_bytes=[long]$vram_used; util_pct=$util } | ConvertTo-Json -Compress
"""

import threading as _threading

_gpu_cache: dict = {"name": _GPU_NAME, "vram_used_mb": 0, "vram_total_mb": _VRAM_TOTAL_MB, "util_pct": 0}
_gpu_cache_lock = _threading.Lock()


def _gpu_poll_loop() -> None:
    """Background thread: runs PowerShell every ~5 s and updates the cache."""
    while True:
        try:
            result = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", _PS_SCRIPT],
                capture_output=True, text=True, timeout=15,
            )
            if result.returncode == 0 and result.stdout.strip():
                data = json.loads(result.stdout.strip())
                with _gpu_cache_lock:
                    _gpu_cache["vram_used_mb"] = data["vram_used_bytes"] // 1024 ** 2
                    _gpu_cache["util_pct"] = data["util_pct"]
        except Exception:
            pass  # keep looping; next iteration will retry


_threading.Thread(target=_gpu_poll_loop, daemon=True, name="gpu-poll").start()


def get_gpu_stats() -> dict:
    """Return cached GPU stats (updated every ~5 s by background thread)."""
    with _gpu_cache_lock:
        return dict(_gpu_cache)


def get_system_stats() -> dict:
    """Return CPU % and system RAM used/total."""
    vm = psutil.virtual_memory()
    return {
        "cpu_pct": psutil.cpu_percent(interval=None),
        "ram_used_gb": vm.used / 1024 ** 3,
        "ram_total_gb": vm.total / 1024 ** 3,
        "ram_pct": vm.percent,
    }


import ollama
import streamlit as st

st.set_page_config(page_title="AI Control Center", layout="wide", page_icon="🖥️")


@st.fragment(run_every=3)
def _live_stats() -> None:
    """Polls GPU and system stats every 3 seconds independently of the chat."""
    import datetime
    gpu = get_gpu_stats()
    sys_s = get_system_stats()

    vram_pct = (gpu["vram_used_mb"] / gpu["vram_total_mb"] * 100) if gpu["vram_total_mb"] else 0
    st.subheader("GPU")
    st.caption(gpu["name"])
    st.metric("VRAM Used", f"{gpu['vram_used_mb']:,} MB",
              f"{vram_pct:.1f}% of {gpu['vram_total_mb']:,} MB")
    st.metric("GPU Utilisation", f"{gpu['util_pct']}%")
    st.progress(min(int(vram_pct), 100), text="VRAM")

    st.divider()

    st.subheader("Host")
    st.metric("CPU", f"{sys_s['cpu_pct']}%")
    st.metric("RAM", f"{sys_s['ram_used_gb']:.1f} / {sys_s['ram_total_gb']:.0f} GB",
              f"{sys_s['ram_pct']}%")
    st.progress(min(int(sys_s["ram_pct"]), 100), text="RAM")

    st.caption(f"Updated {datetime.datetime.now().strftime('%H:%M:%S')}")


def _get_ollama_models() -> list[str]:
    """Return list of locally available Ollama model names."""
    try:
        result = ollama.list()
        # ollama.list() returns a ListResponse with a .models attribute (Pydantic)
        # or a dict with a "models" key (older versions)
        models = result.models if hasattr(result, "models") else result.get("models", [])
        names = []
        for m in models:
            name = m.model if hasattr(m, "model") else m.get("model") or m.get("name", "")
            if name:
                names.append(name)
        return sorted(names) if names else []
    except Exception:
        return []


def render_sidebar() -> str:
    """Render system stats sidebar. Returns chosen model name."""
    with st.sidebar:
        st.title("🖥️ System Monitor")
        _live_stats()
        st.divider()
        st.subheader("⚙️ Settings")
        models = _get_ollama_models()

        # Restore last selection from URL so it survives page refresh
        saved = st.query_params.get("model", "")

        if models:
            idx = models.index(saved) if saved in models else 0
            model = st.selectbox("Model", options=models, index=idx)
            # Write selection back to URL so refresh keeps it
            st.query_params["model"] = model
        else:
            model = st.text_input("Model", value=saved,
                                  help="Could not reach Ollama — type a model name manually")
            if model:
                st.query_params["model"] = model

    return model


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
    if "last_vram_mb" not in st.session_state:
        st.session_state.last_vram_mb = 0
    if "last_gpu_util" not in st.session_state:
        st.session_state.last_gpu_util = 0

    # ── Post-response metrics banner ──────────────────────────────────────────
    if st.session_state.last_tps is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("TPS", f"{st.session_state.last_tps:.2f} tok/s")
        c2.metric("Tokens", st.session_state.last_tokens)
        c3.metric("VRAM Used", f"{st.session_state.last_vram_mb:,} MB")
        c4.metric("GPU Util", f"{st.session_state.last_gpu_util}%")

    st.divider()

    # ── Chat history ──────────────────────────────────────────────────────────
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ── Input ─────────────────────────────────────────────────────────────────
    if prompt := st.chat_input(f"Ask {model_name}…"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            full_response = ""
            final_tps = None
            final_tokens = None

            try:
                import time as _time
                stream = ollama.chat(
                    model=model_name,
                    messages=st.session_state.messages,
                    stream=True,
                )
                _start = _time.monotonic()
                _token_count = 0
                for chunk in stream:
                    # Extract text delta — supports both Pydantic objects and dicts
                    if hasattr(chunk, "get"):
                        delta = chunk.get("message", {}).get("content", "") or ""
                    else:
                        msg = getattr(chunk, "message", None)
                        delta = getattr(msg, "content", "") or ""

                    if delta:
                        _token_count += 1
                        full_response += delta
                        placeholder.markdown(full_response + "▌")

                    # Check for final stats chunk (may or may not have delta)
                    done = chunk.get("done") if hasattr(chunk, "get") else getattr(chunk, "done", False)
                    if done:
                        eval_count = (chunk.get("eval_count") if hasattr(chunk, "get")
                                      else getattr(chunk, "eval_count", None)) or 0
                        eval_duration_ns = (chunk.get("eval_duration") if hasattr(chunk, "get")
                                            else getattr(chunk, "eval_duration", None)) or 0
                        if eval_count > 0 and eval_duration_ns > 0:
                            final_tps = eval_count / (eval_duration_ns / 1_000_000_000)
                            final_tokens = eval_count
                        break

                # Wall-clock fallback — covers AMD/Vulkan backend and any stream that
                # closes without a done=True chunk carrying eval_count/eval_duration
                if final_tps is None and _token_count > 0:
                    elapsed = _time.monotonic() - _start
                    final_tps = _token_count / elapsed if elapsed > 0 else 0
                    final_tokens = _token_count

                placeholder.markdown(full_response)
                # ── Temporary debug ── remove once TPS is confirmed working
                st.caption(f"[debug] tokens={_token_count}  final_tps={final_tps}  final_tokens={final_tokens}")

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
        _gpu = get_gpu_stats()
        st.session_state.last_vram_mb = _gpu["vram_used_mb"]
        st.session_state.last_gpu_util = _gpu["util_pct"]
        st.rerun()


main()
