"""Flash compiled TinyTools sketch + `.ttbin` weights to Seeed XIAO ESP32-S3 Sense
and capture structured `BENCH_JSON` telemetry over USB CDC Serial.

Usage (runs esptool + serial capture; requires /dev/ttyACM0 access):
  uv run -q --with pyserial python -I firmware/tinytools_esp32/flash_and_capture.py \
      --build_dir /tmp/tt_build --ttbin /tmp/1m_mtp3.ttbin --port /dev/ttyACM0
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import serial

ESPTOOL = Path.home() / ".arduino15/packages/esp32/tools/esptool_py/5.3.1/esptool"
ARDUINO_CLI = Path.home() / ".local/bin/arduino-cli"
WEIGHTS_OFFSET = "0x190000"
REPO_ROOT = Path(__file__).resolve().parents[2]
HW_JSON = REPO_ROOT / "results/hardware_xiao_esp32s3.json"


def flash_sketch_and_weights(sketch_dir: Path, build_dir: Path, ttbin: Path, port: str) -> None:
    print(f"[Flash] Uploading sketch from {build_dir} to {port}...", flush=True)
    subprocess.run(
        [
            str(ARDUINO_CLI),
            "upload",
            "--profile",
            "xiao",
            "--port",
            port,
            "--input-dir",
            str(build_dir),
            str(sketch_dir),
        ],
        check=True,
    )
    time.sleep(1.0)
    print(f"[Flash] Writing weights {ttbin} ({ttbin.stat().st_size / 1024:.1f} KB) to {WEIGHTS_OFFSET}...", flush=True)
    subprocess.run(
        [
            str(ESPTOOL),
            "--chip",
            "esp32s3",
            "--port",
            port,
            "--baud",
            "921600",
            "write-flash",
            "-z",
            WEIGHTS_OFFSET,
            str(ttbin),
        ],
        check=True,
    )


def capture_telemetry(port: str, timeout_s: int = 180) -> dict:
    print(f"[Serial] Waiting for BENCH_JSON on {port} (timeout={timeout_s}s)...", flush=True)
    time.sleep(1.5)
    deadline = time.time() + timeout_s
    ser = None
    while time.time() < deadline:
        try:
            ser = serial.Serial(port, 115200, timeout=1.0)
            ser.dtr = True
            ser.rts = False
            break
        except Exception:
            time.sleep(0.5)
    if ser is None:
        raise RuntimeError(f"Could not open serial port {port}")

    try:
        while time.time() < deadline:
            raw = ser.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            print(f"  [XIAO] {line}", flush=True)
            if line.startswith("BENCH_JSON:"):
                payload = json.loads(line[len("BENCH_JSON:") :].strip())
                return payload
    finally:
        ser.close()
    raise TimeoutError(f"Timed out waiting for BENCH_JSON on {port}")


def save_hardware_result(payload: dict) -> None:
    if HW_JSON.exists():
        data = json.loads(HW_JSON.read_text(encoding="utf-8"))
    else:
        data = {
            "board": "Seeed Studio XIAO ESP32-S3 Sense",
            "specs": "Dual-core Xtensa LX7 @ 240 MHz, 8 MB OPI PSRAM, 8 MB Flash",
            "models": {},
        }
    mid = payload["model"]
    data["models"][f"{mid}_std"] = {
        "model_id": mid,
        "quant": "Q4_0 (FP32-act)",
        "mode": "standard",
        "weights_kb": payload["weights_kb"],
        "load_ms": payload["load_ms"],
        "used_psram_kb": payload["used_psram_kb"],
        "free_psram_kb": payload["free_psram_kb"],
        "used_sram_kb": payload["used_sram_kb"],
        "free_sram_kb": payload["free_sram_kb"],
        "prefill_ms": payload["prefill_ms"],
        "decode_tok_s": payload["std_tok_s"],
        "ms_per_cmd": payload["std_ms"],
        "avg_tokens": payload["avg_tokens"],
        "bit_exact": f"{payload['std_exact_ref']}/{payload['n']} ref",
        "wall_speedup": 1.0,
    }
    data["models"][f"{mid}_q8act"] = {
        "model_id": mid,
        "quant": "Q4_0 (Q8_0-act)",
        "mode": "standard-q8act",
        "weights_kb": payload["weights_kb"],
        "used_psram_kb": payload["used_psram_kb"],
        "free_psram_kb": payload["free_psram_kb"],
        "free_sram_kb": payload["free_sram_kb"],
        "prefill_ms": payload["prefill_ms"],
        "decode_tok_s": payload["q8_tok_s"],
        "ms_per_cmd": payload["q8_ms"],
        "avg_tokens": payload["avg_tokens"],
        "bit_exact": f"{payload['q8_exact_std']}/{payload['n']} std",
        "wall_speedup": round(payload["std_ms"] / max(payload["q8_ms"], 1e-3), 2),
    }
    if payload.get("mtp_heads", 0) > 0:
        data["models"][mid] = {
            "model_id": mid,
            "quant": "Q4_0 (FP32-act)",
            "mode": f"MTP-{payload['mtp_heads']} spec",
            "weights_kb": payload["weights_kb"],
            "used_psram_kb": payload["used_psram_kb"],
            "free_psram_kb": payload["free_psram_kb"],
            "free_sram_kb": payload["free_sram_kb"],
            "prefill_ms": payload["prefill_ms"],
            "decode_tok_s": round(payload["avg_tokens"] / max((payload["mtp_ms"] - payload["prefill_ms"]) / 1000.0, 1e-3), 2),
            "ms_per_cmd": payload["mtp_ms"],
            "avg_tokens": payload["avg_tokens"],
            "mtp_passes": payload["mtp_passes"],
            "pass_speedup": payload["pass_speedup"],
            "wall_speedup": payload["wall_speedup"],
            "bit_exact": f"{payload['mtp_bit_exact']}/{payload['n']} exact",
        }
    HW_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"[Saved] {HW_JSON}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build_dir", type=Path, required=True)
    ap.add_argument("--ttbin", type=Path, required=True)
    ap.add_argument("--port", type=str, default="/dev/ttyACM0")
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--capture_only", action="store_true")
    args = ap.parse_args()

    sketch_dir = Path(__file__).resolve().parent
    if not args.capture_only:
        flash_sketch_and_weights(sketch_dir, args.build_dir, args.ttbin, args.port)
    payload = capture_telemetry(args.port, timeout_s=args.timeout)
    save_hardware_result(payload)


if __name__ == "__main__":
    main()
