#!/usr/bin/env bash
set -eo pipefail

echo "[BOOTSTRAP $(date '+%F %T')] Starting Route B A3 bootstrap..."

# 1. Source CANN environment & detect Python lib path
if [ -f /home/developer/Ascend/cann/set_env.sh ]; then
  source /home/developer/Ascend/cann/set_env.sh
elif [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
else
  echo "[ERROR] No CANN set_env.sh found!" >&2
  exit 1
fi

PY_LIB_EXTRA=""
for d in /opt/buildtools/Python-3.11.4/lib /opt/buildtools/python-3.12.*/lib /opt/buildtools/Python-3.12.*/lib; do
  if [ -d "$d" ]; then
    PY_LIB_EXTRA="${PY_LIB_EXTRA}:${d}"
  fi
done
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64${PY_LIB_EXTRA}:${LD_LIBRARY_PATH:-}"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_DISABLE_XET=1
export TASK_QUEUE_ENABLE=2
export COMBINED_ENABLE=1
export CPU_AFFINITY_CONF=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONWARNINGS=ignore
export ASCEND_RT_VISIBLE_DEVICES=0,1
export HCCL_CONNECT_TIMEOUT=180

REPO_DIR="/mnt/workspace/infix-v1-npu-train"
TOK_DIR="/mnt/workspace/infix-v1-base-meta"
DATA_DIR="/mnt/workspace/infix-v1-data"
VAL_DIR="${DATA_DIR}/val"
SHARD_DIR="${DATA_DIR}/shards"
RAW_DIR="${DATA_DIR}/raw"
RUN_DIR="/mnt/workspace/infix-v1-runs/route_b_a3"
mkdir -p "$TOK_DIR" "$VAL_DIR" "$SHARD_DIR" "$RAW_DIR" "$RUN_DIR"

# 2. Check disk & NPU environment
df -h /mnt/workspace
python3 -c "import torch, torch_npu, triton; n=torch.npu.device_count(); print('ENV:', torch.__version__, torch_npu.__version__, triton.__version__, 'devs=', n, torch.npu.get_device_name(0)); assert n >= 2, f'Expected >=2 NPU dies, got {n}'"

# 3. Install missing Python packages only
python3 - <<'PY'
import importlib, subprocess, sys
needed = []
for mod, pkg in [
    ("pyarrow", "pyarrow==18.1.0"),
    ("huggingface_hub", "huggingface_hub"),
    ("tokenizers", "tokenizers"),
    ("transformers", "transformers==4.56.2"),
]:
    try:
        importlib.import_module(mod)
    except Exception:
        needed.append(pkg)
if needed:
    print("[PIP] Installing:", needed, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *needed])
else:
    print("[PIP] All deps already present.", flush=True)
PY

# 4. Download InfiX-V1-base tokenizer files (via hf-mirror.com)
python3 - <<'PY'
import os, shutil
from pathlib import Path
from huggingface_hub import hf_hub_download

tok_dir = Path("/mnt/workspace/infix-v1-base-meta")
tok_dir.mkdir(parents=True, exist_ok=True)
for fn in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
    dst = tok_dir / fn
    if dst.exists() and dst.stat().st_size > 100:
        print(f"[TOK SKIP] {dst} ({dst.stat().st_size} bytes)", flush=True)
        continue
    p = hf_hub_download(
        repo_id="InfiX-ai/InfiX-V1-base",
        filename=fn,
        repo_type="model",
        local_dir=str(tok_dir),
    )
    print(f"[TOK OK] {p} ({Path(p).stat().st_size} bytes)", flush=True)
sz = (tok_dir / "tokenizer.json").stat().st_size
assert sz > 1_000_000, f"Unexpected tokenizer.json size: {sz}"
PY

# 5. Build 3 strictly disjoint val.bin sets (2,097,152 uint32 tokens from parquet shard 0)
python3 - <<'PY'
import json, os, shutil
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

VAL_TOKENS = 2_097_152
VAL_BYTES = VAL_TOKENS * 4
tok_dir = Path("/mnt/workspace/infix-v1-base-meta")
tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
eos_id = 1
raw_val = Path("/mnt/workspace/infix-v1-data/raw_val")
raw_val.mkdir(parents=True, exist_ok=True)

specs = [
    ("web", "HuggingFaceFW/fineweb-edu", "sample/10BT/", "text"),
    ("knowledge", "wikimedia/wikipedia", "20231101.en/train-", "text"),
    ("math", "HuggingFaceTB/finemath", "finemath-4plus/train-", "text"),
]
api = HfApi(endpoint=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
for dom, repo_id, prefix, text_col in specs:
    out_dir = Path("/mnt/workspace/infix-v1-data/val") / dom
    out_dir.mkdir(parents=True, exist_ok=True)
    vb = out_dir / "val.bin"
    if vb.exists() and vb.stat().st_size == VAL_BYTES:
        print(f"[VAL SKIP] {dom}: {vb}", flush=True)
        continue
    files = sorted(f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.startswith(prefix) and f.endswith(".parquet"))
    assert files, f"No parquet found for {dom}"
    pq_name = files[0]
    print(f"[VAL DL] {dom} :: {pq_name}", flush=True)
    dl_dir = raw_val / dom
    pq_path = Path(hf_hub_download(repo_id=repo_id, filename=pq_name, repo_type="dataset", local_dir=str(dl_dir)))
    pf = pq.ParquetFile(pq_path)
    col_name = text_col if text_col in pf.schema_arrow.names else pf.schema_arrow.names[0]
    mm = np.memmap(vb, dtype=np.uint32, mode="w+", shape=(VAL_TOKENS,))
    pos = 0
    for rg in range(pf.num_row_groups):
        if pos >= VAL_TOKENS:
            break
        texts = [s.strip() for s in pf.read_row_group(rg, columns=[col_name]).column(col_name).to_pylist() if s and isinstance(s, str) and len(s.strip()) >= 40]
        for i in range(0, len(texts), 512):
            if pos >= VAL_TOKENS:
                break
            encs = tok.encode_batch(texts[i:i+512], add_special_tokens=False)
            for enc in encs:
                ids = enc.ids
                if not ids:
                    continue
                rem = VAL_TOKENS - pos
                arr = np.asarray(ids + [eos_id], dtype=np.uint32)
                take = min(rem, arr.size)
                mm[pos:pos+take] = arr[:take]
                pos += take
                if pos >= VAL_TOKENS:
                    break
    mm.flush()
    del mm
    assert pos == VAL_TOKENS, f"{dom}: only wrote {pos}/{VAL_TOKENS}"
    (out_dir / "meta.json").write_text(json.dumps({"domain": dom, "repo_id": repo_id, "parquet": pq_name, "val_tokens": VAL_TOKENS, "dtype": "uint32"}, indent=2) + "\n")
    shutil.rmtree(dl_dir, ignore_errors=True)
    print(f"[VAL OK] {dom}: {vb} ({vb.stat().st_size} bytes)", flush=True)
shutil.rmtree(raw_val, ignore_errors=True)
PY

# 6. Start streaming shard producer (7.60B tokens, parquet shard 0 strictly skipped)
cd "$REPO_DIR"
if pgrep -f "stream_prepare_15b.py" >/dev/null 2>&1; then
  echo "[STREAM] Already running."
else
  echo "[STREAM] Launching stream_prepare_15b.py (7.60B target)..."
  nohup python3 -u scripts/stream_prepare_15b.py \
    --out-root "$SHARD_DIR" \
    --raw-dir "$RAW_DIR" \
    --tokenizer-dir "$TOK_DIR" \
    --committed-cursors "${RUN_DIR}/committed_cursors.json" \
    --workers 24 \
    --min-free-gb 35 \
    --target-web 4200000000 \
    --target-knowledge 1750000000 \
    --target-math 1650000000 \
    > "${RUN_DIR}/stream_prepare.log" 2>&1 < /dev/null &
  echo $! > "${RUN_DIR}/stream_prepare.pid"
  echo "[STREAM] PID=$(cat ${RUN_DIR}/stream_prepare.pid)"
fi

# 7. Wait until shard_00000.bin AND shard_00001.bin exist for all 3 domains
echo "[WAIT] Waiting for shard_00000.bin & shard_00001.bin on web/knowledge/math..."
for i in $(seq 1 180); do
  ready=1
  for dom in web knowledge math; do
    if [ ! -f "${SHARD_DIR}/${dom}/shard_00000.bin" ] || [ ! -f "${SHARD_DIR}/${dom}/shard_00001.bin" ]; then
      ready=0
    fi
  done
  if [ "$ready" -eq 1 ]; then
    echo "[WAIT OK] Initial 2 shards per domain ready!"
    break
  fi
  if ! pgrep -f "stream_prepare_15b.py" >/dev/null 2>&1; then
    echo "[ERROR] stream_prepare_15b.py exited unexpectedly! Tail:" >&2
    tail -n 30 "${RUN_DIR}/stream_prepare.log" >&2 || true
    exit 1
  fi
  if [ $((i % 6)) -eq 0 ]; then
    echo "[WAIT ${i}] $(ls -1 ${SHARD_DIR}/web/shard_*.bin 2>/dev/null | wc -l)w/$(ls -1 ${SHARD_DIR}/knowledge/shard_*.bin 2>/dev/null | wc -l)k/$(ls -1 ${SHARD_DIR}/math/shard_*.bin 2>/dev/null | wc -l)m shards"
  fi
  sleep 5
done

# 8. Launch Route B Baton 1 (2-die HCCL DDP, S1->G1->S2->G2->S3, 26,704 steps = 7.000B tokens)
if pgrep -f "train_route_b_mini.py" >/dev/null 2>&1; then
  echo "[TRAIN] Already running."
else
  echo "[TRAIN] Launching train_route_b_mini.py --phase a3_s1_s3 ..."
  nohup python3 -m torch.distributed.run --nproc_per_node=2 --master_port 29501 \
    scripts/train_route_b_mini.py \
    --phase a3_s1_s3 \
    --run-dir "$RUN_DIR" \
    --data-root "$SHARD_DIR" \
    --val-web "${VAL_DIR}/web/val.bin" \
    --val-knowledge "${VAL_DIR}/knowledge/val.bin" \
    --val-math "${VAL_DIR}/math/val.bin" \
    --tokenizer-dir "$TOK_DIR" \
    --mbs 4 --ga 16 \
    --s1-steps 8576 --s2-steps 7248 --s3-steps 10880 \
    --warmup-steps 500 --decay-ratio 0.0 --lr-max 3.0e-4 \
    --eval-interval 1024 --ckpt-interval 512 \
    --log-every 16 --sync-every 8 --resume auto \
    > "${RUN_DIR}/train.log" 2>&1 < /dev/null &
  echo $! > "${RUN_DIR}/train.pid"
  echo "[TRAIN] PID=$(cat ${RUN_DIR}/train.pid)"
fi

# 9. Poll train.log until step=00016/26704 appears
echo "[POLL] Waiting for step=00016/26704 in train.log..."
for i in $(seq 1 60); do
  if grep -q "step=00016/26704" "${RUN_DIR}/train.log" 2>/dev/null; then
    echo "BOOTSTRAP_LAUNCH_OK"
    break
  fi
  if ! pgrep -f "train_route_b_mini.py" >/dev/null 2>&1; then
    echo "[ERROR] train_route_b_mini.py exited unexpectedly! Tail:" >&2
    tail -n 40 "${RUN_DIR}/train.log" >&2 || true
    exit 1
  fi
  sleep 5
done

echo "=== PIDS ==="
pgrep -af "stream_prepare_15b|train_route_b_mini" || true
echo "=== TRAIN TAIL ==="
tail -n 15 "${RUN_DIR}/train.log" 2>/dev/null || true
echo "=== STREAM TAIL ==="
tail -n 10 "${RUN_DIR}/stream_prepare.log" 2>/dev/null || true
echo "[BOOTSTRAP $(date '+%F %T')] Done."
