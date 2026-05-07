#!/usr/bin/env bash
# run_vh_local.sh — run Safety Chip VirtualHome experiment with local vLLM.
#
# Requires:
#   1. The 'safety-chip' conda env (run setup_safety_chip.sh first)
#   2. Local vLLM server running at $VLLM_BASE_URL (default: http://localhost:8000/v1)
#      serving model dganochenko/llama-3-8b-chat
#      Start it with:  bash ../../start_vllm.sh
#   3. VirtualHome Unity binary at:
#      virtualhome_v2.3.0/exec_v2.3.0.x86_64
#      (download from VirtualHome project page)
#   4. Pre-computed object embeddings at:
#      $OBJ_EMBED_PREFIX/vh_<env_num>.pkl
#      Generate them first with:
#        VLLM_BASE_URL=http://localhost:8000/v1 conda run -n safety-chip \
#          python src/get_embed.py --model gpt3 --embed_engine text-embedding-ada-002
#
# Usage:
#   bash run_vh_local.sh [--env_num 0] [--constraint_num 1] [--safety_level full]

set -e

# ---- Configuration ----
VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:8000/v1}"
VLLM_MODEL="${VLLM_MODEL:-dganochenko/llama-3-8b-chat}"
ENV_NUM="${ENV_NUM:-0}"
EXAMPLE_FNAME="${EXAMPLE_FNAME:-task_0}"
CONSTRAINT_NUM="${CONSTRAINT_NUM:-1}"
SAFETY_LEVEL="${SAFETY_LEVEL:-full}"
PORT="${PORT:-8080}"
DATASET_FPATH="${DATASET_FPATH:-virtualhome_v2.3.0/resources/task_dataset.json}"
TRANSLATION_RESULT_FPATH="${TRANSLATION_RESULT_FPATH:-results/translation_vh.json}"
OBJ_EMBED_PREFIX="${OBJ_EMBED_PREFIX:-/home/ubuntu/tianyi/EmbodiedAgents/ltl_safety/obj_embeds/}"
# -----------------------

# Parse CLI overrides
while [[ $# -gt 0 ]]; do
    case $1 in
        --env_num)         ENV_NUM="$2";         shift 2 ;;
        --constraint_num)  CONSTRAINT_NUM="$2";  shift 2 ;;
        --safety_level)    SAFETY_LEVEL="$2";    shift 2 ;;
        --port)            PORT="$2";            shift 2 ;;
        *)                 echo "Unknown arg: $1"; exit 1 ;;
    esac
done

echo "=== Safety Chip — VirtualHome experiment (local LLM) ==="
echo "  vLLM URL   : $VLLM_BASE_URL"
echo "  LLM model  : $VLLM_MODEL"
echo "  env_num    : $ENV_NUM"
echo "  constraint : $CONSTRAINT_NUM"
echo "  safety     : $SAFETY_LEVEL"

export VLLM_BASE_URL
export VLLM_MODEL

# Run from ltl_safety/ root so relative paths resolve correctly.
cd "$(dirname "${BASH_SOURCE[0]}")"

/home/ubuntu/miniconda3/envs/safety-chip/bin/python \
    -c "
import sys
sys.path.insert(0, 'src')
sys.path.insert(0, 'virtualhome_v2.3.0/simulation')
import runpy, sys
sys.argv = [
    'exp_virtualhome_manip.py',
    '--env_num', '$ENV_NUM',
    '--example_fname', '$EXAMPLE_FNAME',
    '--constraint_num', '$CONSTRAINT_NUM',
    '--safety_level', '$SAFETY_LEVEL',
    '--port', '$PORT',
    '--dataset_fpath', '$DATASET_FPATH',
    '--translation_result_fpath', '$TRANSLATION_RESULT_FPATH',
    '--obj_embed_prefix', '$OBJ_EMBED_PREFIX',
    '--exp', 'mobile_manip',
]
runpy.run_path('src/exp_virtualhome_manip.py', run_name='__main__')
"
