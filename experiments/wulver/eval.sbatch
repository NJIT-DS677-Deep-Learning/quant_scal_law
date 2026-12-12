#!/bin/bash -l
# One configuration per job. Submitted from the repository root by scripts/wulver_submit.sh:
#   sbatch experiments/wulver/eval.sbatch <model> <step> <precision> [--smoke [--scratch natural]]
# Logs go to qsl_logs/ in the course directory, outside the clone, so that logs committed to
# the repository never collide with new ones; scripts/wulver_fetch.sh copies them back.
#SBATCH --job-name=qsl_eval
#SBATCH --output=/course/2026/fall/ds/677/ikoutis/no239/qsl_logs/%x.%j.out
#SBATCH --partition=course_gpu
#SBATCH --account=2026-fall-ds-677-ikoutis-no239
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00

module load CUDA
module load Miniforge3
source $(conda info --base)/etc/profile.d/conda.sh
conda activate /course/2026/fall/ds/677/ikoutis/no239/envs/ds677
export HF_HOME=/course/2026/fall/ds/677/ikoutis/no239/hf_cache
set -eo pipefail

MODEL=$1; STEP=$2; PRECISION=$3; shift 3; EXTRA="$*"
cd "$SLURM_SUBMIT_DIR"

echo "job $SLURM_JOB_ID on $(hostname), $(date -Is)"
echo "config: $MODEL step$STEP $PRECISION $EXTRA"
echo "code: $(git rev-parse HEAD) ($(git describe --tags --always))"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if [[ " $EXTRA " == *" --smoke "* ]]; then
    # Check that the compute node can fetch the dataset file and build the 1,000 sequences.
    # This tokenizes only; no model is loaded and no loss is computed.
    python -c "import sys; sys.path.insert(0, 'src'); import data; print('sample tokens:', data.load_sample().shape)"
fi

python src/evaluate.py --model "$MODEL" --step "$STEP" --precision "$PRECISION" $EXTRA
echo "finished $(date -Is)"
