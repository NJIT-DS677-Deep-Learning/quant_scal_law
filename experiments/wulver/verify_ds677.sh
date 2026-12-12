#!/bin/bash -l
#SBATCH --job-name=ds677_verify
#SBATCH --output=%x.%j.out
#SBATCH --partition=course_gpu
#SBATCH --account=2026-fall-ds-677-ikoutis-no239
#SBATCH --qos=course
#SBATCH --time=00:15:00
#SBATCH --ntasks=2
#SBATCH --gres=gpu:a100_10g:1

module load CUDA
module load Miniforge3
source $(conda info --base)/etc/profile.d/conda.sh
conda activate /course/2026/fall/ds/677/ikoutis/no239/envs/ds677

echo "=== Environment ==="
which python
python --version
nvidia-smi

echo "=== Imports and versions ==="
python - <<'PY'
import importlib
for name in ["numpy", "scipy", "pandas", "sklearn", "matplotlib", "torch",
             "transformers", "datasets", "accelerate", "safetensors",
             "pyarrow", "bitsandbytes"]:
    try:
        m = importlib.import_module(name)
        print(f"  {name:<14} {getattr(m, '__version__', 'n/a')}")
    except Exception as e:
        print(f"  {name:<14} IMPORT FAILED: {type(e).__name__}: {e}")
PY

echo "=== GPU check ==="
python - <<'PY'
import torch
print("torch.version.cuda  :", torch.version.cuda)
print("cuda.is_available() :", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA not available on the assigned node"
print("device 0 name       :", torch.cuda.get_device_name(0))
a = torch.randn(4096, 4096, device="cuda")
print("matmul OK           :", tuple((a @ a).shape))
PY

echo "=== All checks passed ==="
