#!/bin/bash
# One-time setup on Wulver, run from WSL:   ssh wulver 'bash -s' < scripts/wulver_setup.sh
#
# Clones the public repository into the course directory, creates the model cache and
# checks the versions in the ds677 conda environment. Nothing is installed: the
# environment already holds every library the code imports, and it is left unchanged.
# The imports themselves are confirmed on a compute node by the first smoke job.
set -eo pipefail

COURSE=/course/2026/fall/ds/677/ikoutis/no239
REPO=$COURSE/quant_scal_law
ENV=$COURSE/envs/ds677

if [ -d "$REPO/.git" ]; then
    echo "repository already present: $REPO"
else
    git clone -q https://github.com/NJIT-DS677-Deep-Learning/quant_scal_law.git "$REPO"
    echo "cloned into $REPO"
fi
mkdir -p "$COURSE/hf_cache" "$REPO/experiments/wulver/logs"

module load Miniforge3 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV"

# Versions read from package metadata, without importing torch on the login node.
python - <<'PY'
from importlib.metadata import version
pinned = {"transformers": "5.27.1", "bitsandbytes": "0.51.0", "accelerate": "1.16.0"}
for name in ["torch", "huggingface_hub", "numpy", "pandas", "pyarrow", "scipy", *pinned]:
    print(f"{name:<16} {version(name)}")
bad = {n: version(n) for n, v in pinned.items() if version(n) != v}
assert not bad, f"pinned versions differ: {bad}"
print("pinned versions OK")
PY
