#!/bin/bash
# Run from WSL. Brings the clone on Wulver to a git reference and submits one job per
# configuration of a group (see scripts/run_configs.py).
#
#   scripts/wulver_submit.sh <ref> <group> [--smoke [--scratch natural]]
#   scripts/wulver_submit.sh main smoke --smoke     # smoke jobs at the latest main
#   scripts/wulver_submit.sh main smoke --smoke --scratch natural
#   scripts/wulver_submit.sh eval-v1 c0             # primary budget, 16-bit and 4-bit
#
# The checkout is changed only when no qsl_ job is queued or running, because queued jobs
# read the code when they start. Configurations whose results file exists are skipped.
# Each job is named after its configuration (qsl_<model>_<step>_<precision>, or with a
# qsl_smoke_ prefix for smoke runs), which scripts/wulver_resubmit.sh relies on.
set -eo pipefail
[ $# -ge 2 ] || { sed -n '2,11p' "$0"; exit 1; }

ssh wulver bash -s -- "$@" <<'REMOTE'
set -eo pipefail
REF=$1; GROUP=$2; shift 2; EXTRA="$*"
REPO=/course/2026/fall/ds/677/ikoutis/no239/quant_scal_law
cd "$REPO"

git fetch -q --tags origin
if git rev-parse -q --verify "origin/$REF^{commit}" >/dev/null; then
    TARGET=$(git rev-parse "origin/$REF^{commit}")
else
    TARGET=$(git rev-parse "$REF^{commit}")
fi
if [ "$TARGET" != "$(git rev-parse HEAD)" ]; then
    if squeue -h -u "$USER" -o %j | grep -q '^qsl_'; then
        echo "refused: qsl_ jobs are queued or running at $(git rev-parse --short HEAD); not checking out $REF"
        exit 1
    fi
    git -c advice.detachedHead=false checkout -q "$TARGET"
fi
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "refused: tracked files modified on Wulver"; exit 1; }
echo "code on Wulver: $(git rev-parse HEAD) ($(git describe --tags --always))"

mkdir -p /course/2026/fall/ds/677/ikoutis/no239/qsl_logs
python3 scripts/run_configs.py --group "$GROUP" --list | while read -r MODEL STEP PRECISION; do
    if [ -z "$EXTRA" ] && [ -e "experiments/results/wulver/${MODEL}_step${STEP}_${PRECISION}.json" ]; then
        echo "skip (exists): ${MODEL}_step${STEP}_${PRECISION}"
        continue
    fi
    NAME="qsl_${MODEL}_${STEP}_${PRECISION}"
    [ -z "$EXTRA" ] || NAME="qsl_smoke_${MODEL}_${STEP}_${PRECISION}"
    echo -n "$MODEL step$STEP $PRECISION $EXTRA: "
    sbatch --parsable --job-name="$NAME" experiments/wulver/eval.sbatch "$MODEL" "$STEP" "$PRECISION" $EXTRA
done
REMOTE
