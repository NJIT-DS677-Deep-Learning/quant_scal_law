#!/bin/bash
# Run from WSL. Copies job logs (from qsl_logs/ in the course directory) and results files
# (from the clone on Wulver) into this repository. Logs are replaced by the latest copy (a job may still have been running at
# the previous fetch). Results files that already exist locally are never overwritten;
# they are listed so that any difference can be examined and reported.
set -eo pipefail
COURSE=/course/2026/fall/ds/677/ikoutis/no239
REPO=$COURSE/quant_scal_law
cd "$(git rev-parse --show-toplevel)"

echo "logs:"
mkdir -p experiments/wulver/logs
ssh wulver "cd $COURSE/qsl_logs && tar -cf - ." | tar -xvf - -C experiments/wulver/logs | sed 's/^/  /'
echo "results:"
if ssh wulver "test -d $REPO/experiments/results"; then
    ssh wulver "cd $REPO && tar -cf - experiments/results" \
        | tar -xvf - --skip-old-files --warning=existing-file 2>&1 | sed 's/^/  /'
else
    echo "  none on Wulver"
fi
