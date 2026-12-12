#!/bin/bash
# Run from WSL. Runs scripts/wulver_resubmit.py in the clone on Wulver, which resubmits
# jobs that exited because of the wrong GPU slice (at most 5 attempts per configuration).
#
#   scripts/wulver_resubmit.sh
set -eo pipefail
ssh wulver 'cd /course/2026/fall/ds/677/ikoutis/no239/quant_scal_law && python3 scripts/wulver_resubmit.py'
