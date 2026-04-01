#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

# Quick pre-check: config exists
if [ ! -f experiments/current_config.json ]; then
    echo '{}' > experiments/current_config.json
fi

# Run experiment
python3 src/v2/did_user_fe_experiment.py
