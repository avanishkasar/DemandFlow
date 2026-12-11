#!/bin/bash
# Revision-3 reruns, in order (about 3 hours on two cores).
cd "$(dirname "$0")"; export PYTHONPATH="$PWD"
export RESUME=1
step() { echo "$(date +%H:%M) START $*"; python3 "$@" > "outputs/log_$(echo "$*" | tr ' ' '_' | tr -d '.').txt" 2>&1 || { echo "$(date +%H:%M) FAILED $*"; exit 1; }; echo "$(date +%H:%M) DONE $*"; }
step check_timing.py

step run_main.py
step run_rev2.py beta
step run_rev2.py beta_stdcal
step run_rev2.py calcheck
step run_rev2.py dgp
step run_rev2.py envs
step run_rev2.py noise 0.10
step run_rev2.py sens
step run_rev2.py keywords
step run_rev2.py altkw
step run_rev2.py power
step launch_exante.py
step keyword_relevance.py
step ridge_level_check.py
echo ALLDONE
