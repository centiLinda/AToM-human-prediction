#!/bin/bash
set -eo pipefail
. /opt/ros/noetic/setup.bash
. /catkin_ws/devel_isolated/setup.bash
export ATOM_OUT=${ATOM_OUT:-$(mktemp -d)}
export ROS_LOG_DIR=${ROS_LOG_DIR:-$(mktemp -d)}
# PySocialForce writes file.log in the working directory
cd "$(mktemp -d)"
for r in $(seq 1 "${REPS:-1}"); do
  for s in ${SCENARIOS:-1}; do
    for m in ${METHODS:-atom sf cv}; do
      python3 /demo/run_rounds.py --scenario "$s" --method "$m" --rep "$r" --wait "${WAIT_RULE:-stage}"
    done
  done
done
python3 /demo/evaluate.py "$ATOM_OUT"
