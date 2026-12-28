#!/usr/bin/env python3
"""Run a Social Force baseline of the authors with the [scene] section of its configuration in effect.

PySocialForce 1.1.2 (simulator.py) hands the whole configuration to PedState, which looks up max_speed_multiplier and
agent_radius at the top level, so the values under [scene] are ignored and its built-in 1.3 is used with a 0.4 s step:
a pedestrian then covers at most 0.52 of its speed per step. Here PedState receives the [scene] section.
Usage: sf_scene.py <baseline script> [ROS arguments]
"""
import runpy
import sys

from pysocialforce import simulator

ORIGINAL = simulator.PedState


def ped_state(state, groups, config):
    return ORIGINAL(state, groups, config.sub_config('scene'))


if __name__ == '__main__':
    simulator.PedState = ped_state
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name='__main__')
