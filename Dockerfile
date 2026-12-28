# AToM (Liao, Cao, Xu, Xie, "AToM: Adaptive Theory-of-Mind-Based Human Motion Prediction in Long-Term
# Human-Robot Interactions", ICRA 2025) on ROS 1 Noetic / Ubuntu 20.04, CPU only, headless.
#
# Build:   docker build -t osrr/centilinda__atom-human-prediction:demo .
#
# Demo:    scenario 1 (two-agent exchange), the paper's 8 rounds, with AToM, Social Force and constant velocity;
#          prints ADE / detour / minimum distance per round next to the values read from Fig. 2 of the paper,
#          and ends with "[demo] RESULT: PASS|FAIL" (about 6 minutes).
#          docker run --rm osrr/centilinda__atom-human-prediction:demo
#
# All:     docker run --rm -v <out>:/out -e ATOM_OUT=/out -e SCENARIOS="1 2 3" -e METHODS="atom sf cv" -e REPS=3 \
#              osrr/centilinda__atom-human-prediction:demo
#          METHODS may also contain "frozen" (the same game solver, its parameters reset every round),
#          "sf_scene" (Social Force with the [scene] section of its configuration in effect, see docker/sf_scene.py), and
#          "trajectron" and "memonet" (scenarios 1 and 2) when the public weights are mounted:
#          docker/fetch_weights.sh <weights>   and   -v <weights>:/weights:ro
#
# The authors' nodes run unmodified. Only the placeholder PATH_TO_YOUR_WS is replaced, in the image's copy.
# docker/run_rounds.py takes the place of trigger.py (which waits for the Enter key) and of restart_simu_*.sh.

FROM ros:noetic-ros-base-focal

ENV DEBIAN_FRONTEND=noninteractive

# The image's ROS apt source (snapshots.ros.org) answers 403 Forbidden: use packages.ros.org with the current key.
RUN rm -f /etc/apt/sources.list.d/ros1-snapshots.list \
    && apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
       -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu focal main" \
       > /etc/apt/sources.list.d/ros1-latest.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        build-essential libeigen3-dev libgoogle-glog-dev python3-pip ros-noetic-geometry-msgs \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir numpy==1.23.5 scipy==1.10.1 matplotlib==3.7.5 numba==0.58.1 toml==0.10.2 \
        PySocialForce==1.1.2 pandas==1.5.3 python-dateutil==2.8.2 dill==0.3.8 ncls==0.0.68 orjson==3.10.7 \
    && pip3 install --no-cache-dir torch==1.13.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu

COPY src /catkin_ws/src
RUN grep -rl PATH_TO_YOUR_WS /catkin_ws/src | xargs sed -i 's#PATH_TO_YOUR_WS#/catkin_ws#g' \
    && for s in 1 2; do \
         d=/catkin_ws/src/simu_$s/scripts; \
         ln -s /weights/model_registrar-100.pt $d/trajectron/weights/eth_dyna_baseline_19_Aug/model_registrar-100.pt; \
         mkdir -p $d/memonet/training/training_trajectory_original; \
         ln -s /weights/model_encdec_trajectory $d/memonet/training/training_trajectory_original/model_encdec_trajectory; \
       done
# catkin_make cannot be used: ilq_solver globs ${CMAKE_SOURCE_DIR}/src, which must be the package itself.
ARG BUILD_TYPE=Release
RUN . /opt/ros/noetic/setup.sh && cd /catkin_ws \
    && catkin_make_isolated -j2 -DCMAKE_BUILD_TYPE=${BUILD_TYPE}

COPY docker /demo
RUN chmod +x /demo/*.sh /demo/*.py && useradd -m -u 1000 atom
ENV PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=1
USER atom
CMD ["/demo/run_demo.sh"]
