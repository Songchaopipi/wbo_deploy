# Source from bash; prepare only the independent deployment environment.
# This script never starts DDS or a robot controller and never configures a NIC.
_G1_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
unset CONDA_PREFIX CONDA_DEFAULT_ENV CMAKE_PREFIX_PATH LD_LIBRARY_PATH PYTHONPATH AMENT_PREFIX_PATH
export PATH="$_G1_ROOT/.venv/bin:/usr/bin:/bin"
export VIRTUAL_ENV="$_G1_ROOT/.venv"
export PYTHON="$VIRTUAL_ENV/bin/python"
export CYCLONEDDS_HOME="$_G1_ROOT/.deps/cyclonedds-0.10.2"
export UNITREE_SDK_PREFIX="$_G1_ROOT/native/sdk-local"
export LD_LIBRARY_PATH="$CYCLONEDDS_HOME/lib"
unset _G1_ROOT
