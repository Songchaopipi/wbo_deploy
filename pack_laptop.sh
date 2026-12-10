#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
archive="${1:-g1_laptop_deployment_20261209.tar.gz}"
# Transfer portable source and policies. The target rebuilds for its CPU architecture.
tar --exclude='g1_deployment/native/build' \
  --exclude='g1_deployment/native/build-plant' \
  --exclude='g1_deployment/native/sdk-build' \
  --exclude='g1_deployment/native/sdk-local' \
  --exclude='g1_deployment/single_support/policies/r4_8000' \
  --exclude='g1_deployment/single_support/policies/r4_8000_extra_*' \
  --exclude='g1_deployment/single_support/policies/r4_8000_fixed_original' \
  --exclude='g1_deployment/single_support/policies/v5_*' \
  --exclude='g1_deployment/single_support/policies/validated_337' \
  --exclude='*/__pycache__' --exclude='*.pyc' \
  --exclude='*/logs/ddc_cpp_sim2sim' --exclude='*/logs/ddc_cpp_real' \
  --exclude='g1_deployment/tracking/logs' \
  --exclude='g1_deployment/tracking/screening' \
  --exclude='g1_deployment/tracking/screening_extension' \
  --exclude='g1_deployment/walking/closed_curve_pilot' \
  --exclude='g1_deployment/walking/closed_curve_15999' \
  --exclude='g1_deployment/walking/closed_curve_high_speed_15999' \
  --exclude='g1_deployment/walking/closed_curve_dynamic_results' \
  --exclude='g1_deployment/walking/closed_curve_dynamic_bundle' \
  --exclude='g1_deployment/walking/closed_curve_dynamic.py' \
  --exclude='g1_deployment/upper_body/closed_curve_upper_results' \
  --exclude='g1_deployment/comparisons/walking_replay' \
  --exclude='*.npz.tmp' \
  -czf "$archive" g1_deployment
sha256sum "$archive" > "$archive.sha256"
du -h "$archive"
