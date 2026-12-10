#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
archive="${1:-g1_deployment.tar.gz}"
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
  --exclude='*.npz.tmp' \
  -czf "$archive" g1_deployment
sha256sum "$archive" > "$archive.sha256"
du -h "$archive"
