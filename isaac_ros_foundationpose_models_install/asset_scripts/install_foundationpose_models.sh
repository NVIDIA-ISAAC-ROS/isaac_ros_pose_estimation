#!/bin/bash
# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Download and convert FoundationPose models to TensorRT engines
# Models will be stored in the isaac_ros_assets directory
# Setup paths
if [ -n "$TENSORRT_COMMAND" ]; then
  # If a custom tensorrt is used, ensure it's lib directory is added to the LD_LIBRARY_PATH
  tensorrt_lib_dir=$(readlink -f "$(dirname "${TENSORRT_COMMAND}")/../../../lib/$(uname -p)-linux-gnu/")
  export LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:${tensorrt_lib_dir}"
fi
if [ -z "$ISAAC_ROS_WS" ] && [ -n "$ISAAC_ROS_ASSET_MODEL_PATH" ]; then
  ISAAC_ROS_WS="$(readlink -f "$(dirname "${ISAAC_ROS_ASSET_MODEL_PATH}")/../../..")"
fi
ASSET_NAME="foundationpose"
MODELS_DIR="${ISAAC_ROS_WS}/isaac_ros_assets/models/${ASSET_NAME}"
# Consumed by the sourced asset helper.
# shellcheck disable=SC2034
EULA_URL="https://catalog.ngc.nvidia.com/orgs/nvidia/teams/isaac/models/dnn_stereo_disparity"
ASSET_DIR="${MODELS_DIR}"
# shellcheck disable=SC2034
ASSET_INSTALL_PATHS="${ASSET_DIR}/refine_trt_engine.plan ${ASSET_DIR}/score_trt_engine.plan"

# Downloaded ONNX files alone do not mean that engine installation succeeded.
# Also rebuild empty files left behind by an interrupted older installer.
if [[ ! -s "${ASSET_DIR}/refine_trt_engine.plan" || ! -s "${ASSET_DIR}/score_trt_engine.plan" ]]; then
  set -- "$@" --no-cache
fi

# shellcheck disable=SC1090
source "${ISAAC_ROS_ASSET_EULA_SH:-isaac_ros_asset_eula.sh}"

# Create directories if they don't exist
mkdir -p "${MODELS_DIR}"

# Download FoundationPose models
REFINE_MODEL_URL="https://api.ngc.nvidia.com/v2/models/nvidia/isaac/foundationpose/versions/1.0.1_onnx/files/refine_model.onnx"
REFINE_MODEL_ONNX="${MODELS_DIR}/refine_model.onnx"
REFINE_ENGINE_PATH="${MODELS_DIR}/refine_trt_engine.plan"

SCORE_MODEL_URL="https://api.ngc.nvidia.com/v2/models/nvidia/isaac/foundationpose/versions/1.0.1_onnx/files/score_model.onnx"
SCORE_MODEL_ONNX="${MODELS_DIR}/score_model.onnx"
SCORE_ENGINE_PATH="${MODELS_DIR}/score_trt_engine.plan"

# Download refine model
isaac_ros_common_download_asset --url "${REFINE_MODEL_URL}" --output-path "${REFINE_MODEL_ONNX}" --cache-path "${ISAAC_ROS_FOUNDATIONPOSE_REFINE_MODEL}"
REFINE_MODEL_DOWNLOAD_RESULT=$?

# Download score model
isaac_ros_common_download_asset --url "${SCORE_MODEL_URL}" --output-path "${SCORE_MODEL_ONNX}" --cache-path "${ISAAC_ROS_FOUNDATIONPOSE_SCORE_MODEL}"
SCORE_MODEL_DOWNLOAD_RESULT=$?

if [[ -n ${ISAAC_ROS_ASSETS_TEST} ]]; then
  if [[ ${REFINE_MODEL_DOWNLOAD_RESULT} -ne 0 ]]; then
    echo "ERROR: Remote REFINE model does not match cached model."
    exit 1
  fi
  if [[ ${SCORE_MODEL_DOWNLOAD_RESULT} -ne 0 ]]; then
    echo "ERROR: Remote SCORE model does not match cached model."
    exit 1
  fi
  exit 0
elif [[ ${REFINE_MODEL_DOWNLOAD_RESULT} -ne 0 ]]; then
  echo "ERROR: Failed to download REFINE model."
  exit 1
elif [[ ${SCORE_MODEL_DOWNLOAD_RESULT} -ne 0 ]]; then
  echo "ERROR: Failed to download SCORE model."
  exit 1
fi

# Publish an engine only after TensorRT succeeds. Keep its diagnostics next to
# the model so install failures remain actionable in colcon and Perflab logs.
build_engine() {
  local model_path="$1"
  local engine_path="$2"
  local max_batch="$3"
  local build_dir
  local log_path="${engine_path}.log"
  local result
  build_dir=$(mktemp -d "${engine_path}.build.XXXXXX") || return 1

  echo "Building ${engine_path}; TensorRT log: ${log_path}"
  "${TENSORRT_COMMAND:-/usr/src/tensorrt/bin/trtexec}" \
    --onnx="${model_path}" \
    --saveEngine="${build_dir}/engine.plan" \
    --minShapes=input1:1x160x160x6,input2:1x160x160x6 \
    --optShapes=input1:1x160x160x6,input2:1x160x160x6 \
    --maxShapes="input1:${max_batch}x160x160x6,input2:${max_batch}x160x160x6" \
    >"${log_path}" 2>&1
  result=$?
  if [[ ${result} -ne 0 ]] || [[ ! -s "${build_dir}/engine.plan" ]]; then
    echo "ERROR: TensorRT failed to produce ${engine_path} (exit ${result}). Log: ${log_path}" >&2
    tail -n 40 "${log_path}" >&2
    rm -f "${build_dir}/engine.plan"
    rmdir "${build_dir}"
    if [[ ${result} -eq 0 ]]; then
      result=1
    fi
    return "${result}"
  fi
  mv -f "${build_dir}/engine.plan" "${engine_path}"
  result=$?
  rmdir "${build_dir}"
  return "${result}"
}

build_engine "${REFINE_MODEL_ONNX}" "${REFINE_ENGINE_PATH}" 42 || exit $?
build_engine "${SCORE_MODEL_ONNX}" "${SCORE_ENGINE_PATH}" 252 || exit $?
