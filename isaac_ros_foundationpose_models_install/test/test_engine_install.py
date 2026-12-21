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

"""Exercise engine publication and error reporting without a GPU or downloads."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

INSTALLER = Path(sys.argv.pop(1)).resolve()


class EngineInstallTest(unittest.TestCase):
    """A failed TensorRT conversion must never look like a successful install."""

    def run_install(self, fail_model='', empty=False):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        models = root / 'isaac_ros_assets/models/foundationpose'
        models.mkdir(parents=True)
        for model in ('refine', 'score'):
            (models / f'{model}_trt_engine.plan').write_text('previous engine')
        eula = root / 'eula.sh'
        eula.write_text('isaac_ros_common_download_asset() { return 0; }\n')
        trtexec = root / 'trtexec'
        trtexec.write_text("""#!/bin/bash
for arg in "$@"; do
  case "$arg" in
    --onnx=*) model="${arg#*=}" ;;
    --saveEngine=*) engine="${arg#*=}" ;;
  esac
done
echo "${model}" >> "${CALLS}"
echo "TensorRT diagnostic for ${model}"
if [[ -n "${FAIL_MODEL}" && "${model}" == *"${FAIL_MODEL}_model.onnx" ]]; then
  echo 'simulated TensorRT allocation failure' >&2
  exit 42
fi
if [[ "${EMPTY_ENGINE}" != 1 ]]; then
  echo 'new engine' > "${engine}"
fi
""")
        trtexec.chmod(0o755)
        env = dict(os.environ, ISAAC_ROS_WS=str(root),
                   ISAAC_ROS_ASSET_EULA_SH=str(eula), TENSORRT_COMMAND=str(trtexec),
                   ISAAC_ROS_ASSETS_TEST='', FAIL_MODEL=fail_model,
                   EMPTY_ENGINE='1' if empty else '0', CALLS=str(root / 'calls'))
        result = subprocess.run(['bash', str(INSTALLER)], env=env,
                                capture_output=True, text=True, timeout=10)
        self.assertFalse(list(models.glob('*.build.*')))
        return result, models, (root / 'calls').read_text().splitlines()

    def test_refine_failure_stops_before_score_and_preserves_engine(self):
        result, models, calls = self.run_install(fail_model='refine')
        self.assertEqual(result.returncode, 42)
        self.assertEqual(len(calls), 1)
        self.assertIn('simulated TensorRT allocation failure', result.stderr)
        for model in ('refine', 'score'):
            self.assertEqual((models / f'{model}_trt_engine.plan').read_text(),
                             'previous engine')
        self.assertIn('allocation failure',
                      (models / 'refine_trt_engine.plan.log').read_text())

    def test_score_failure_is_reported(self):
        result, models, calls = self.run_install(fail_model='score')
        self.assertEqual(result.returncode, 42)
        self.assertEqual(len(calls), 2)
        self.assertEqual((models / 'score_trt_engine.plan').read_text(), 'previous engine')

    def test_empty_engine_is_rejected(self):
        result, models, calls = self.run_install(empty=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual((models / 'refine_trt_engine.plan').read_text(), 'previous engine')

    def test_success_publishes_both_engines(self):
        result, models, calls = self.run_install()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 2)
        for model in ('refine', 'score'):
            self.assertEqual((models / f'{model}_trt_engine.plan').read_text(),
                             'new engine\n')


if __name__ == '__main__':
    unittest.main()
