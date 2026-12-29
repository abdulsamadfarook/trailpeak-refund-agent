# Copyright 2026 TrailPeak Outfitters (Synthetic Demo)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Automated ADK AgentEvaluator regression suite over TrailPeak's golden dataset."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from google.adk.evaluation.agent_evaluator import AgentEvaluator

EVAL_DIR = Path(__file__).parent
GOLDEN_EVALSET = EVAL_DIR / "trailpeak_golden.evalset.json"


@pytest.mark.asyncio
async def test_trailpeak_golden_evalset() -> None:
    """Runs ADK AgentEvaluator against the golden dataset with test_config.json thresholds.

    Requires Vertex AI ADC (`GOOGLE_CLOUD_PROJECT`) or AI Studio (`GEMINI_API_KEY`).
    """
    if not (
        os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GEMINI_API_KEY")
    ):
        pytest.skip(
            "Set GOOGLE_CLOUD_PROJECT or GEMINI_API_KEY to run live LLM evaluation."
        )

    await AgentEvaluator.evaluate(
        agent_module="app",
        eval_dataset_file_path_or_dir=str(GOLDEN_EVALSET),
        num_runs=1,
        output_file="/tmp/trailpeak_adk_eval_results.csv",
    )
