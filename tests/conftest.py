from __future__ import annotations

import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture

def sample_payload():
    with (ROOT / "sample_puzzle.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)
