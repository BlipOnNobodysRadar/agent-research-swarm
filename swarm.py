#!/usr/bin/env python3
"""Backwards-compatible root CLI wrapper for `agent-research-swarm`."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from agent_research_swarm.swarm import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
