"""Allow running `python -m agent_research_swarm ...`."""
from __future__ import annotations

from .swarm import main

if __name__ == "__main__":
    raise SystemExit(main())
