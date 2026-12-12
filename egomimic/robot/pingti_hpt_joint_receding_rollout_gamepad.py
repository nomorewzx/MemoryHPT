"""PingTi History HPT rollout with deadman-gated Gamepad takeover.

The normal rollout entry point intentionally contains no Gamepad or SO101
control. The two intervention entry points share a separate execution engine.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egomimic.robot import (
    pingti_hpt_joint_receding_rollout_intervention as intervention_rollout,
)


def parse_args():
    return intervention_rollout.parse_args(gamepad_entrypoint=True)


def main() -> None:
    args = parse_args()
    if not args.gamepad:
        raise RuntimeError("The dedicated Gamepad entry point must enable Gamepad control")
    intervention_rollout.run(args)


if __name__ == "__main__":
    main()
