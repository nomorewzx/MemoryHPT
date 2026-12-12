"""PingTi History HPT rollout with keyboard-gated SO101 intervention.

The terminal keyboard selects align/takeover, hold, policy, and abort. During
takeover, the six linked SO101 joints replace the policy action.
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
    return intervention_rollout.parse_args(so101_dagger_entrypoint=True)


def main() -> None:
    args = parse_args()
    if not args.so101_dagger or args.gamepad:
        raise RuntimeError(
            "The dedicated SO101 DAgger entry point must enable only SO101 control"
        )
    intervention_rollout.run(args)


if __name__ == "__main__":
    main()
