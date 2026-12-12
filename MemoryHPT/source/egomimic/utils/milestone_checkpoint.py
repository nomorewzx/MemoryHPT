"""Lightning callback that saves only explicitly requested optimizer steps."""

from __future__ import annotations

from pathlib import Path

from lightning import Callback


class MilestoneCheckpoint(Callback):
    def __init__(
        self,
        dirpath: str,
        milestones: list[int] | tuple[int, ...],
        *,
        save_last: bool = True,
    ) -> None:
        super().__init__()
        self.dirpath = Path(dirpath)
        self.milestones = tuple(sorted({int(step) for step in milestones}))
        if not self.milestones or self.milestones[0] <= 0:
            raise ValueError("milestones must contain positive optimizer steps")
        self.save_last = bool(save_last)
        self._saved: set[int] = set()

    def state_dict(self) -> dict:
        return {"saved": sorted(self._saved)}

    def load_state_dict(self, state_dict: dict) -> None:
        self._saved = {int(step) for step in state_dict.get("saved", [])}

    def _save_step(self, trainer, step: int) -> None:
        if step in self._saved or step not in self.milestones:
            return
        self.dirpath.mkdir(parents=True, exist_ok=True)
        checkpoint_path = self.dirpath / f"step_{step}.ckpt"
        # A checkpoint captures callback state before this method can add the
        # current step to ``_saved``.  On a mid-epoch resume Lightning may call
        # this hook once at the restored global step, so preserve the existing
        # immutable milestone instead of rewriting it.
        if checkpoint_path.exists():
            self._saved.add(step)
            return
        trainer.save_checkpoint(str(checkpoint_path), weights_only=False)
        self._saved.add(step)

    def on_train_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
    ) -> None:
        self._save_step(trainer, int(trainer.global_step))

    def on_train_end(self, trainer, pl_module) -> None:
        step = int(trainer.global_step)
        self._save_step(trainer, step)
        if self.save_last:
            self.dirpath.mkdir(parents=True, exist_ok=True)
            trainer.save_checkpoint(
                str(self.dirpath / "last.ckpt"),
                weights_only=False,
            )
