"""Notice, once per run, when a training loss stops being a number.

A loss that turns NaN or infinite does not fail anything: the run finishes
every remaining epoch and the curve goes flat or empty. What the optimizer
does meanwhile depends on where the non-finite value is. NaN gradients
usually ruin the weights, but an infinite loss can still have finite
gradients that keep improving them (``(w - 1) ** 2 + inf``), and AMP's
gradient scaler skips the bad steps, so the note says only what is true of
every case: the value was seen, and training may be unstable. This watcher only LOOKS at loss values the
loop has already read back to the host (a thinned per-batch metric point, a
throttled progress frame, the epoch average). It never reads a tensor
itself, so it adds no device synchronisation and changes no result.

Because it samples, the batch it names is the first one at which it SAW a
non-finite value, not necessarily the first one that had one. That value
is reported through
``core.advisories.emit_advisory`` (server log, the run's durable
``run_warning`` event, and a ``__log__`` line for the canvas), together with
the ``loss_not_finite`` hint from ``core.error_hints`` so the Execution Log
can explain it in plain language. Every later value is ignored.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from ...core.advisories import emit_advisory

#: The ``run_warning`` kind, and the ``core.error_hints`` hint id.
LOSS_NOT_FINITE = "loss_not_finite"
#: Same role as ``SCHEDULE_NOTE_PREFIX``: the Log tab has no warning severity.
LOSS_NOTE_PREFIX = "[TrainingLoop warning] "

#: Off switch for tests that compare a run with and without the watcher.
ENABLED = True


def _short(value: float) -> str:
    return f"{value:.6g}"


class LossWatch:
    """Remembers the last finite loss and reports the first non-finite one."""

    def __init__(self, *, context: Any = None,
                 logger: logging.Logger | None = None) -> None:
        self._context = context
        self._logger = logger
        self.last_finite: float | None = None
        self.note: str | None = None
        self.hint: dict[str, Any] | None = None

    def seen(self, value: Any, *, epoch: int, step: int | None,
             lr: Any = None) -> None:
        """Look at one host-side loss value. Never raises."""
        if not ENABLED or self.note is not None:
            return
        try:
            number = float(value)
        except (TypeError, ValueError):
            return
        if math.isfinite(number):
            self.last_finite = number
            return
        try:
            self._report(number, epoch=epoch, step=step, lr=lr)
        except Exception:  # noqa: BLE001 - a note must not fail the run
            logging.getLogger(__name__).debug(
                "could not report a non-finite loss", exc_info=True)

    def _report(self, number: float, *, epoch: int, step: int | None,
                lr: Any) -> None:
        where = f"epoch {epoch}" + (f", batch {step}" if step else "")
        parts = [f"A non-finite training loss ({number}) was first seen at {where}"]
        values: dict[str, Any] = {"epoch": epoch, "value": str(number)}
        if step:
            values["step"] = step
        if self.last_finite is not None:
            parts.append(f"; the last finite loss seen was "
                         f"{_short(self.last_finite)}")
            values["last_loss"] = _short(self.last_finite)
        try:
            lr_value = float(lr) if lr is not None else None
        except (TypeError, ValueError):
            lr_value = None
        if lr_value is not None:
            parts.append(f" (learning rate {_short(lr_value)})")
            values["lr"] = _short(lr_value)
        parts.append(". Training continues and may be unstable. Check the "
                     "learning rate and the input data.")
        sentence = "".join(parts)
        self.hint = {"id": LOSS_NOT_FINITE, "values": values}
        self.note = emit_advisory(
            sentence, kind=LOSS_NOT_FINITE, prefix=LOSS_NOTE_PREFIX,
            context=self._context, logger=self._logger)
