import logging
from pathlib import Path
from typing import Any

from ...core.advisories import emit_advisory, join_notes
from ...core.amp import PRECISIONS
from ...core.device_utils import DEVICE_PARAM_DESCRIPTION, DEVICE_PARAM_OPTIONS
from ...core.distributed import STRATEGIES, STRATEGY_SINGLE, data_parallel_for
from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from .evaluate_model_node import count_correct
from .loss_watch import LossWatch

logger = logging.getLogger(__name__)


def _is_elementwise_loss(loss_fn: Any) -> bool:
    """True for losses that compare outputs and targets element by element.

    These broadcast silently when the two shapes differ (``[B, 1]`` against
    ``[B]`` becomes ``[B, B]``), so the reported loss and the gradients are
    wrong with only a torch UserWarning in the server log. CrossEntropyLoss
    and NLLLoss are left out: ``[B, C]`` logits against ``[B]`` class indices
    is their correct shape.
    """
    import torch.nn as nn

    return isinstance(loss_fn, (
        nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss, nn.HuberLoss,
        nn.BCELoss, nn.BCEWithLogitsLoss,
    ))


def _check_loss_shapes(outputs: Any, targets: Any, phase: str) -> None:
    """Refuse an element-wise loss on outputs and targets of different shape."""
    import torch

    if not (isinstance(outputs, torch.Tensor) and isinstance(targets, torch.Tensor)):
        return
    if outputs.shape == targets.shape:
        return
    raise ValueError(
        f"TrainingLoop: the model output has shape {list(outputs.shape)} but "
        f"the {phase} targets have shape {list(targets.shape)}. loss_fn "
        "compares them element by element and would broadcast the two into "
        "a different shape, so the loss would be wrong. Make the shapes "
        "match: TensorDataset with target_type=number gives [N, 1] targets "
        "for a one-output model, or add an Unsqueeze/Squeeze to the model."
    )


def _float_targets(outputs: Any, targets: Any) -> Any:
    """Integer or bool targets as floats, for an element-wise loss.

    ``BCEWithLogitsLoss`` and ``MSELoss`` refuse integer targets with "result
    type Float can't be cast to the desired output type Long", which names
    neither the loss nor the fix. 0/1 labels from a class-typed TensorDataset
    are the usual way to get there, and their float value is exactly what
    the loss means, so they are converted rather than refused.
    """
    import torch

    if (isinstance(outputs, torch.Tensor) and isinstance(targets, torch.Tensor)
            and torch.is_floating_point(outputs)
            and not torch.is_floating_point(targets)
            and not torch.is_complex(targets)):
        return targets.to(torch.promote_types(outputs.dtype, torch.float32))
    return targets


def _class_dim_first(loss_fn: Any, outputs: Any, targets: Any) -> Any:
    """Per-token logits ``[B, T, V]`` as ``[B, V, T]`` for a class loss.

    ``CrossEntropyLoss`` and ``NLLLoss`` read a 3-D input as ``[N, C, d1]``,
    class dimension SECOND. A language model (or any per-position head built
    from Linear layers) puts it LAST. With ``T != V`` torch then fails with
    "Expected target size", and with ``T == V`` it runs and averages over the
    wrong axis: 1.6643 where the per-token cross-entropy is 1.6811 in the
    2026-10-13 audit, with no error.

    The rule: a 3-D output with 2-D integer targets equal to its first two
    dimensions is read as ``[B, T, V]`` and moved to ``[B, V, T]``, so the
    loss is the mean over every token, the number LMCrossEntropyLoss gives.
    A channel-first output (Conv1d, ``[B, C, L]`` against ``[B, L]``) whose
    targets match only its first and LAST dimensions is left alone. When
    both readings fit (``T == V == L``) the channel-last one wins, because
    that is what a Linear head produces.
    """
    import torch
    import torch.nn as nn

    if not (isinstance(loss_fn, (nn.CrossEntropyLoss, nn.NLLLoss))
            and isinstance(outputs, torch.Tensor)
            and isinstance(targets, torch.Tensor)):
        return outputs
    if (outputs.dim() == 3 and targets.dim() == 2
            and not torch.is_floating_point(targets)
            and tuple(targets.shape) == tuple(outputs.shape[:2])):
        return outputs.transpose(1, 2)
    return outputs


def _single_logit(outputs: Any) -> bool:
    """One logit per example: ``[B]`` or ``[B, 1]``."""
    import torch

    return isinstance(outputs, torch.Tensor) and (
        outputs.dim() == 1 or (outputs.dim() == 2 and outputs.shape[1] == 1))


def _compute_loss(
    loss_fn: Any, outputs: Any, targets: Any, phase: str, *, elementwise: bool,
) -> Any:
    """``loss_fn`` on one batch, with the checks every phase shares.

    One function for the training batch, the per-epoch validation pass and
    the ``val_every_steps`` pass, so the three cannot disagree about what a
    batch's loss is.
    """
    import torch
    import torch.nn as nn

    if (isinstance(loss_fn, nn.modules.loss._Loss)
            and not isinstance(outputs, torch.Tensor)):
        raise ValueError(
            f"TrainingLoop: the model returned a {type(outputs).__name__}, "
            f"but {type(loss_fn).__name__} needs one tensor of predictions. "
            "End the model with a layer that outputs a single tensor."
        )
    if targets is None:
        loss = loss_fn(outputs)
    else:
        if elementwise:
            targets = _float_targets(outputs, targets)
            _check_loss_shapes(outputs, targets, phase)
        loss = loss_fn(outputs, targets)
    if isinstance(loss, torch.Tensor) and loss.dim() > 0:
        raise ValueError(
            f"TrainingLoop: loss_fn returned a tensor of shape "
            f"{list(loss.shape)}, one value per element, where training needs "
            "one number per batch to call backward() on. This is what "
            "Loss.reduction = none gives; set it to mean (or sum)."
        )
    return loss


def _check_nll_input(loss_fn: Any, outputs: Any) -> None:
    """Refuse raw logits fed to ``NLLLoss``.

    ``NLLLoss`` expects log-probabilities, which are never positive. On raw
    logits it returns minus the target's logit: the reported loss goes
    negative and training pushes that logit up without bound, with no error
    anywhere. Checked on the first training batch of a call only, so it costs
    one host read per run.
    """
    import torch
    import torch.nn as nn

    if not (isinstance(loss_fn, nn.NLLLoss) and isinstance(outputs, torch.Tensor)):
        return
    if bool((outputs.detach() > 1e-4).any()):
        raise ValueError(
            "TrainingLoop: NLLLoss expects log-probabilities, which are never "
            "positive, but the model output has positive values, so it is raw "
            "logits. End the model with LogSoftmax(dim=1), or use "
            "CrossEntropyLoss, which applies log-softmax itself."
        )


def _coerce_start_epoch(value: Any) -> int:
    """Read an epoch index off the ``start_epoch`` SCALAR port.

    ``CheckpointLoader.epoch`` hands back whatever was stored in the
    checkpoint, which is normally a plain ``int`` but may be a 0-dim tensor
    (older checkpoints written by hand) or a float. Anything unusable degrades
    to 0 -- "start from the beginning" -- with a warning, never an exception.
    """
    if value is None:
        return 0
    if hasattr(value, "item") and not isinstance(value, (int, float, bool)):
        try:
            value = value.item()
        except Exception:  # noqa: BLE001 - any odd object means "no offset"
            logger.warning("start_epoch %r is not readable as a number; starting from 0", value)
            return 0
    try:
        epoch = int(value)
    except (TypeError, ValueError):
        logger.warning("start_epoch %r is not a number; starting from 0", value)
        return 0
    if epoch < 0:
        logger.warning("start_epoch %d is negative; starting from 0", epoch)
        return 0
    return epoch


def _tracked_params(optimizer: Any) -> list[Any]:
    """Every parameter the optimizer currently owns, in param-group order."""
    return [p for group in optimizer.param_groups for p in group["params"]]


def _sync_optimizer_state_device(optimizer: Any) -> None:
    """Move stranded optimizer state onto the device of its parameter.

    ``model.to(device)`` swaps each ``Parameter``'s storage in place but leaves
    the optimizer's momentum / moment buffers wherever they were, which blows
    up on the first ``optimizer.step()`` with a device mismatch. The repair is
    a ``state_dict()`` round-trip rather than a manual ``.to()`` sweep, because
    ``Optimizer.load_state_dict`` applies torch's own per-key device policy --
    notably it keeps the 0-dim ``step`` counter on the CPU for non-fused,
    non-capturable optimizers, which a blanket ``.to(device)`` would break.

    The scan deliberately ignores 0-dim tensors for the same reason: those are
    the scalar step counters that are *supposed* to stay on the CPU.
    """
    import torch

    stranded = any(
        isinstance(value, torch.Tensor)
        and value.dim() > 0
        and value.device != param.device
        for param, state in optimizer.state.items()
        # A state dict loaded with unmatched parameter ids leaves plain ints as
        # keys; those carry no device to compare against.
        if isinstance(param, torch.Tensor)
        for value in state.values()
    )
    if stranded:
        optimizer.load_state_dict(optimizer.state_dict())


def _prepare_optimizer(optimizer: Any, model: Any) -> tuple[Any, str]:
    """Bind ``optimizer`` to ``model``'s current parameters, keeping its state.

    #118: this used to unconditionally rebuild the optimizer from
    ``type(optimizer)(model.parameters(), **optimizer.defaults)``, which threw
    away exactly the state a resume needs (Adam's ``exp_avg``/``exp_avg_sq``
    and step count, SGD's momentum buffer). The rebuild existed to re-bind the
    optimizer to parameters that ``model.to(device)`` had replaced -- a much
    smaller problem than the one it caused.

    The resume rule, in order:

    ``reused``
        Every parameter the optimizer tracks *is* (object identity) the
        corresponding parameter of the model, in order. The optimizer is used
        untouched, so all of its state survives. Only stranded state tensors
        are moved (see :func:`_sync_optimizer_state_device`).

    ``rebound``
        The optimizer tracks a different set of parameter *objects* but a
        structurally identical one (same count, same shapes, same dtypes) --
        e.g. a torch build where a device move allocates fresh ``Parameter``
        objects, or a graph that feeds a differently-constructed instance of
        the same architecture. Each group's ``params`` list is re-pointed at
        the model's parameters positionally and the optimizer's own
        ``state_dict()`` is loaded straight back, which is how torch re-keys
        per-parameter state onto new parameter objects. Hyperparameters,
        including per-group overrides, are preserved.

    ``rebuilt``
        The optimizer's parameters do not line up with the model's at all
        (different count, or different shapes), so its state cannot be
        re-keyed onto this model. Usually that means an optimizer built for
        a *different* model -- but it is also exactly what a deliberately
        PARTIAL optimizer looks like (one built over an unfrozen head only),
        and the rebuild widens it to every parameter. A fresh optimizer of
        the same class is constructed over ``model.parameters()``, its state
        is discarded, and a warning spelling both cases out is logged.

    Note that the check is on the *parameters*, not on the module object:
    ``nn.Module.to()`` mutates in place and returns ``self``, so the module is
    always the same object after a device move while its parameters may or may
    not be, depending on the torch version. Comparing parameters is the check
    that actually detects a stale binding.
    """
    model_params = list(model.parameters())
    tracked = _tracked_params(optimizer)

    if len(tracked) == len(model_params) and all(
        a is b for a, b in zip(tracked, model_params)
    ):
        _sync_optimizer_state_device(optimizer)
        return optimizer, "reused"

    structurally_same = len(tracked) == len(model_params) and all(
        a.shape == b.shape and a.dtype == b.dtype
        for a, b in zip(tracked, model_params)
    )
    if structurally_same:
        saved = optimizer.state_dict()
        offset = 0
        for group in optimizer.param_groups:
            count = len(group["params"])
            group["params"] = model_params[offset:offset + count]
            offset += count
        # Re-keys `state` from positional ids onto the parameters just bound,
        # and casts each state tensor to that parameter's device/dtype.
        optimizer.load_state_dict(saved)
        return optimizer, "rebound"

    # Filter ``defaults`` to keys the constructor actually accepts. PyTorch
    # 2.11 added ``decoupled_weight_decay`` to Adam's defaults, but AdamW
    # (an Adam subclass) re-routes that internally and rejects it as a
    # public kwarg -- a naive ``**defaults`` round-trip raises
    # ``AdamW.__init__() got an unexpected keyword argument
    # 'decoupled_weight_decay'``. Filtering by signature keeps the rebuild
    # robust against future upstream churn.
    import inspect

    optimizer_cls = type(optimizer)
    accepted = set(inspect.signature(optimizer_cls.__init__).parameters)
    optimizer_kwargs = {k: v for k, v in optimizer.defaults.items() if k in accepted}
    logger.warning(
        "Optimizer %s tracks %d parameter tensors that do not line up with the "
        "model's %d (count or shape), so its state cannot be re-keyed onto this "
        "model. Constructing a fresh %s over model.parameters() and discarding any "
        "optimizer state. Note this also widens a deliberately partial optimizer "
        "(e.g. one built over an unfrozen head only) to every parameter.",
        optimizer_cls.__name__, len(tracked), len(model_params), optimizer_cls.__name__,
    )
    return optimizer_cls(model.parameters(), **optimizer_kwargs), "rebuilt"


def _is_plateau(lr_scheduler: Any) -> bool:
    """Is this the one metric-driven schedule torch ships?

    ``ReduceLROnPlateau`` is special in three separate places -- it cannot be
    replayed on resume (no loss history), it is stepped WITH a metric, and it
    stays per-epoch even under ``scheduler_step=optimizer_step`` (#297). One
    predicate for all three, so a future torch rename cannot fix two of them
    and leave the third silently believing a plateau schedule is an ordinary
    one.
    """
    import torch.optim.lr_scheduler as sched_module

    return isinstance(lr_scheduler, sched_module.ReduceLROnPlateau)


def _steps_per_epoch(batches_per_epoch: Any, accumulate_steps: Any) -> int | None:
    """Optimizer steps one epoch over this loader takes, or ``None``.

    The one conversion between the two clocks this node runs on, shared by
    the schedule-length budget (#308, :func:`_optimizer_step_budget`) and the
    resume replay (#316, :func:`_completed_optimizer_steps`). Shared because
    two copies that disagreed would be invisible: the advisory would measure
    a schedule against one number while the replay positioned it with
    another.

    CEILING division rather than floor: the loop applies an epoch's short
    tail accumulation window as a step of its own (see the "tail of a partial
    accumulation window" comment) rather than carrying it into the next
    epoch, so 5 batches at ``accumulate_steps=2`` is 3 steps, not 2.

    ``None`` means "no countable batches": ``len(dataloader)`` does not exist
    for an ``IterableDataset`` or a hand-rolled generator, is not a number
    for something odd wired into the port, and an empty loader takes no steps
    at all.
    """
    if batches_per_epoch is None:
        return None
    try:
        batches = int(batches_per_epoch)
        accumulate = max(1, int(accumulate_steps))
    except (TypeError, ValueError):
        return None
    if batches < 1:
        return None
    return -(-batches // accumulate)


def _completed_optimizer_steps(
    *,
    start_epoch: Any,
    batches_per_epoch: Any,
    accumulate_steps: Any,
) -> int | None:
    """Optimizer steps a run has behind it at the START of ``start_epoch``.

    #316: the number a per-step schedule has to be replayed by on resume,
    and it is DERIVED rather than read back, because nothing stores it. A
    checkpoint carries ``epoch`` and no step count at all (see
    ``core.checkpoints``' payload table), and the run's own step total lives
    in ``metrics["total_steps"]`` -- an output with no port back into a
    resumed ``TrainingLoop``. So there are exactly two honest options: derive
    the count from what IS known, or decline. This function is the first;
    :func:`_prepare_scheduler` does the second when this returns ``None``.

    Deriving it is exact for the thing the replay has to reproduce. The
    fast-forward's job is to put the scheduler where a straight run stands at
    the START of epoch ``start_epoch`` -- that is what the epoch clock's
    ``start_epoch`` steps mean -- and under ``scheduler_step=optimizer_step``
    the loop steps the scheduler once per applied optimizer step, so that
    position is ``start_epoch x steps per epoch`` by construction of the loop
    itself.

    Where it can drift from the interrupted run's ACTUAL step count. The
    first two are shared with the epoch clock's own assumption that one
    completed epoch is one scheduler step; the third is the step clock's
    alone:

    * an earlier leg over a different dataset size or ``accumulate_steps``;
    * fp16, where an overflowing gradient skips the step (and so the
      scheduler step) -- this counts every window as applied, an upper bound;
    * an earlier leg that ``max_steps`` cut off mid-epoch, which makes this
      an OVER-count. That epoch IS counted in ``start_epoch``: the budget
      breaks the batch loop and skips the tail window, but ``stopped_at`` is
      None, so the epoch-level bookkeeping runs and ``epoch_losses`` gets its
      average (see the ``max_steps`` comment in the batch loop and
      ``completed_epochs``) -- a partial epoch that trained has a real loss
      to show. The resumed run therefore does NOT re-run it, while it spent
      fewer than ``steps per epoch`` optimizer steps. Measured on 24 samples
      at batch_size 6 (4 batches/epoch), ``epochs=5``, ``max_steps=6``:
      ``total_steps`` 6 and ``last_epoch`` 2, so a resume at ``start_epoch=2``
      derives 8 against a real 6. The EPOCH clock is exact across the same
      truncation, because the per-epoch ``lr_scheduler.step()`` runs for the
      truncated epoch too -- one epoch, one step, however short the epoch was.

    Derive-and-caveat is still the right call for all three: a truncation is
    undetectable from what a resumed run can read (nothing in the checkpoint
    or the ports says how many steps any earlier leg spent -- that is the
    whole premise above), so the alternatives are this bounded, documented
    approximation or refusing every per-step resume that does not carry
    scheduler state. Being a few steps into the wrong part of a 1500-step
    schedule is the failure #316 is about; being ``per_epoch - k`` steps ahead
    on one epoch's worth is not. The advisory on the decline path names
    ``scheduler_state_dict`` as the route that is exact regardless, which is
    also the answer for a run that chains ``max_steps`` legs.
    """
    try:
        epochs_done = int(start_epoch)
    except (TypeError, ValueError):
        return None
    if epochs_done < 0:
        return None
    per_epoch = _steps_per_epoch(batches_per_epoch, accumulate_steps)
    if per_epoch is None:
        return None
    return epochs_done * per_epoch


def _fast_forward_scheduler(
    lr_scheduler: Any,
    optimizer: Any,
    start_epoch: int,
    *,
    replay_steps: int | None = None,
) -> bool:
    """Advance a never-stepped scheduler to where epoch ``start_epoch`` begins.

    #118 asked for ``last_epoch=start_epoch - 1`` at construction time. The
    observable end state here is the same (``last_epoch == start_epoch``) but
    the mechanism is a replay of ``start_epoch`` ``step()`` calls from the
    scheduler's ``base_lrs``, because reconstructing is measurably wrong:

    * ``StepLR``/``ExponentialLR``/``CosineAnnealingLR`` derive the next LR
      from the optimizer's **current** ``lr``, and on a resume that value has
      already been overwritten with the decayed LR out of the checkpoint. A
      ``last_epoch=k`` rebuild therefore decays an already-decayed LR (with
      lr0=0.1, gamma=0.1, step_size=2 and start_epoch=2 it yields 0.001 where
      the straight run is at 0.01).
    * a rebuild leaves ``_step_count == 1``, which the issue explicitly calls
      out as the thing that must not be dropped, and which changes
      ``CosineAnnealingLR``'s closed-form/recursive branch.
    * a rebuild has to guess constructor kwargs out of ``state_dict()``, which
      does not round-trip for every scheduler type.

    The replay performs exactly the same float operations in the same order as
    the straight run, so the resumed LR trajectory is bit-identical to it.

    **How many steps (#316).** ``start_epoch`` of them by default, which is
    right for as long as the loop also steps the scheduler once per epoch.
    ``replay_steps`` is the per-step clock's count (#303's
    ``scheduler_step=optimizer_step``, derived by
    :func:`_completed_optimizer_steps`): under that mode the loop advances the
    scheduler once per optimizer step, so replaying ``start_epoch`` times left
    a schedule denominated in thousands of steps a handful of steps in --
    resuming a ``warmup_cosine(total_steps=1500)`` after 1000 steps put the
    learning rate back in the warmup ramp, rising, for a run two thirds
    finished. Nothing warned, because from the scheduler's point of view a
    replay is a replay.

    Returns True when the scheduler was advanced. ``ReduceLROnPlateau`` is
    metric-driven and cannot be replayed without the original loss history, so
    it is left alone with a warning. A scheduler that raises mid-replay is
    likewise left where it is with a warning: an unusable schedule must not
    take the training run down with it.
    """
    import re
    import warnings

    if _is_plateau(lr_scheduler):
        logger.warning(
            "ReduceLROnPlateau is driven by the validation metric and cannot be "
            "replayed from start_epoch=%d. Wire the scheduler through "
            "CheckpointSaver/CheckpointLoader to restore its state exactly.",
            start_epoch,
        )
        return False

    # Counted in epochs or in optimizer steps, and the log lines below have to
    # say which -- "replaying epoch 900 of 1000" for a 10-epoch run would be
    # the same category of quiet nonsense this fix removes.
    replay = start_epoch if replay_steps is None else replay_steps
    unit = "epoch" if replay_steps is None else "optimizer step"

    base_lrs = getattr(lr_scheduler, "base_lrs", None)
    if base_lrs and len(base_lrs) == len(optimizer.param_groups):
        # Replay from the schedule's own starting point, not from whatever LR
        # the restored optimizer state left in the param groups.
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr

    with warnings.catch_warnings():
        # The replay calls step() before this scheduler instance has seen an
        # optimizer.step(), which torch warns about twice over. Both are
        # expected here and only here -- so suppress those two messages by
        # name. A blanket UserWarning filter would also swallow whatever the
        # schedule itself (or a plugin's custom scheduler) has to say, which
        # the user needs to see.
        for prefix in (
            "Detected call of `lr_scheduler.step()` before `optimizer.step()`",
            "Seems like `optimizer.step()` has been overridden",
        ):
            warnings.filterwarnings(
                "ignore", message=re.escape(prefix), category=UserWarning
            )
        for completed in range(replay):
            try:
                lr_scheduler.step()
            except Exception:  # noqa: BLE001 - a broken schedule must not fail the run
                logger.warning(
                    "%s raised while replaying %s %d of %d; leaving it at "
                    "last_epoch=%s and training on. Wire the scheduler through "
                    "CheckpointSaver/CheckpointLoader to restore it exactly.",
                    type(lr_scheduler).__name__, unit, completed + 1, replay,
                    getattr(lr_scheduler, "last_epoch", "?"),
                    exc_info=True,
                )
                return False
    return True


def _prepare_scheduler(
    lr_scheduler: Any,
    optimizer: Any,
    start_epoch: int,
    optimizer_mode: str,
    context: Any = None,
    *,
    per_step: bool = False,
    completed_steps: int | None = None,
) -> tuple[Any, str | None]:
    """Attach the scheduler to ``optimizer`` and position it at ``start_epoch``.

    Returns ``(scheduler, note)``, where *note* is a user-visible advisory
    (#149) or ``None``; the caller stacks it into the node's ``__log__``.

    *per_step* is the caller's ``scheduler_step=optimizer_step`` (#303) and
    *completed_steps* the optimizer steps behind this resume, or ``None`` when
    that count is not recoverable -- see :func:`_completed_optimizer_steps` and
    case 2 below.

    Three situations, in order of preference:

    1. the scheduler already carries restored state (``last_epoch > 0``, which
       is what ``CheckpointLoader`` produces when the checkpoint holds a
       ``scheduler_state_dict``) -- it is left exactly as it is, which is the
       only way to resume a ``ReduceLROnPlateau`` or a hand-built schedule
       faithfully;
    2. the scheduler is fresh and ``start_epoch > 0`` -- it is fast-forwarded
       (see :func:`_fast_forward_scheduler`);
    3. neither -- nothing to do.

    Independently of the above, a scheduler pointing at a *replaced* optimizer
    is re-pointed at the live one. Re-pointing rather than reconstructing keeps
    ``last_epoch``/``_step_count``/``base_lrs`` and works for scheduler types
    whose constructor arguments cannot be recovered from ``state_dict()``.

    Case 2 has a failure mode that used to be invisible (#149). The
    fast-forward declines for a ``ReduceLROnPlateau`` -- a metric-driven
    schedule cannot be replayed without the original loss history -- and
    bails out for a schedule that raises mid-replay. Both leave the run
    training on a schedule that is NOT where the epoch counter says it is,
    and both used to say so only in the server log, which nobody watching
    the canvas ever sees. Measured on a plateau schedule resumed from an
    8-epoch checkpoint whose last 5 epochs were flat: the decay that was
    one epoch away was postponed indefinitely, with no error and an INFO
    line. It is an advisory rather than an error because training on a
    reset schedule is still training, and refusing to run is too
    aggressive for a teaching tool -- the same call #244 made.

    **Case 2's other clock (#316).** The replay is only correct if it counts
    in the same unit the loop steps the scheduler in. Under *per_step* that
    unit is the optimizer step, so the replay is *completed_steps* long. When
    that count is ``None`` -- no countable batches, so epochs cannot be
    converted into steps -- this REFUSES to replay rather than falling back to
    the epoch count: a step-denominated schedule advanced by a per-epoch
    number is not approximately right, it is a learning rate from the wrong
    end of the schedule, and it looks exactly like a successful resume. The
    refusal takes the same advisory as the failures above (same ``kind``: same
    problem, same fix) and leaves the schedule at its start, which is at least
    a position the user can recognise. ``ReduceLROnPlateau`` is not affected
    either way -- it stays per-epoch in both modes (#297) and cannot be
    replayed at all, so it keeps its own note.

    Case 1 reads the same clock, for the same reason: a restored per-step
    schedule stands at a STEP count (``last_epoch=1000`` for a run resuming at
    epoch 10), and checking that against an epoch index accused the one resume
    route that is always exact of holding an inconsistent checkpoint, on every
    per-step run.
    """
    if lr_scheduler is None:
        return None, None

    name = type(lr_scheduler).__name__
    if getattr(lr_scheduler, "optimizer", optimizer) is not optimizer:
        lr_scheduler.optimizer = optimizer
        if optimizer_mode == "rebuilt":
            logger.warning(
                "The optimizer had to be rebuilt, so %s is now driving an optimizer "
                "it was not created for; its schedule may not line up.", name,
            )
        else:
            logger.info("Re-pointed %s at the optimizer being trained", name)

    # Which number a restored ``last_epoch`` is supposed to equal. #316: under
    # per_step it counts optimizer steps, so comparing it against an EPOCH
    # index accused every correctly-configured per-step resume (last_epoch=1000
    # at start_epoch=10) of holding a checkpoint written at two different
    # times. ``None`` means the two are not comparable at all -- no batch count
    # to convert epochs with -- and silence beats a confident wrong reading
    # (#308's rule).
    per_step_clock = per_step and not _is_plateau(lr_scheduler)
    expected_position = completed_steps if per_step_clock else start_epoch

    last_epoch = getattr(lr_scheduler, "last_epoch", 0)
    if last_epoch > 0:
        if expected_position is None:
            logger.info(
                "%s resumes at last_epoch=%d (restored state); this run has no "
                "batch count, so there is no step figure to check that against.",
                name, last_epoch,
            )
        elif last_epoch == expected_position:
            logger.info("%s resumes at last_epoch=%d (restored state)", name, last_epoch)
        elif per_step_clock:
            logger.warning(
                "%s is at last_epoch=%d but this per-step run resumes at epoch "
                "%d, which is %s. The learning rate will follow the scheduler, "
                "not start_epoch. This usually means the checkpoint's scheduler "
                "state and its epoch were written at different times, or that "
                "the earlier leg ran a different number of batches per epoch.",
                name, last_epoch, start_epoch,
                _plural(expected_position, "optimizer step"),
            )
        else:
            # The desync this issue exists to eliminate: the schedule and the
            # epoch counter disagree about where the run is. Trust the
            # scheduler's own state (it is the only faithful record for a
            # metric-driven or hand-built schedule) but say so loudly.
            logger.warning(
                "%s is at last_epoch=%d but training resumes at epoch %d. The "
                "learning rate will follow the scheduler, not start_epoch. This "
                "usually means the checkpoint's scheduler state and its epoch were "
                "written at different times.",
                name, last_epoch, start_epoch,
            )
    elif start_epoch > 0:
        # How many steps to replay, and can that be known? A plateau schedule
        # is not on the step clock (``per_step_clock`` above), and the
        # fast-forward declines for it regardless, so it keeps the epoch-worded
        # note below rather than being handed this one.
        replay_steps = None
        if per_step_clock:
            if completed_steps is None:
                return lr_scheduler, emit_advisory(
                    f"{name} advances once per OPTIMIZER STEP in this run "
                    f"(TrainingLoop.scheduler_step=optimizer_step), and this "
                    f"resumed run cannot tell how many optimizer steps the "
                    f"earlier epochs took -- the dataloader has no length (an "
                    f"IterableDataset or a generator), so epochs cannot be "
                    f"converted into steps. Rather than replay "
                    f"{_plural(start_epoch, 'step')} -- one per completed "
                    f"EPOCH, which for a step-denominated schedule is a "
                    f"learning rate from entirely the wrong part of the "
                    f"curve -- the schedule is "
                    f"left at its beginning while the epoch counter continues "
                    f"from {start_epoch}. Wire the scheduler through "
                    f"CheckpointSaver.lr_scheduler AND "
                    f"CheckpointLoader.lr_scheduler so its exact position is "
                    f"stored and restored instead of derived; that route needs "
                    f"no batch count and is exact in either mode.",
                    kind=SCHEDULE_RESUME_WARNING_KIND,
                    prefix=SCHEDULE_NOTE_PREFIX,
                    context=context,
                    logger=logger,
                )
            replay_steps = completed_steps

        if _fast_forward_scheduler(
                lr_scheduler, optimizer, start_epoch, replay_steps=replay_steps):
            if replay_steps is None:
                logger.info("Fast-forwarded %s to last_epoch=%d", name, lr_scheduler.last_epoch)
            else:
                logger.info(
                    "Fast-forwarded %s by %s (epoch %d of a per-step run) to "
                    "last_epoch=%d", name,
                    _plural(replay_steps, "optimizer step"), start_epoch,
                    lr_scheduler.last_epoch,
                )
        else:
            return lr_scheduler, emit_advisory(
                f"{name} could not be repositioned to epoch {start_epoch}, so "
                f"this resumed run starts its learning-rate schedule over from "
                f"the beginning while the epoch counter continues from "
                f"{start_epoch}. Wire the scheduler through "
                f"CheckpointSaver.lr_scheduler AND CheckpointLoader.lr_scheduler "
                f"so its exact state is stored and restored instead of replayed "
                f"-- for a metric-driven schedule like ReduceLROnPlateau that is "
                f"the only faithful way, because its plateau history is not "
                f"recoverable from the epoch number.",
                kind=SCHEDULE_RESUME_WARNING_KIND,
                prefix=SCHEDULE_NOTE_PREFIX,
                context=context,
                logger=logger,
            )

    return lr_scheduler, None


#: Prefix every schedule-length note carries into the canvas log. The Log
#: tab has no warning severity (``LogEntry.type`` is info/error/success), so
#: the marker in the text is the only thing distinguishing an advisory from
#: a ``Print`` node's output -- the same device ``PythonScript`` uses for its
#: dropped-key notes.
SCHEDULE_NOTE_PREFIX = "[TrainingLoop] "

#: ``kind`` on the ``WarningSignal`` these notes are also sent as, which is
#: what a client would branch on. Stable token; the sentence is the detail.
SCHEDULE_WARNING_KIND = "lr_schedule_mismatch"

#: The other schedule advisory, kept a SEPARATE token (#149): "the schedule
#: you configured does not fit this run" and "this resumed run could not put
#: the schedule back where it was" are different problems with different
#: fixes, and a client that branches on ``kind`` needs to tell them apart.
SCHEDULE_RESUME_WARNING_KIND = "lr_schedule_resume_lost"

#: The fact every one of the notes below is a consequence of, at the default
#: ``scheduler_step=epoch``.
_PER_EPOCH = (
    "TrainingLoop steps the scheduler once per EPOCH, so this parameter "
    "counts epochs, not batches"
)

#: Its ``scheduler_step=optimizer_step`` twin (#308). #303 added that mode and
#: every note below went on saying "epochs" regardless, which told a correctly
#: configured per-step run to break itself.
_PER_STEP = (
    "TrainingLoop.scheduler_step=optimizer_step advances the scheduler once "
    "per OPTIMIZER STEP, so this parameter counts optimizer steps, not epochs"
)


def _plural(count: int, noun: str) -> str:
    """``"1 optimizer step"`` / ``"6 optimizer steps"``."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


class _Clock:
    """Which clock a schedule's length is measured against (#308).

    The advisory below asks one question -- "does this schedule's length
    agree with this run's?" -- and until #303 there was only one possible
    answer to "how long is the run": ``TrainingLoop.epochs``. With
    ``scheduler_step=optimizer_step`` the same schedule is measured against
    the run's OPTIMIZER-STEP budget instead, and every number, unit and
    correction in every note has to change with it. Passing a clock rather
    than duplicating the branches keeps the two modes from drifting into
    saying different things about the same trap -- and keeps the epoch-mode
    wording byte-identical to what #205/#244/#252 shipped, which the tests
    in ``test_lr_schedule_length.py`` pin.
    """

    __slots__ = ("budget", "per_step")

    def __init__(self, budget: int, *, per_step: bool) -> None:
        #: How many times the loop will step the scheduler over the run.
        self.budget = budget
        self.per_step = per_step

    @property
    def unit(self) -> str:
        return "optimizer step" if self.per_step else "epoch"

    @property
    def units(self) -> str:
        return "optimizer steps" if self.per_step else "epochs"

    @property
    def caveat(self) -> str:
        return _PER_STEP if self.per_step else _PER_EPOCH

    @property
    def budget_phrase(self) -> str:
        """How a note names the run's length.

        ``TrainingLoop.epochs=20`` is a parameter the user can go and look
        at; a step budget is derived (see :func:`_optimizer_step_budget`),
        so it is stated as a fact about the run instead of as a field name.
        """
        if self.per_step:
            return f"this run takes {_plural(self.budget, self.unit)}"
        return f"TrainingLoop.epochs={self.budget}"

    @property
    def budget_name(self) -> str:
        """The budget as a thing to be smaller or larger than."""
        return "the step budget" if self.per_step else "epochs"

    def at(self, position: int) -> str:
        """Where in the run *position* falls, in this clock's words."""
        if self.per_step:
            return f"at optimizer step {position}"
        return f"at the end of epoch {position}"

    @property
    def total_steps_unit(self) -> str:
        """Why ``total_steps`` is the number this clock says it is.

        ``OneCycleLR``'s own documentation counts optimizer steps, so in
        per-step mode the node's parameter finally means what the upstream
        docs mean -- and saying so is the fastest way to unlearn the
        epoch-mode rule.
        """
        if self.per_step:
            return (
                "that is this run's optimizer-step budget (max_steps when "
                "set, otherwise epochs x steps per epoch), which is exactly "
                "what OneCycleLR's own documentation means by a step"
            )
        return (
            "it is an epoch count here, not the batch count OneCycleLR's own "
            "documentation means by a step"
        )


def _optimizer_step_budget(
    *,
    epochs: Any,
    start_epoch: Any,
    batches_per_epoch: Any,
    accumulate_steps: Any,
    max_steps: Any,
) -> int | None:
    """How many optimizer steps this run will take in total, or ``None``.

    #308: the number a per-step schedule has to agree with. ``None`` means
    "not knowable before the run", and the caller must then emit NO advisory
    -- a guess here would nag exactly the users whose configuration the
    check cannot see, which is the failure #308 is about in a new costume.

    Derived rather than read off a parameter, because there is no single
    parameter that holds it:

    * ``max_steps`` is a CAP, not a promise. A run whose epochs run out
      first takes fewer steps than it, so it is only the budget when it
      actually binds.
    * the epoch-derived count is ``epochs x steps per epoch``; the
      conversion, including why it rounds up, is
      :func:`_steps_per_epoch`.
    * ``len(dataloader)`` does not exist for an ``IterableDataset`` or a
      hand-rolled generator, which is the unknowable case.

    Absolute, like the epoch-mode comparison: ``epochs`` is the whole run's
    target and a schedule is meant to span the whole run, so a resumed leg
    is measured against the total rather than against what is left -- which
    is consistent with where ``_fast_forward_scheduler`` puts a resumed
    per-step schedule, now that it replays the step clock rather than the
    epoch clock (#316).
    """
    try:
        epochs = int(epochs)
        start_epoch = max(0, int(start_epoch))
        accumulate_steps = max(1, int(accumulate_steps))
        max_steps = max(0, int(max_steps))
    except (TypeError, ValueError):
        return None
    if epochs < 1:
        return None

    if batches_per_epoch is not None:
        per_epoch = _steps_per_epoch(batches_per_epoch, accumulate_steps)
        if per_epoch is None:
            # A length that is present but unusable: an empty loader, or
            # something odd wired into the port. No schedule length "fits" a
            # run that takes no steps, and the run has bigger problems.
            return None
        if max_steps and max_steps < (epochs - start_epoch) * per_epoch:
            # The budget binds before the epochs run out, so the run ends
            # there: the whole run's step count is what earlier legs already
            # spent plus this call's budget.
            return start_epoch * per_epoch + max_steps
        return epochs * per_epoch

    # No ``len()``: the steps per epoch are unknowable, so the only budget
    # left is a declared one -- and only on a fresh run, where this call's
    # budget IS the whole run's. Everything else declines.
    if max_steps and start_epoch == 0:
        return max_steps
    return None


def _sequential_tail_length(tail: Any) -> int | None:
    """The declared length of a ``SequentialLR``'s last phase, or ``None``.

    Only the three the warmup families (#297) actually compose are read.
    Anything else -- an ``ExponentialLR`` tail, a plugin's own scheduler --
    has no declared length to add, so the composed total is not recoverable
    and the caller must decline rather than invent one.
    """
    import torch.optim.lr_scheduler as sched_module

    if isinstance(tail, sched_module.CosineAnnealingLR):
        value = getattr(tail, "T_max", None)
    elif isinstance(tail, (sched_module.LinearLR, sched_module.ConstantLR)):
        # ``ConstantLR(total_iters=0)`` is constant_with_warmup's hold: a
        # legitimate zero, hence ``< 0`` below rather than ``< 1``.
        value = getattr(tail, "total_iters", None)
    else:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _sequential_span(lr_scheduler: Any) -> tuple[int, int, Any] | None:
    """``(ramp_end, total, tail)`` of a warmup schedule, or ``None``.

    #308's third fix. The ``warmup_*`` families (#297/#303) compose a
    ``SequentialLR``, which matched NONE of the ``isinstance`` branches in
    :func:`_schedule_length_note` -- so the one family whose whole point is
    a step-denominated total was the one family never length-checked, in
    either mode.

    The composed total is recoverable from the object, which is what lets
    this keep the "read off the scheduler, not the node's params" rule the
    rest of the check follows: ``_milestones[-1]`` is where the tail takes
    over, and the tail carries its own length. Measured on torch 2.11 for
    all three families ``LRScheduler`` builds at warmup=3, total=10:
    warmup_cosine 3 + CosineAnnealingLR(T_max=7), warmup_linear 3 +
    LinearLR(total_iters=7), constant_with_warmup 3 +
    ConstantLR(total_iters=0).

    Both attributes are private, so anything unexpected -- a torch rename,
    a hand-built ``SequentialLR`` of schedulers that declare no length --
    returns ``None`` and the check says nothing.
    """
    schedulers = getattr(lr_scheduler, "_schedulers", None)
    milestones = getattr(lr_scheduler, "_milestones", None)
    if not schedulers or not milestones:
        return None
    try:
        ramp_end = max(int(m) for m in milestones)
    except (TypeError, ValueError):
        return None
    if ramp_end < 1:
        return None
    tail_length = _sequential_tail_length(schedulers[-1])
    if tail_length is None:
        return None
    return ramp_end, ramp_end + tail_length, schedulers[-1]


def _sequential_note(lr_scheduler: Any, clock: _Clock) -> str | None:
    """The warmup families' half of :func:`_schedule_length_note` (#308)."""
    import torch.optim.lr_scheduler as sched_module

    span = _sequential_span(lr_scheduler)
    if span is None:
        return None
    ramp_end, total, tail = span
    tail_name = type(tail).__name__
    shape = f"{ramp_end} of ramp then {total - ramp_end} of {tail_name}"

    # The ramp not finishing is reported first and on its own: it subsumes
    # "total longer than the run" (the total is never below the ramp), and
    # it is the worse of the two -- a run that ends mid-warmup never trains
    # at the learning rate the user set at all, so the LR they tuned is not
    # the LR that ran.
    if ramp_end >= clock.budget:
        if clock.per_step:
            fix = (
                f"Lower LRScheduler.warmup_steps well below {clock.budget}; a "
                f"few percent of the run is the usual choice."
            )
        else:
            # An epoch budget is small enough that "a few percent of it" is
            # usually below warmup_steps' minimum of 1, so the honest fix in
            # this mode is the mode itself: warmup_steps is denominated in
            # optimizer steps (#297) and only means what it says there.
            fix = (
                f"Either lower LRScheduler.warmup_steps below {clock.budget}, "
                f"or set TrainingLoop.scheduler_step to optimizer_step -- "
                f"these families are denominated in optimizer steps (#297), "
                f"which is the unit warmup_steps was written for."
            )
        return (
            f"This warmup schedule ramps the learning rate up over "
            f"{_plural(ramp_end, clock.unit)} but {clock.budget_phrase} "
            f"({clock.caveat}) -- the ramp never finishes, so the run never "
            f"trains at the learning rate set on the Optimizer node (it "
            f"stops around {100.0 * clock.budget / ramp_end:.0f}% of the way "
            f"up). {fix}"
        )

    if total == ramp_end:
        # constant_with_warmup: its tail is ConstantLR(total_iters=0), which
        # holds the learning rate for as long as it is stepped. There is no
        # cycle length to disagree with the run's -- a longer run is simply
        # a longer hold -- so past the ramp there is nothing to say.
        return None

    if total == clock.budget:
        return None

    if total > clock.budget:
        return (
            f"This warmup schedule spans {_plural(total, clock.unit)} "
            f"({shape}) but {clock.budget_phrase} ({clock.caveat}) -- the run "
            f"traverses only {100.0 * clock.budget / total:.1f}% of it, so "
            f"the decay never finishes and the low-learning-rate phase the "
            f"schedule exists for never happens. Set LRScheduler.total_steps "
            f"to {clock.budget}."
        )

    overrun = clock.budget - total
    if isinstance(tail, sched_module.CosineAnnealingLR):
        consequence = (
            f"past the end of the cosine the curve turns back UP, so the "
            f"last {_plural(overrun, clock.unit)} train at a RISING learning "
            f"rate"
        )
    else:
        consequence = (
            f"{tail_name} is already finished and simply holds its final "
            f"value, so the last {_plural(overrun, clock.unit)} train at "
            f"that value -- effectively zero for warmup_linear, which is "
            f"compute spent without learning"
        )
    return (
        f"This warmup schedule spans {_plural(total, clock.unit)} ({shape}) "
        f"but {clock.budget_phrase} ({clock.caveat}) -- {consequence}. Set "
        f"LRScheduler.total_steps to {clock.budget}."
    )


def _schedule_length_note(
    lr_scheduler: Any,
    epochs: int,
    *,
    per_step: bool = False,
    step_budget: int | None = None,
) -> str | None:
    """One sentence about a schedule that does not fit this run, or ``None``.

    At the default ``scheduler_step=epoch`` every scheduler ``LRScheduler``
    builds is stepped once per EPOCH by the loop below, while PyTorch's own
    documentation counts optimizer steps for several of the same parameters.
    The two units are off by ``len(dataloader)``, and nothing anywhere
    reconciles them -- so a schedule can be entirely wrong for a run without
    a single thing going red. That is the whole of #205 and #244:

    * ``CosineAnnealingLR.T_max`` larger than ``epochs`` stops the run
      partway down the cosine (the LR never reaches its minimum); smaller
      than ``epochs`` is worse, because the cosine turns back UP past
      ``T_max`` and the tail of the run trains at a rising LR. Either way
      the loss curve looks plausible and the accuracy is simply a few
      points short -- the size of gap people then go hunting for in their
      augmentation.
    * ``OneCycleLR.total_steps`` defaults to **1000** on the node, which is
      a plausible batch count and an impossible epoch count. At 20 epochs
      the run traverses 2% of the cycle: the LR warms up and never anneals,
      which is the entire point of one-cycle. This one bites a user who
      changed nothing. In the other direction it does not fail silently at
      all -- ``OneCycleLR`` raises ``Tried to step N times`` and takes the
      run with it, which is worth saying BEFORE the epochs that reach it.

    Deliberately advisory, never fatal (#244 option 4, #205's "why not just
    validate it"): a truncated schedule is a legitimate choice, and refusing
    to run is too aggressive for a teaching tool.

    ``CosineAnnealingWarmRestarts`` is the exception that stops this being a
    universal "must equal epochs" rule, and it is inverted rather than
    exempt: it reuses the node's ``T_max`` as ``T_0``, the length of the
    FIRST cycle, so equality with ``epochs`` means no restart EVER happens.
    It is warned about when ``T_0 >= epochs``, and silent below.

    Read off the SCHEDULER OBJECT rather than the ``LRScheduler`` node's
    params, so the check also covers a scheduler restored from a checkpoint,
    built by a plugin node, or subclassed -- and so it describes what will
    actually run rather than what was typed.

    **Which clock (#308).** With ``per_step`` (the caller's
    ``scheduler_step=optimizer_step``, #303) the scheduler advances once per
    optimizer step, so every length here is a step count and the run's length
    is ``step_budget`` -- see :func:`_optimizer_step_budget`. A ``per_step``
    call with no budget says NOTHING: the budget is unknowable before the run
    (an ``IterableDataset`` with no ``max_steps``) and #308 is precisely a
    report of confident wrong advice being worse than silence. Before this,
    the advisory ignored the mode and told the exact configuration #303
    recommends -- ``OneCycleLR`` with ``total_steps = max_steps`` -- to set
    ``total_steps`` to the epoch count instead, on every run.
    """
    import torch.optim.lr_scheduler as sched_module

    if lr_scheduler is None:
        return None
    try:
        epochs = int(epochs)
    except (TypeError, ValueError):
        return None
    if epochs < 1:
        return None

    if per_step:
        if step_budget is None:
            return None
        try:
            budget = int(step_budget)
        except (TypeError, ValueError):
            return None
        if budget < 1:
            return None
        clock = _Clock(budget, per_step=True)
    else:
        clock = _Clock(epochs, per_step=False)

    def _count(attr: str) -> int | None:
        """*attr* as a plain positive int, or None if it is anything else.

        A plugin scheduler may carry a tensor, a float or nothing at all
        under these names. An advisory has no business guessing.
        """
        value = getattr(lr_scheduler, attr, None)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            return None
        return value

    # Checked first because it is the one family whose length lives in a
    # composed object rather than in an attribute of its own; the rest are
    # siblings under LRScheduler, so their order cannot matter.
    if isinstance(lr_scheduler, sched_module.SequentialLR):
        return _sequential_note(lr_scheduler, clock)

    if isinstance(lr_scheduler, sched_module.CosineAnnealingWarmRestarts):
        t_0 = _count("T_0")
        if t_0 is not None and t_0 >= clock.budget:
            return (
                f"CosineAnnealingWarmRestarts restarts every T_0={t_0} "
                f"{clock.units} but {clock.budget_phrase}, so no restart will "
                f"ever happen and this run is a single cosine decay with "
                f"extra steps. Warm restarts need T_0 SMALLER than "
                f"{clock.budget_name} -- note this is the opposite of "
                f"CosineAnnealingLR, where equality is the right setting. "
                f"T_0 comes from LRScheduler.T_max."
            )
        return None

    if isinstance(lr_scheduler, sched_module.CosineAnnealingLR):
        t_max = _count("T_max")
        if t_max is None or t_max == clock.budget:
            return None
        if t_max > clock.budget:
            consequence = (
                f"the run covers only {clock.budget} of the {t_max} "
                f"{clock.units} the cosine needs, so the learning rate never "
                f"reaches its minimum"
            )
        else:
            consequence = (
                f"past T_max the cosine turns back UP, so the last "
                f"{clock.budget - t_max} {clock.unit}(s) train at a RISING "
                f"learning rate"
            )
        return (
            f"CosineAnnealingLR anneals over T_max={t_max} {clock.units} but "
            f"{clock.budget_phrase} ({clock.caveat}) -- {consequence}. "
            f"Set LRScheduler.T_max to {clock.budget} unless the mismatch is "
            f"deliberate; nothing will fail either way, the accuracy is just "
            f"quietly worse."
        )

    if isinstance(lr_scheduler, sched_module.OneCycleLR):
        total = _count("total_steps")
        if total is None or total == clock.budget:
            return None
        if total > clock.budget:
            percent = 100.0 * clock.budget / total
            return (
                f"OneCycleLR spans total_steps={total} but "
                f"{clock.budget_phrase} ({clock.caveat}) -- this run "
                f"traverses only {percent:.1f}% of the one-cycle schedule, so "
                f"the learning rate warms up and NEVER anneals, which is the "
                f"whole point of one-cycle. Set LRScheduler.total_steps to "
                f"{clock.budget}: {clock.total_steps_unit}."
            )
        return (
            f"OneCycleLR spans total_steps={total} but "
            f"{clock.budget_phrase} ({clock.caveat}) -- it will raise "
            f"\"Tried to step {total + 1} times\" {clock.at(total + 1)} and "
            f"take the run down with it. Set LRScheduler.total_steps to "
            f"{clock.budget}."
        )

    # The remaining two are not cycle lengths but periods, and only the
    # degenerate case is reported: a scheduler wired into a run too short to
    # ever reach its first drop does nothing at all, which is the same
    # silent-accuracy-loss shape as the cosine cases above and the one
    # reading of "the two disagree" that has no legitimate counter-example.
    # A period merely LONGER than ideal is a tuning choice and stays silent.
    if isinstance(lr_scheduler, sched_module.MultiStepLR):
        milestones = getattr(lr_scheduler, "milestones", None)
        try:
            first = min(int(m) for m in milestones)
        except (TypeError, ValueError):
            return None
        if first < clock.budget:
            return None
        return (
            f"MultiStepLR's earliest milestone is {clock.unit} {first} but "
            f"{clock.budget_phrase} ({clock.caveat}) -- no drop will "
            f"ever happen and the run trains at a constant learning rate. "
            f"Lower LRScheduler.step_size below {clock.budget}; the "
            f"milestones are 1x, 2x, 3x and 4x that value."
        )

    if isinstance(lr_scheduler, sched_module.StepLR):
        step_size = _count("step_size")
        if step_size is None or step_size < clock.budget:
            return None
        return (
            f"StepLR drops the learning rate every {step_size} {clock.units} "
            f"but {clock.budget_phrase} ({clock.caveat}) -- the drop never "
            f"happens and the run trains at a constant learning rate. Lower "
            f"LRScheduler.step_size below {clock.budget}, or drop the "
            f"scheduler."
        )

    # ExponentialLR decays on every step it is given (no length to disagree
    # about) and ReduceLROnPlateau is metric-driven, so neither can be
    # checked against a run length at all, in either mode.
    return None


def _check_one_cycle_fits(
    lr_scheduler: Any,
    epochs: int,
    *,
    per_step: bool,
    step_budget: int | None,
    max_steps: int,
) -> None:
    """Refuse a OneCycleLR too short for the run before the first epoch.

    ``OneCycleLR`` raises "Tried to step N times" on the step past its
    ``total_steps``, which can be an hour into a run. The scheduler is
    stepped once per optimizer step with ``scheduler_step=optimizer_step``
    (``step_budget``, already capped by ``max_steps``) and once per epoch
    otherwise. In epoch mode a ``max_steps`` cap can end the run before the
    epochs do, so that case is left to the advisory rather than refused on
    a count the run may never reach.
    """
    import torch.optim.lr_scheduler as sched_module

    if not isinstance(lr_scheduler, sched_module.OneCycleLR):
        return
    total = getattr(lr_scheduler, "total_steps", None)
    if isinstance(total, bool) or not isinstance(total, int) or total < 1:
        return
    if per_step:
        if step_budget is None:
            return
        planned = int(step_budget)
        unit = "optimizer steps"
        how = "epochs x steps per epoch / accumulate_steps, capped by max_steps"
    else:
        if max_steps:
            return
        planned = int(epochs)
        unit = "epochs"
        how = "scheduler_step=epoch steps the scheduler once per epoch"
    if planned <= total:
        return
    raise ValueError(
        f"LRScheduler OneCycleLR has total_steps={total} but this run plans "
        f"{planned} {unit} ({how}), so OneCycleLR would raise \"Tried to step "
        f"{total + 1} times\" part-way through the run. Set "
        f"LRScheduler.total_steps to {planned}, or shorten the run to "
        f"{total} {unit}."
    )


def _report_schedule_length(
    lr_scheduler: Any,
    epochs: int,
    context: Any,
    *,
    per_step: bool = False,
    step_budget: int | None = None,
) -> str | None:
    """Emit :func:`_schedule_length_note` everywhere it can be seen.

    The delivery itself moved to ``core.advisories.emit_advisory`` in #149,
    which needs the identical three-surface treatment from
    ``CheckpointLoader``; that module's docstring is where the three
    surfaces and why each is needed are written down. What stays here is
    the DECISION -- whether there is anything to say -- which only this
    node can make.

    Never raises: an advisory must not be able to fail the run it is about.
    """
    try:
        note = _schedule_length_note(
            lr_scheduler, epochs, per_step=per_step, step_budget=step_budget)
    except Exception:  # noqa: BLE001 - a note is never worth an exception
        logger.debug("could not check the LR schedule's length", exc_info=True)
        return None
    if note is None:
        return None

    return emit_advisory(
        note,
        kind=SCHEDULE_WARNING_KIND,
        prefix=SCHEDULE_NOTE_PREFIX,
        context=context,
        logger=logger,
    )


class TrainingLoopNode(BaseNode):
    """Train a model, optionally resuming a previous run.

    **Indexing basis (#118).** Two things are counted differently and the
    difference is deliberate:

    * *Epoch numbers are absolute* -- they index the whole training run, not
      this call. ``epochs`` is the absolute target, the loop runs
      ``range(start_epoch, epochs)``, and the epoch numbers in the log lines,
      the ``epoch`` field of progress events and ``metrics["best_epoch"]`` are
      all the absolute one. Resuming at 2 with ``epochs=4`` reports "3/4" and
      "4/4".
    * *Arrays are per call* -- the ``losses`` and ``val_losses`` outputs, the
      ``losses`` field of progress events and ``metrics["lr_history"]`` cover
      only the epochs **this** call ran. A resumed leg's ``losses`` therefore
      holds the remaining epochs alone, not the whole history; the earlier
      epochs live in the checkpoint's ``losses``. Map array index to absolute
      epoch with ``metrics["start_epoch"]``, which progress events also carry
      as ``start_epoch`` whenever it is non-zero.

    **Stopping (#122).** ``context.should_stop()`` is polled once per batch,
    training and validation alike, so Stop lands within one batch instead of
    at the end of the run. On a stop the node does NOT raise: it writes an
    interrupt checkpoint (``MODELS_DIR/interrupted/``, registered as an
    ``exec_run_artifacts`` row of kind ``checkpoint``), returns the partial
    ``losses``/``val_losses``/``metrics`` it has, and marks the result
    interrupted so the engine reports an ``interrupted`` node status.
    Resuming is the ordinary #118 path -- ``CheckpointLoader.epoch`` into
    ``start_epoch`` -- and the checkpoint stores the number of COMPLETE
    epochs, so a run stopped part-way through epoch 3 resumes by re-running
    epoch 3 over the weights that partial epoch already produced.

    One consequence worth knowing: an interruption during VALIDATION leaves
    ``val_losses`` one entry shorter than ``losses``, because that epoch's
    training finished and its validation did not.

    **Periodic checkpointing (#203).** ``should_stop()`` and the interrupt
    checkpoint above cover every way a RUN can end early -- a Stop click, a
    cancelled browser tab, the submitting process exiting. None of them
    cover the SERVER PROCESS dying outright (SIGKILL, an OOM kill, a
    restart): that path never reaches the interrupt checkpoint, because it
    only runs on the way OUT of a node that has already decided to return.
    (NOT power loss -- ``write_checkpoint`` deliberately skips fsync, so a
    rename can be visible with unflushed content; a process death survives
    because the OS and its page cache do, a power cut does not. See
    ``core.checkpoints``'s "Durability" section.) ``checkpoint_every``
    (epochs, ``0`` = disabled, matching ``early_stopping_patience``'s own
    convention and every other opt-in knob on this node) closes the
    process-death gap: every Nth COMPLETE epoch, on a run that is training
    normally, an ordinary checkpoint is written under ``MODELS_DIR/periodic/``
    and registered exactly like the interrupt checkpoint (an
    ``exec_run_artifacts`` row of kind ``checkpoint``, same
    ``can_record_artifacts()`` gating, same atomic write). Resuming from one
    needs no new concepts -- the same ``CheckpointLoader.epoch ->
    start_epoch`` wiring.

    Cost is real and NOT bounded while the run is active: each checkpoint is
    written synchronously on the training thread and costs roughly model
    size plus optimizer state (often several times the model's own size) --
    a 200-epoch ResNet-18 at ``checkpoint_every=1`` is on the order of
    18 GB before the run ends. Retention (``RunStore.prune``) is what
    bounds the file count, but only once a run's row ages out of the
    keep-last-N window, which structurally cannot happen while the run is
    still running -- see ``core.checkpoints``' "No row, no file" section.
    Each write's duration and this run's cumulative periodic-checkpoint
    bytes are logged (INFO), so the cost is visible rather than only felt
    as "training got slower". A run left ``interrupted`` -- including by a
    server restart retiring an abandoned one -- keeps its periodic
    checkpoint files even once retention removes its row; see
    ``RunStore.prune``'s docstring for why.

    **Fitting a bigger run on one card (#135).** Two independent levers,
    both off by default:

    * ``precision`` -- ``bf16`` runs the forward pass and the loss under
      ``autocast``, roughly halving activation memory on Ampere and newer
      with no scaler and no numerical babysitting. ``fp16`` does the same
      for older cards and adds a ``GradScaler``. See ``core.amp`` for what
      each device can honour and what happens when it cannot.
    * ``accumulate_steps`` -- run N micro-batches, dividing each one's loss
      by N, and step the optimizer once. Gradients are then mathematically
      the same as one batch N times larger (exactly, when the loss is a
      mean and every micro-batch is full), so a batch size the card cannot
      hold becomes a batch size it can.

    The two compose, and both interact with the rest of the loop in ways
    worth stating: gradient clipping happens at STEP time over the whole
    accumulated gradient (never per micro-batch, which would clip a
    quarter of a gradient to the full-gradient threshold); ``max_steps``
    counts OPTIMIZER steps, so it means the same thing at any
    ``accumulate_steps``; and ``train_loss_batch`` keeps being stepped by
    micro-batch, because that is what it measures.

    **Metrics (#122).** Per epoch, stepped by the ABSOLUTE epoch number:
    ``train_loss``, ``lr``, ``val_loss`` when a validation loader is wired,
    and ``patience_counter``/``best_epoch`` when early stopping is on. Under
    the ``batch_metrics`` option, ``train_loss_batch`` per batch, stepped by
    the global batch index. Note the rename: the series the run service used
    to INFER from the epoch progress payload was called ``loss``; it is
    ``train_loss`` now, which is the same number under a name that lines up
    with ``val_loss``.

    **val_accuracy (#202).** Recorded alongside ``val_loss``, under the same
    gate (a validation loader must be wired) plus one more: ``loss_fn`` must
    be a classification loss (``nn.CrossEntropyLoss`` or ``nn.NLLLoss`` --
    the only two in this repo's loss map whose targets are integer class
    indices against ``[B, C]`` logits, which is the shape ``argmax(dim=1)``
    assumes) -- or ``nn.BCEWithLogitsLoss`` on a single-output model, scored
    as binary at logit 0 exactly like ``EvaluateModel``. A regression run or
    a multi-label BCE run therefore never gets a val_accuracy series.
    ``monitor`` (default ``val_loss``) can point early stopping at
    it instead; requesting ``val_accuracy`` without either gate above
    holding falls back to ``val_loss`` with a warning rather than
    comparing against a value that was never computed.

    **The schedule's length (#205, #244).** The scheduler is stepped once
    per EPOCH (the ``LR Scheduler step`` block below), which makes every
    cycle-length parameter on ``LRScheduler`` an epoch count -- including
    the two PyTorch itself counts batches for. Before the first epoch runs,
    :func:`_schedule_length_note` compares the schedule the node was handed
    against ``epochs`` and says so when they disagree, on the server log, on
    the run's durable event log (the Runs panel) and in the node's
    ``__log__`` (the canvas Log tab). Advisory only: it never changes the
    schedule and never fails the run, because a truncated schedule is a
    legitimate choice.
    """

    NODE_NAME = "TrainingLoop"
    CATEGORY = "Training"
    DESCRIPTION = "Train a model for n epochs; outputs model and losses"
    DETAILS = (
        "Validation, early stopping, LR scheduling, gradient clipping, mixed "
        "precision and gradient accumulation are all optional. A run resumes by "
        "feeding CheckpointLoader.epoch into start_epoch; epoch numbers are "
        "absolute, while the losses arrays cover only the epochs this call ran. "
        "Stop writes an interrupt checkpoint and returns the partial curves "
        "instead of raising."
    )

    #: #253. Training IS a side effect: it mutates the incoming model's
    #: weights and the optimizer's buffers in place, and writes a metric
    #: series per epoch. A cache hit replays the recorded outputs without
    #: calling ``execute``, so none of that happens -- the second Run of a
    #: graph did no training at all and still reported success. The returned
    #: ``model`` handle looks like the whole story and is not, which is the
    #: same shape as the writer nodes in #143 and ``PythonScript`` in #256.
    #:
    #: Deliberately independent of what feeds this node. Making the weight
    #: source non-cacheable propagates down here for SequentialModel-shaped
    #: graphs, but ``ModelLoader``/``CheckpointLoader`` stay cacheable by
    #: #144, so a resume-from-disk graph would still cache the training away.
    #: ``DiffusionTrainingLoop`` already declared this; the generic loop did
    #: not, and inherited ``True`` from ``BaseNode``.
    cacheable = False

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="model", data_type=DataType.MODEL, description="Model to train"),
            PortDefinition(name="dataloader", data_type=DataType.DATALOADER, description="Training data loader"),
            PortDefinition(name="optimizer", data_type=DataType.OPTIMIZER, description="Optimizer for parameter updates"),
            PortDefinition(name="loss_fn", data_type=DataType.LOSS_FN, description="Loss function"),
            PortDefinition(name="val_dataloader", data_type=DataType.DATALOADER, description="Validation data loader", optional=True),
            PortDefinition(name="lr_scheduler", data_type=DataType.ANY, description="Learning rate scheduler", optional=True),
            PortDefinition(
                name="start_epoch",
                data_type=DataType.SCALAR,
                description=(
                    "Resume from this epoch (0-based). Wire CheckpointLoader.epoch here; "
                    "the loop then runs epochs start_epoch..epochs-1"
                ),
                optional=True,
            ),
            PortDefinition(
                name="grad_scaler_state",
                data_type=DataType.ANY,
                description=(
                    "fp16 loss-scale state to resume from. Wire "
                    "CheckpointLoader.grad_scaler_state here; ignored unless "
                    "precision is fp16"
                ),
                optional=True,
            ),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="model", data_type=DataType.MODEL, description="Trained model (best if early stopping)"),
            PortDefinition(
                name="optimizer",
                data_type=DataType.OPTIMIZER,
                description=(
                    "The optimizer this run actually trained with. Wire it "
                    "to CheckpointSaver.optimizer so the save path is a "
                    "visible edge rather than an assumption (#148): it is "
                    "the same object as the input port whenever that one was "
                    "usable, and a REBUILT one when it was not (an optimizer "
                    "whose parameters did not line up with the model), which "
                    "is the case where wiring CheckpointSaver from the "
                    "Optimizer node instead stores state that never trained. "
                    "After early stopping restores the best weights, the "
                    "optimizer state is still the last epoch's."
                ),
            ),
            PortDefinition(name="losses", data_type=DataType.TENSOR, description="Training loss per epoch: the mean of that epoch's per-batch losses, so a short last batch counts as much as a full one"),
            PortDefinition(name="val_losses", data_type=DataType.TENSOR, description="Validation loss per epoch, the mean of the per-batch losses like losses (empty if no val_dataloader)"),
            PortDefinition(name="metrics", data_type=DataType.ANY, description="Training metrics dict (final_loss, best_epoch, lr_history, etc.)"),
            PortDefinition(
                name="epoch",
                data_type=DataType.SCALAR,
                description=(
                    "Complete epochs at the end of this call, counted from "
                    "the start of the whole run (start_epoch included). Wire "
                    "it to CheckpointSaver.epoch so the checkpoint resumes "
                    "where training stopped, early stopping and max_steps "
                    "included"
                ),
            ),
            PortDefinition(
                name="grad_norms",
                data_type=DataType.TENSOR,
                description=(
                    "Pre-clip global gradient norm of every optimizer step "
                    "this call took, one value per step (not thinned by "
                    "log_interval). Empty when log_grad_norm is off"
                ),
            ),
            PortDefinition(
                name="grad_scaler_state",
                data_type=DataType.ANY,
                description=(
                    "fp16 loss-scale state to store in a checkpoint "
                    "(None unless precision is fp16)"
                ),
            ),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="epochs", param_type=ParamType.INT, default=5, description="Number of training epochs", min_value=1),
            ParamDefinition(
                name="device",
                param_type=ParamType.SELECT,
                default="auto",
                options=list(DEVICE_PARAM_OPTIONS),
                description=DEVICE_PARAM_DESCRIPTION,
                advanced=True,
            ),
            ParamDefinition(
                name="early_stopping_patience",
                param_type=ParamType.INT,
                default=0,
                description="Stop if the monitored metric doesn't improve for N epochs (0 = disabled)",
                min_value=0,
            ),
            ParamDefinition(
                name="monitor",
                param_type=ParamType.SELECT,
                default="val_loss",
                description=(
                    "Metric early stopping watches. val_loss: lower is "
                    "better (the default). val_accuracy: higher is "
                    "better -- only recorded for a classification loss "
                    "(CrossEntropyLoss/NLLLoss, or BCEWithLogitsLoss on a "
                    "single-output model) with a val_dataloader "
                    "wired; falls back to val_loss with a warning when "
                    "neither holds, rather than watching a value that "
                    "was never computed."
                ),
                options=["val_loss", "val_accuracy"],
            ),
            ParamDefinition(
                name="checkpoint_every",
                param_type=ParamType.INT,
                default=0,
                description=(
                    "Save a checkpoint every N completed epochs, so a "
                    "server crash loses at most N epochs instead of the "
                    "whole run. Independent of CheckpointSaver and resumes "
                    "the same way: wire CheckpointLoader.epoch to "
                    "start_epoch. Each checkpoint is roughly model size "
                    "plus optimizer state (often several times the "
                    "model's own size), written synchronously on the "
                    "training thread; a low N on a large model over a "
                    "long run can use many GB before the run ends, since "
                    "nothing bounds this while the run is still active "
                    "(0 = disabled)"
                ),
                min_value=0,
            ),
            ParamDefinition(
                name="grad_clip_norm",
                param_type=ParamType.FLOAT,
                default=0.0,
                description="Max gradient norm for clipping (0 = disabled)",
                min_value=0.0,
            ),
            ParamDefinition(
                name="batch_metrics",
                param_type=ParamType.BOOL,
                default=False,
                description=(
                    "Also record the loss of every batch as the "
                    "'train_loss_batch' series (off by default: one row per "
                    "batch is a lot of rows)"
                ),
            ),
            ParamDefinition(
                name="precision",
                param_type=ParamType.SELECT,
                default="fp32",
                description=(
                    "Mixed precision. bf16 roughly halves activation memory "
                    "on Ampere and newer with no other change; fp16 does the "
                    "same on older cards and adds a loss scaler. val_accuracy "
                    "floats at this same precision rather than being forced "
                    "to fp32, so it stays comparable with val_loss -- but a "
                    "lower-precision logit can flip an argmax on a near-tie "
                    "and shift the reported accuracy slightly. A device "
                    "that cannot honour the choice falls back to fp32 and "
                    "says so."
                ),
                options=list(PRECISIONS),
                advanced=True,
            ),
            ParamDefinition(
                name="accumulate_steps",
                param_type=ParamType.INT,
                default=1,
                description=(
                    "Run this many batches before each optimizer step, "
                    "dividing each one's loss by the same number. 4 at "
                    "batch_size 8 gives the gradients of batch_size 32 "
                    "while only ever holding 8 in memory, as long as the "
                    "loss is a mean, every batch is full and no layer "
                    "looks across the batch (BatchNorm does) (1 = off)."
                ),
                min_value=1,
                advanced=True,
            ),
            ParamDefinition(
                name="max_steps",
                param_type=ParamType.INT,
                default=0,
                description=(
                    "Stop after this many optimizer steps in total, whatever "
                    "epochs says. Counts optimizer steps, not batches, so it "
                    "means the same thing at any accumulate_steps "
                    "(0 = no limit)"
                ),
                min_value=0,
                advanced=True,
            ),
            ParamDefinition(
                name="log_interval",
                param_type=ParamType.INT,
                default=1,
                description=(
                    "Record every Nth batch when batch metrics are on. Raise "
                    "it to thin out a long run's chart."
                ),
                min_value=1,
                visible_when={"batch_metrics": True},
                advanced=True,
            ),
            ParamDefinition(
                name="scheduler_step",
                param_type=ParamType.SELECT,
                default="epoch",
                options=["epoch", "optimizer_step"],
                description=(
                    "When the LR scheduler advances (#297). `epoch` is the "
                    "historical behavior; `optimizer_step` steps it after "
                    "every optimizer update, which is what step-denominated "
                    "schedules (warmup_cosine, OneCycleLR with total_steps = "
                    "max_steps) need in a step-budgeted run. "
                    "ReduceLROnPlateau is metric-driven and stays per-epoch "
                    "in either mode. This also decides what every length on "
                    "the LRScheduler node means (T_max, total_steps, "
                    "step_size) and which clock the schedule-length advisory "
                    "measures them against: epochs here, this run's "
                    "optimizer-step budget there (#308)."
                ),
                advanced=True,
            ),
            ParamDefinition(
                name="log_grad_norm",
                param_type=ParamType.BOOL,
                default=False,
                description=(
                    "Record the pre-clip global gradient norm each "
                    "log_interval-th optimizer step as a grad_norm series "
                    "(plus grad_norm_clipped when grad_clip_norm is set) — "
                    "the raw material of loss-spike and stability forensics "
                    "(#298)."
                ),
                advanced=True,
            ),
            ParamDefinition(
                name="log_update_ratio",
                param_type=ParamType.BOOL,
                default=False,
                description=(
                    "Record ||lr x grad|| / ||weights|| (global "
                    "approximation) each log_interval-th optimizer step as "
                    "an update_ratio series — the classic signal for "
                    "learning-rate health: ~1e-3 is a common healthy scale "
                    "(#298)."
                ),
                advanced=True,
            ),
            ParamDefinition(
                name="val_every_steps",
                param_type=ParamType.INT,
                default=0,
                min_value=0,
                description=(
                    "Evaluate the wired val_dataloader every N optimizer "
                    "steps mid-epoch and record a val_loss_step series "
                    "(0 = off). For epochs=1 + max_steps runs this is the "
                    "only way to get a validation CURVE instead of one "
                    "terminal point (#298)."
                ),
                advanced=True,
            ),
            ParamDefinition(
                name="checkpoint_every_steps",
                param_type=ParamType.INT,
                default=0,
                min_value=0,
                description=(
                    "Save a periodic checkpoint every N optimizer steps "
                    "(0 = off). Step-milestone snapshots are the raw "
                    "material for studying capability emergence; per-epoch "
                    "checkpointing never fires inside a single-epoch run "
                    "(#298). Each file stores the number of complete epochs, "
                    "so resuming from one re-runs the epoch it was taken in. "
                    "Same size warning as checkpoint_every."
                ),
                advanced=True,
            ),
            ParamDefinition(
                name="deterministic",
                param_type=ParamType.BOOL,
                default=False,
                description=(
                    "Ask torch for deterministic kernels. Ops with no "
                    "deterministic implementation warn instead of failing."
                ),
                advanced=True,
            ),
            ParamDefinition(
                name="tensorboard",
                param_type=ParamType.BOOL,
                default=False,
                description=(
                    "Also write the metrics as TensorBoard event files, "
                    "under the run's own folder. Open them with "
                    "`tensorboard --logdir <path>`; the path is listed as an "
                    "artifact of the run."
                ),
                advanced=True,
            ),
            ParamDefinition(
                name="strategy",
                param_type=ParamType.SELECT,
                default=STRATEGY_SINGLE,
                options=list(STRATEGIES),
                description=(
                    "single: train in one process (the default). ddp: train "
                    "one model across the GPUs of a run queued on a worker "
                    "with two or more cards, one process per card "
                    "(DistributedDataParallel); batch_size is per card. "
                    "Anywhere else (the canvas, this server, one card, an "
                    "exported script) ddp trains in one process and says so."
                ),
                advanced=True,
            ),
        ]

    def execute(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        progress_callback: Any | None = None,
        *,
        context: Any = None,
    ) -> dict[str, Any]:
        """Own the TensorBoard writer's lifetime; train in ``_run_training``.

        The split exists for one reason: ``close_and_register`` must run on
        the exception path too. "No row, no file" (``core.checkpoints``, and
        ``open_run_writer``'s own docstring) means a directory nothing
        references is litter no retention sweep can find -- and a run that
        raises mid-training is *exactly* when the partial loss curve matters
        most. Registering it here means a crashed run's curves are listed as
        an artifact and reachable from the Runs panel, instead of sitting on
        disk with nothing pointing at them.

        Queueing it in a ``finally`` also makes it genuinely LAST, after
        ``save_interrupt_checkpoint``, which is what
        ``close_and_register``'s tail-safety docstring always claimed and
        did not previously get: the outbox drops the OLDEST item, so an
        artifact row queued before a burst of per-batch progress frames is
        the one that disappears.
        """
        from ...core.tensorboard import close_and_register, open_run_writer

        # #136: the same series, in a second place. Opened BEFORE any
        # training so the "no row, no file" check happens before the
        # directory is created, not after a full run has filled it.
        #
        # It also sits before this method's input unpacking and parameter
        # coercion, and that ordering is deliberate -- core#136 re-review,
        # N-3. The cost is that an ``execute`` which dies while reading its
        # own inputs now leaves a 40-byte header-only directory AND an
        # artifact row, where it previously left nothing. The gain is that
        # every failure AFTER that point -- ``model.to(device)`` running out
        # of memory, an optimizer that rejects the model's parameters, a
        # first batch that raises -- leaves a directory that is INDEXED
        # rather than orphaned. Those failures already created the directory
        # before this change; what they did not create was the row pointing
        # at it, so they were litter no retention sweep could find. Trading
        # "nothing" for "a row" on a narrow window (graph validation already
        # rejects unconnected required inputs) to convert real orphans into
        # listed artifacts is the right way round. Please do not "fix" this
        # by moving the open below the input unpacking.
        tb_writer = (open_run_writer(context)
                     if bool(params.get("tensorboard", False)) else None)
        try:
            # #792: (None, None) for strategy=single, so that path is the
            # loop as it always was. A rank other than 0 records no
            # artifacts, so its TensorBoard writer above is already None.
            parallel, strategy_note = data_parallel_for(
                params, context, log=logger)
            result = self._run_training(
                inputs, params, progress_callback,
                context=context, tb_writer=tb_writer,
                parallel=parallel, strategy_note=strategy_note,
            )
        finally:
            # Total by contract (see close_and_register): raising in here
            # would REPLACE whatever killed the run with an error about
            # logging, which is the one thing instrumentation must never do.
            tb_logdir = close_and_register(tb_writer, context)

        if tb_logdir is not None and isinstance(result.get("metrics"), dict):
            result["metrics"]["tensorboard_logdir"] = tb_logdir
        return result

    def _run_training(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        progress_callback: Any | None = None,
        *,
        context: Any = None,
        tb_writer: Any = None,
        parallel: Any = None,
        strategy_note: str | None = None,
    ) -> dict[str, Any]:
        import torch
        import torch.nn as nn

        from ...core.amp import AmpPolicy
        from ...core.device_utils import resolve_node_device, to_device
        from ...core.loop_control import (
            EVENT_BATCH,
            ProgressThrottle,
            interrupted_result,
            loader_length,
            save_interrupt_checkpoint,
            save_periodic_checkpoint,
            stop_checker,
        )
        from ...core.seeding import apply_determinism

        model = inputs["model"]
        dataloader = inputs["dataloader"]
        optimizer = inputs["optimizer"]
        loss_fn = inputs["loss_fn"]
        # CrossEntropyLoss / NLLLoss are the only two losses in this repo's
        # map (loss_node.py's LOSS_TYPES) whose targets are integer class
        # indices against [B, C] logits -- the shape argmax(dim=1) assumes.
        # Every other loss (BCE*, the regression losses) is not
        # argmax-shaped, so val_accuracy is only ever computed, recorded,
        # or monitored by early stopping when this holds. Getting this
        # wrong in the permissive direction -- e.g. admitting a
        # multi-label BCEWithLogitsLoss head -- either crashes on a shape
        # mismatch or
        # silently broadcasts into a meaningless number, which is worse
        # than not shipping the feature at all.
        is_classification_loss = isinstance(loss_fn, (nn.CrossEntropyLoss, nn.NLLLoss))
        # The one BCE case that IS a classifier with a well-defined
        # prediction: a single logit per example ([B] or [B, 1]), predicted
        # positive above 0. ``count_correct`` (shared with EvaluateModel)
        # scores exactly that shape since #733, so a binary classifier
        # trained here gets the same val_accuracy EvaluateModel reports for
        # it. Admitted per BATCH by ``_single_logit``: a multi-label head
        # ([B, C], C > 1) still records none.
        is_binary_logit_loss = isinstance(loss_fn, nn.BCEWithLogitsLoss)
        check_loss_shapes = _is_elementwise_loss(loss_fn)
        val_dataloader = inputs.get("val_dataloader")
        lr_scheduler = inputs.get("lr_scheduler")
        start_epoch = _coerce_start_epoch(inputs.get("start_epoch"))
        from ..llm.causal_lm_model_node import check_vocab_fits, tokenizer_vocab_size_of
        for loader in (dataloader, val_dataloader):
            check_vocab_fits(model, tokenizer_vocab_size_of(loader), node="TrainingLoop")

        epochs = params.get("epochs", 5)
        device = resolve_node_device(params.get("device"), context)
        if parallel is not None:
            # #792: each rank trains on its own card, whatever the param
            # names; the other ranks are waiting for rank 0 to get here.
            if device != parallel.device:
                logger.info("strategy=ddp: rank %d trains on %s (device "
                            "param resolves to %s)", parallel.state.rank,
                            parallel.device, device)
            device = parallel.device
            parallel.enter()
        patience = params.get("early_stopping_patience", 0)
        monitor = params.get("monitor", "val_loss")
        checkpoint_every = int(params.get("checkpoint_every", 0) or 0)
        grad_clip = params.get("grad_clip_norm", 0.0)
        batch_metrics = bool(params.get("batch_metrics", False))
        max_steps = int(params.get("max_steps", 0) or 0)
        log_interval = max(1, int(params.get("log_interval", 1) or 1))
        # #297/#298 research controls, all default-off / historical-default.
        scheduler_per_step = str(
            params.get("scheduler_step", "epoch") or "epoch") == "optimizer_step"
        log_grad_norm = bool(params.get("log_grad_norm", False))
        log_update_ratio = bool(params.get("log_update_ratio", False))
        val_every_steps = max(0, int(params.get("val_every_steps", 0) or 0))
        checkpoint_every_steps = max(
            0, int(params.get("checkpoint_every_steps", 0) or 0))
        accumulate_steps = max(1, int(params.get("accumulate_steps", 1) or 1))

        # Built once for the whole call, so the fallback warning is logged
        # once rather than per batch, and so an fp16 run's loss scale is one
        # continuous trajectory instead of restarting every epoch.
        policy = AmpPolicy.for_device(params.get("precision"), device)
        policy.load_state_dict(inputs.get("grad_scaler_state"))

        # ORed with the run option rather than overriding it: the run-level
        # switch is "make this whole run reproducible" and a node must not
        # be able to opt out of it. Turning it on here covers the case the
        # run option cannot reach — a graph exported to Python, or a canvas
        # run whose submitter did not ask.
        #
        # Safe to latch from inside a node because ``execute_graph`` wraps
        # every run in ``deterministic_scope`` and hands the process setting
        # back afterwards. Without that, opening someone else's saved graph
        # would have made every LATER run in the server deterministic.
        if bool(params.get("deterministic", False)) or getattr(
                context, "deterministic", False):
            apply_determinism(True)

        def record_metric(name: str, value: Any, step: int) -> None:
            """One point, to the run's metric store and to TensorBoard.

            One call site for both so the two can never drift into
            disagreeing about what was recorded -- which would be the worst
            possible failure for something whose only job is to say what
            happened.
            """
            if context is not None:
                context.log_metric(name, value, step)
            if tb_writer is not None:
                tb_writer.add_scalar(name, value, step)

        should_stop = stop_checker(context)
        if parallel is not None:
            # One answer on every rank, so a Stop ends them all at the same
            # batch; and each rank reads its own shard of each loader.
            should_stop = parallel.stop_checker(should_stop)
            dataloader = parallel.shard(dataloader, "dataloader")
            if val_dataloader is not None:
                val_dataloader = parallel.shard(val_dataloader,
                                                "val_dataloader")
                # The shard is padded to the length of the others with
                # repeated samples; those are cut out of validation below
                # so val_loss and val_accuracy count each sample once.
                val_real_samples = parallel.real_samples(val_dataloader)
        throttle = ProgressThrottle(progress_callback)
        # Looks only at loss values already read back below; see loss_watch.
        loss_watch = LossWatch(context=context, logger=logger)
        total_batches = loader_length(dataloader)
        total_val_batches = loader_length(val_dataloader)

        model = to_device(model, device)
        loss_fn = to_device(loss_fn, device)

        # #118: keep the incoming optimizer (and therefore its state) whenever
        # it is usable for this model -- see _prepare_optimizer for the rule.
        optimizer, optimizer_mode = _prepare_optimizer(optimizer, model)
        # The training forward pass. Under ddp it goes through the DDP
        # wrapper, whose backward all-reduces the gradients; ``model`` stays
        # the plain module for everything else (validation, state_dict,
        # checkpoints, the output port).
        forward = model if parallel is None else parallel.wrap(model)
        # ``resume_note`` (#149) fires only on a resumed run whose schedule
        # could not be put back where it was -- see _prepare_scheduler.
        #
        # #316: the fast-forward has to replay the clock the loop will step,
        # so a per-step run hands it the optimizer steps the earlier epochs
        # took. Nothing stores that number (a checkpoint carries ``epoch``
        # and no step count), so it is derived from this run's own batch
        # count -- and is None when there is no batch count to derive it
        # from, which _prepare_scheduler turns into a refusal rather than a
        # quietly wrong replay.
        completed_steps = (
            _completed_optimizer_steps(
                start_epoch=start_epoch,
                batches_per_epoch=total_batches,
                accumulate_steps=accumulate_steps,
            )
            if scheduler_per_step else None
        )
        lr_scheduler, resume_note = _prepare_scheduler(
            lr_scheduler, optimizer, start_epoch, optimizer_mode, context,
            per_step=scheduler_per_step, completed_steps=completed_steps)

        # #205 / #244: does the schedule's length agree with this run's? The
        # comparison is only possible HERE -- LRScheduler cannot see the
        # TrainingLoop it feeds (nothing on ExecutionContext exposes the
        # graph) and validate_graph has no non-fatal channel to say it in.
        # Checked against the ABSOLUTE ``epochs``, not ``epochs -
        # start_epoch``: a resumed scheduler is fast-forwarded to where the
        # run already stands by _prepare_scheduler -- ``start_epoch`` on the
        # epoch clock, ``completed_steps`` on the per-step one (#316) -- so
        # the schedule still spans the whole run.
        #
        # #308: WHICH length depends on ``scheduler_step``. Per-epoch
        # stepping compares against ``epochs``; ``optimizer_step`` (#303)
        # advances the scheduler once per optimizer step, so it must compare
        # against this run's step budget instead -- otherwise the check tells
        # the exact configuration #303's own description recommends
        # (OneCycleLR with total_steps = max_steps) to set total_steps to the
        # epoch count, every single run. A budget of None means "not knowable
        # before the run" and produces no advisory at all.
        step_budget = (
            _optimizer_step_budget(
                epochs=epochs,
                start_epoch=start_epoch,
                batches_per_epoch=total_batches,
                accumulate_steps=accumulate_steps,
                max_steps=max_steps,
            )
            if scheduler_per_step else None
        )
        schedule_note = _report_schedule_length(
            lr_scheduler, epochs, context,
            per_step=scheduler_per_step, step_budget=step_budget)
        # The advisory above covers schedules that merely fit badly. A
        # OneCycleLR shorter than the run would crash part-way through, so
        # it is refused here, before any epoch is spent.
        _check_one_cycle_fits(
            lr_scheduler, epochs, per_step=scheduler_per_step,
            step_budget=step_budget, max_steps=max_steps)

        if start_epoch >= epochs:
            logger.warning(
                "start_epoch=%d is at or past epochs=%d; no epoch will run.",
                start_epoch, epochs,
            )

        # Training config for frontend display
        param_count = sum(p.numel() for p in model.parameters())
        trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        training_config = {
            "model_class": model.__class__.__name__,
            "params": param_count,
            "trainable": trainable_count,
            "optimizer": optimizer.__class__.__name__,
            "lr": optimizer.param_groups[0].get("lr", "N/A"),
            "loss_fn": loss_fn.__class__.__name__,
            "epochs": epochs,
            "start_epoch": start_epoch,
            "device": device,
            "batch_size": getattr(dataloader, "batch_size", "N/A"),
            "early_stopping": patience > 0,
            "patience": patience,
            "grad_clip_norm": grad_clip if grad_clip > 0 else "disabled",
            "has_validation": val_dataloader is not None,
            "has_lr_scheduler": lr_scheduler is not None,
            # Both the request and what the device could honour, because
            # "I asked for bf16" and "this ran in bf16" are different
            # statements and only one of them is visible from the loss curve.
            "precision": policy.precision,
            "precision_requested": policy.requested,
            "accumulate_steps": accumulate_steps,
        }
        batch_size = getattr(dataloader, "batch_size", None)
        if accumulate_steps > 1 and isinstance(batch_size, int):
            training_config["effective_batch_size"] = batch_size * accumulate_steps
        # #792: only a graph that asked for ddp gets these keys, so a
        # strategy=single run's config frame is what it always was.
        strategy_facts: dict[str, Any] = {}
        if parallel is not None:
            strategy_facts = parallel.config()
            if isinstance(batch_size, int):
                # batch_size is per rank: one optimizer step averages the
                # gradients of every rank's batch.
                training_config["effective_batch_size"] = (
                    batch_size * accumulate_steps * parallel.state.world_size)
        elif strategy_note is not None:
            strategy_facts = {"strategy": "single", "strategy_requested": "ddp"}
        training_config.update(strategy_facts)
        if policy.fell_back:
            logger.warning(
                "precision=%s was requested but %s runs this in %s; the run "
                "continues at the lower memory saving.",
                policy.requested, device, policy.precision,
            )

        if progress_callback:
            progress_callback({"event": "config", "config": training_config})

        epoch_losses: list[float] = []
        val_epoch_losses: list[float] = []
        val_epoch_accuracies: list[float] = []
        lr_history: list[float] = []

        # #203: running total of what checkpoint_every has written so far
        # THIS call, logged alongside each new periodic checkpoint. Not a
        # limit -- retention (RunStore.prune) cannot reach a still-active
        # run, so nothing here bounds it; this only makes the cost visible.
        # See checkpoint_every's own description for the size/cost warning.
        periodic_checkpoint_bytes = 0

        # Early stopping state.
        #
        # `monitor` picks which scalar is watched: val_loss (lower is
        # better, the default -- unchanged from before this param existed)
        # or val_accuracy (higher is better). val_accuracy only exists when
        # BOTH gates above hold (a val_dataloader is wired AND loss_fn is
        # classification -- see is_classification_loss); asking to monitor
        # it without either means there is no series to watch. This
        # codebase's convention for an unusable request is to degrade with
        # a loud warning rather than fail the run (precision falling back
        # to fp32, a scheduler replay that cannot proceed, ...), so the
        # same rule applies here: fall back to val_loss, which itself falls
        # further back to avg_train_loss via the pre-existing rule just
        # below when there is no val_dataloader at all. Resolved once, here
        # -- not per epoch -- so the warning (if any) is logged once.
        #
        # A THIRD reason joins the two above: `monitor` itself might not be
        # one of the two values the param declares at all. The editor never
        # sends anything else, but a hand-built graph.json or CLI
        # invocation is not guaranteed to -- and a typo ("accuracy" instead
        # of "val_accuracy") must not silently monitor loss with no signal,
        # the same way the other two reasons are not silent.
        monitor_is_accuracy = monitor == "val_accuracy"
        monitor_fallback_reason: str | None = None
        if patience > 0:
            if monitor not in ("val_loss", "val_accuracy"):
                monitor_fallback_reason = (
                    f"{monitor!r} is not a recognised monitor value "
                    "(expected 'val_loss' or 'val_accuracy')"
                )
            elif monitor_is_accuracy and val_dataloader is None:
                monitor_fallback_reason = "no val_dataloader is wired"
            elif monitor_is_accuracy and not (
                    is_classification_loss or is_binary_logit_loss):
                monitor_fallback_reason = (
                    "loss_fn is not a classification loss (CrossEntropyLoss, "
                    "NLLLoss, or BCEWithLogitsLoss on a single output)"
                )
        if monitor_fallback_reason is not None:
            logger.warning(
                "monitor=%r was requested for early stopping, but %s. "
                "Falling back to monitor=val_loss.",
                monitor, monitor_fallback_reason,
            )
            monitor_is_accuracy = False
        best_monitor_value = float("-inf") if monitor_is_accuracy else float("inf")

        # #700: a ReduceLROnPlateau built with mode="max" waits for its
        # metric to RISE. Fed the loss, every epoch that lowers the loss
        # would count as no improvement and the LR would drop while the
        # model is still getting better, so mode="max" is fed val_accuracy.
        # Refused before the first batch when the run cannot produce one:
        # the early-stopping fallback to val_loss above works because its
        # comparison flips with it, but the scheduler's direction is fixed
        # at construction and inverting it here would be a silent change.
        plateau_follows_accuracy = (
            _is_plateau(lr_scheduler)
            and getattr(lr_scheduler, "mode", "min") == "max")
        if plateau_follows_accuracy:
            if val_dataloader is None:
                plateau_accuracy_missing = "no val_dataloader is wired"
            elif not (is_classification_loss or is_binary_logit_loss):
                plateau_accuracy_missing = (
                    "loss_fn is not a classification loss (CrossEntropyLoss, "
                    "NLLLoss, or BCEWithLogitsLoss on a single output)")
            else:
                plateau_accuracy_missing = None
            if plateau_accuracy_missing is not None:
                raise ValueError(
                    "LRScheduler is ReduceLROnPlateau with mode='max', which "
                    "follows val_accuracy, but "
                    f"{plateau_accuracy_missing}. Set mode='min' to follow "
                    "the loss, or wire a val_dataloader and train with a "
                    "classification loss.")
        plateau_accuracy_missing_warned = False
        best_epoch = 0
        best_state_dict = None
        patience_counter = 0
        # Set True the epoch early stopping actually breaks the loop on.
        # NOT derived from best_state_dict/patience_counter at exit time
        # (which is what metrics["stopped_early"] used to do): the
        # monitor=val_accuracy degenerate path below can leave
        # best_state_dict at None on every epoch (nothing ever counts as
        # an improvement when there is nothing to compare), which made
        # that derivation silently say False for a run that plainly did
        # stop early.
        early_stopping_triggered = False
        # Logged once, the first epoch it happens, not every epoch of a
        # persistently-empty val_dataloader.
        monitor_value_missing_warned = False

        # Where a stop landed: the 0-based index of the batch that never ran,
        # and which loop it was in. None until someone presses Stop.
        stopped_at: dict[str, Any] | None = None
        global_batch = 0
        # Optimizer steps that actually moved the weights. Equal to
        # ``global_batch`` in the default configuration, and the honest
        # denominator once accumulation (several batches per step) or fp16
        # (a step skipped on an overflowing gradient) is in play.
        optimizer_steps = 0
        # Pre-clip gradient norm of every applied optimizer step, for the
        # ``grad_norms`` port. Kept as device tensors and stacked once at
        # the end, so collecting them adds no per-step synchronisation.
        step_grad_norms: list[Any] = []
        # Set when ``max_steps`` ends the run. Distinct from ``stopped_at``:
        # that means "a human pressed Stop and these results are partial",
        # this means "the configured budget was spent and the run is done".
        step_budget_reached = False
        # Whether this call's first training batch has been through
        # ``_check_nll_input`` yet.
        nll_checked = False

        def apply_gradients() -> tuple[bool, float | None]:
            """Clip, step, and clear -- one accumulation window's update.

            Clipping happens HERE rather than after each micro-batch's
            backward, because the thing that must be bounded is the
            gradient the optimizer actually uses. Clipping a quarter of a
            gradient against the whole-gradient threshold would leave the
            sum unbounded and the individual contributions distorted.

            The unscale before it is what makes the norm meaningful under
            fp16: the gradients are still multiplied by the loss scale at
            this point, so a clip measured on them would compare a number
            around 65536x too large against the threshold.
            """
            # The norm stays a DEVICE tensor here. ``clip_grad_norm_`` never
            # reads it back to the host (the clip coefficient is computed
            # and applied on the device), so converting it to a float would
            # be this function's only host/device synchronisation -- one
            # full queue drain per optimizer step, paid even on the steps
            # ``log_interval`` thins away. ``after_optimizer_step`` converts
            # it exactly when a series is about to record it.
            grad_norm_value: Any = None
            if grad_clip > 0:
                policy.unscale_(optimizer)
                # clip_grad_norm_ returns the PRE-clip total norm — the
                # measurement #298's telemetry wants, for free.
                grad_norm_value = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), grad_clip)
            elif log_grad_norm or log_update_ratio:
                # Norm-only measurement: an infinite threshold clips
                # nothing, and the unscale keeps the number meaningful
                # under fp16 exactly as in the clipping branch.
                policy.unscale_(optimizer)
                grad_norm_value = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf"))
            applied = policy.step(optimizer)
            optimizer.zero_grad()
            return applied, grad_norm_value

        scheduler_is_plateau = _is_plateau(lr_scheduler)

        def after_optimizer_step(grad_norm_value: Any) -> None:
            """#297/#298 per-optimizer-step work.

            Called only after a step actually applied, with the pre-clip
            gradient norm when one was measured. Scheduler stepping comes
            first so a schedule denominated in optimizer steps advances
            exactly once per step; the telemetry series are thinned by
            ``log_interval`` like the batch-loss series.
            """
            nonlocal periodic_checkpoint_bytes
            if (scheduler_per_step and lr_scheduler is not None
                    and not scheduler_is_plateau):
                lr_scheduler.step()
            if log_grad_norm and grad_norm_value is not None:
                step_grad_norms.append(
                    grad_norm_value.detach()
                    if isinstance(grad_norm_value, torch.Tensor)
                    else torch.tensor(float(grad_norm_value)))
            thinned = optimizer_steps % log_interval == 0
            if (grad_norm_value is not None and thinned
                    and (log_grad_norm or log_update_ratio)):
                # The one place the gradient norm leaves the device: a
                # thinned step that is about to record it.
                grad_norm_value = float(grad_norm_value)
            if grad_norm_value is not None and log_grad_norm and thinned:
                record_metric("grad_norm", grad_norm_value, optimizer_steps)
                if grad_clip > 0:
                    record_metric(
                        "grad_norm_clipped",
                        min(grad_norm_value, float(grad_clip)),
                        optimizer_steps)
            if grad_norm_value is not None and log_update_ratio and thinned:
                with torch.no_grad():
                    # Summed on the device and read back ONCE, rather than
                    # one synchronisation per parameter tensor.
                    squares = [
                        parameter.detach().float().norm() ** 2
                        for parameter in model.parameters()
                        if parameter.requires_grad
                    ]
                    weight_sq = (
                        float(torch.stack(squares).sum()) if squares else 0.0)
                weight_norm = weight_sq ** 0.5
                lr_now = float(optimizer.param_groups[0].get("lr", 0.0))
                record_metric(
                    "update_ratio",
                    lr_now * grad_norm_value / max(weight_norm, 1e-12),
                    optimizer_steps)
            if (val_every_steps and val_dataloader is not None
                    and optimizer_steps % val_every_steps == 0):
                # A mid-epoch validation pass. Its result is its OWN series
                # (val_loss_step, x = optimizer steps) rather than more
                # points on the per-epoch val_loss curve, which has a
                # different x-axis.
                #
                # Eval mode and no_grad draw no random numbers, but STARTING
                # an iteration over a DataLoader does: it takes a base seed
                # from the global torch RNG when the loader has no generator
                # of its own. That moved every later Dropout mask and
                # shuffle, so switching val_every_steps on changed the
                # trained weights (max |diff| 0.079 on a 2-epoch Dropout
                # MLP in the audit). ``fork_rng`` puts the CPU RNG back
                # afterwards; eval-mode layers draw nothing on the device.
                was_training = model.training
                model.eval()
                # ``0.0 + tensor`` is a tensor, so this accumulates on the
                # device from the first batch on and is read back once.
                step_val_sum: Any = 0.0
                step_val_batches = 0
                step_val_seen = 0
                with torch.no_grad(), torch.random.fork_rng(devices=[]):
                    for step_batch in val_dataloader:
                        if should_stop():
                            break
                        if (isinstance(step_batch, (list, tuple))
                                and len(step_batch) == 2):
                            step_data = to_device(step_batch[0], device)
                            step_targets = to_device(step_batch[1], device)
                        else:
                            step_data = (
                                to_device(step_batch, device)
                                if hasattr(step_batch, "to") else step_batch)
                            step_targets = None
                        if parallel is not None:
                            step_data, step_targets, kept = parallel.trim(
                                step_data, step_targets,
                                val_real_samples - step_val_seen)
                            step_val_seen += kept
                            if kept == 0:
                                continue  # the shard's padding
                        with policy.autocast():
                            step_out = _class_dim_first(
                                loss_fn, model(step_data), step_targets)
                            step_loss = _compute_loss(
                                loss_fn, step_out, step_targets, "validation",
                                elementwise=check_loss_shapes)
                        step_val_sum = step_val_sum + step_loss.detach().float()
                        step_val_batches += 1
                if parallel is not None:
                    # Every rank's shard: the sums over all of them.
                    step_val_sum, step_val_batches = parallel.sums(
                        step_val_sum, step_val_batches)
                if step_val_batches:
                    record_metric(
                        "val_loss_step",
                        float(step_val_sum) / step_val_batches,
                        optimizer_steps)
                if was_training:
                    model.train()
            if (checkpoint_every_steps
                    and optimizer_steps % checkpoint_every_steps == 0):
                # Stored ``epoch`` is the number of COMPLETE epochs, the
                # same convention as the interrupt checkpoint: this one is
                # taken mid-epoch, so a resume from it re-runs the epoch in
                # progress from batch 0. The step count names the file
                # (``-s{step}``). It used to be passed AS the epoch, so
                # CheckpointLoader.epoch handed a step count to
                # start_epoch (step 500 of a 4-epoch run resumed at epoch
                # 500 and trained nothing), and step N and epoch N wrote
                # the same file.
                milestone_path = save_periodic_checkpoint(
                    context, model, optimizer,
                    epoch=epoch,
                    step=optimizer_steps,
                    losses=torch.tensor(
                        epoch_losses, dtype=torch.float32)
                    if epoch_losses else None,
                    lr_scheduler=lr_scheduler,
                    scaler_state=policy.state_dict(),
                )
                if milestone_path is not None:
                    try:
                        periodic_checkpoint_bytes += Path(
                            milestone_path).stat().st_size
                    except OSError:
                        pass

        # ``epoch`` is the ABSOLUTE epoch index for the whole training run, not
        # an offset into this call: a resume at start_epoch=2 with epochs=4 runs
        # epochs 2 and 3, and every epoch number it reports (logs, progress
        # events, best_epoch) is that absolute number.
        for epoch in range(start_epoch, epochs):
            # ── Training phase ──
            model.train()
            if parallel is not None:
                parallel.set_epoch(dataloader, epoch)
            # The LR this epoch trains with, read before any step. With
            # ``scheduler_step=optimizer_step`` the scheduler moves the LR
            # inside the epoch, so a read at the end would record the NEXT
            # epoch's starting LR. In per-epoch mode the scheduler steps
            # after validation, so the start-of-epoch value is the same
            # number an end-of-epoch read gave.
            current_lr = optimizer.param_groups[0].get("lr", 0)
            # A DEVICE-side accumulator (``0.0 + tensor`` is a tensor). The
            # per-batch loss is never read back to the host unless a metric
            # point or a progress frame is actually due -- see the note at
            # ``batch_loss_t`` below.
            running_loss: Any = 0.0
            batch_count = 0
            # Micro-batches whose gradients are sitting in ``.grad`` waiting
            # for a step. Reset per epoch: an accumulation window never
            # spans an epoch boundary, so an epoch's last partial window is
            # applied as a step of its own rather than being carried into
            # the next epoch's first window.
            pending = 0
            optimizer.zero_grad()

            for batch_index, batch_data in enumerate(dataloader):
                # #122: once per batch, before any work. A plain
                # threading.Event read -- cheap enough to sit in the hot loop,
                # which is the whole point of doing it here rather than at the
                # node boundary the engine already checks.
                if should_stop():
                    stopped_at = {"phase": "train", "batch": batch_index}
                    break

                if isinstance(batch_data, (list, tuple)) and len(batch_data) == 2:
                    data, targets = batch_data
                    data = to_device(data, device)
                    targets = to_device(targets, device)
                else:
                    data = to_device(batch_data, device) if hasattr(batch_data, "to") else batch_data
                    targets = None

                # The forward pass AND the loss go under autocast: torch
                # picks the right dtype per op, and keeping the loss inside
                # is what makes reductions that need float32 (softmax,
                # cross-entropy) run in float32 rather than in bf16.
                with policy.autocast():
                    outputs = _class_dim_first(loss_fn, forward(data), targets)
                    if not nll_checked:
                        _check_nll_input(loss_fn, outputs)
                        nll_checked = True
                    loss = _compute_loss(
                        loss_fn, outputs, targets, "training",
                        elementwise=check_loss_shapes)

                # Divided by the WINDOW size, not by how many micro-batches
                # this window ended up with. Every micro-batch then
                # contributes exactly 1/N of the update, which is what makes
                # N windows of B equal to one batch of N*B. A final short
                # window therefore takes a proportionally smaller step, which
                # is the honest treatment of a smaller sample -- normalising
                # it back up would give a full-sized update computed from
                # fewer examples.
                policy.scale(loss / accumulate_steps).backward()
                pending += 1

                # The UNSCALED, undivided loss: what this batch actually
                # measured. The division is a detail of how the gradient is
                # assembled and must not leak into the reported curve, or
                # the same run at a different accumulate_steps would draw a
                # different chart.
                #
                # NOT ``loss.item()``. Reading a scalar off the accelerator
                # is a full host/device synchronisation: the CPU stops
                # queueing work and waits for everything already queued to
                # finish. On Apple MPS that drains the whole Metal command
                # queue every batch, which measured at ~6 ms per batch for
                # the MNIST CNN example -- 60% of a 10 ms step, and the
                # reason the example ran no faster on MPS than on CPU. The
                # value is kept on the device and converted only where a
                # number is actually needed: a thinned metric point, a
                # throttled progress frame (~2/s), or the epoch average.
                batch_loss_t = loss.detach().float()
                running_loss = running_loss + batch_loss_t
                batch_count += 1
                global_batch += 1

                if pending >= accumulate_steps:
                    applied_step, step_grad_norm = apply_gradients()
                    if applied_step:
                        optimizer_steps += 1
                        after_optimizer_step(step_grad_norm)
                    pending = 0

                if batch_metrics and global_batch % log_interval == 0:
                    # A series of its own, stepped by GLOBAL batch index --
                    # not "train_loss at a finer resolution", which would put
                    # two different x-axes in one series.
                    #
                    # ``log_interval`` thins the series without touching the
                    # step numbers, so a chart drawn at interval 10 lines up
                    # with one drawn at interval 1 -- it simply has fewer
                    # points. Keying off ``global_batch`` rather than
                    # ``batch_index`` keeps the spacing even across an epoch
                    # boundary whose batch count is not a multiple of it.
                    batch_loss_value = (float(batch_loss_t) if parallel is None
                                        else parallel.mean(batch_loss_t))
                    loss_watch.seen(batch_loss_value, epoch=epoch + 1,
                                    step=batch_index + 1, lr=current_lr)
                    record_metric("train_loss_batch", batch_loss_value,
                                  global_batch)

                # A factory, so the read-back happens only for the ~2
                # frames a second the throttle lets through.
                def batch_frame() -> dict[str, Any]:
                    batch_loss_value = float(batch_loss_t)
                    loss_watch.seen(batch_loss_value, epoch=epoch + 1,
                                    step=batch_index + 1, lr=current_lr)
                    return {
                        "event": EVENT_BATCH,
                        "epoch": epoch + 1,
                        "batch": batch_index + 1,
                        "total_batches": total_batches,
                        "loss": round(batch_loss_value, 6),
                    }
                throttle.emit(batch_frame)

                # A step budget, checked AFTER the step so ``max_steps=1``
                # means one step actually happened. It ends the epoch early,
                # and the epoch-level bookkeeping below still runs on the
                # partial epoch -- an epoch that trained on half its batches
                # has a real average loss, and dropping it would leave the
                # chart with nothing to show for the work.
                #
                # Counted in OPTIMIZER steps, so "stop after 100 steps"
                # means the same amount of learning whether the batches are
                # accumulated or not. At the default accumulate_steps=1 the
                # two counters are the same number.
                if max_steps and optimizer_steps >= max_steps:
                    step_budget_reached = True
                    break

            # The tail of a partial accumulation window. Applied rather than
            # discarded: those micro-batches already paid for their forward
            # and backward passes, and dropping their gradient would make an
            # epoch whose batch count is not a multiple of accumulate_steps
            # quietly train on less data than it read.
            #
            # NOT applied when the run is ending, for either reason. A stop
            # means "these results are partial", and stepping on the way out
            # would move the weights once more after the user asked for the
            # run to end. A spent ``max_steps`` budget is the same statement
            # in a different voice -- the tail would be an (N+1)th optimizer
            # step on a run that was told to take N, which is exactly what
            # the parameter exists to prevent.
            #
            # Either way the accumulated gradient is CLEARED rather than
            # left behind: the model is persisted in the node state store
            # between runs, so a full model's worth of ``.grad`` would stay
            # resident until some later run's first epoch zeroed it.
            if pending:
                if stopped_at is None and not step_budget_reached:
                    applied_step, step_grad_norm = apply_gradients()
                    if applied_step:
                        optimizer_steps += 1
                        after_optimizer_step(step_grad_norm)
                    # Re-checked here and not only inside the batch loop:
                    # a budget reached BY the tail step must end the run now,
                    # rather than after the next epoch has read one more
                    # batch to discover it.
                    if max_steps and optimizer_steps >= max_steps:
                        step_budget_reached = True
                else:
                    optimizer.zero_grad()
                pending = 0

            if stopped_at is not None:
                break

            # The epoch's single read-back of the training loss.
            if parallel is None:
                avg_train_loss = float(running_loss) / max(batch_count, 1)
            else:
                # The mean of every rank's batch losses: what one process
                # would report over the whole epoch.
                total_loss, total_count = parallel.sums(running_loss,
                                                        batch_count)
                avg_train_loss = total_loss / max(total_count, 1)
            epoch_losses.append(avg_train_loss)
            loss_watch.seen(avg_train_loss, epoch=epoch + 1, step=None,
                            lr=current_lr)

            lr_history.append(current_lr)

            # ── Validation phase ──
            avg_val_loss = None
            avg_val_accuracy = None
            if val_dataloader is not None:
                model.eval()
                # Device-side accumulators, same reasoning as
                # ``running_loss``: one read-back per epoch, not per batch.
                val_running_loss: Any = 0.0
                val_batch_count = 0
                val_correct: Any = 0
                # A device tensor once a batch masks ignore_index tokens,
                # read back once below.
                val_total: Any = 0
                val_seen = 0

                with torch.no_grad():
                    for batch_index, batch_data in enumerate(val_dataloader):
                        if should_stop():
                            stopped_at = {"phase": "val", "batch": batch_index}
                            break

                        if isinstance(batch_data, (list, tuple)) and len(batch_data) == 2:
                            data, targets = batch_data
                            data = to_device(data, device)
                            targets = to_device(targets, device)
                        else:
                            data = to_device(batch_data, device) if hasattr(batch_data, "to") else batch_data
                            targets = None
                        if parallel is not None:
                            data, targets, kept = parallel.trim(
                                data, targets, val_real_samples - val_seen)
                            val_seen += kept
                            if kept == 0:
                                continue  # the shard's padding

                        # Validation runs under the SAME autocast as
                        # training. Two reasons, and the second is the one
                        # that bites: the memory saving is largest exactly
                        # here (no gradients to keep, so activations are
                        # the whole cost), and a validation loss computed
                        # in a different precision from the training loss
                        # is not comparable with it -- which is the only
                        # thing anyone ever does with it.
                        with policy.autocast():
                            outputs = _class_dim_first(
                                loss_fn, model(data), targets)
                            loss = _compute_loss(
                                loss_fn, outputs, targets, "validation",
                                elementwise=check_loss_shapes)
                        val_running_loss = (
                            val_running_loss + loss.detach().float())
                        val_batch_count += 1

                        # Accuracy from this SAME forward pass -- no second
                        # model call. Same argmax-vs-label comparison as
                        # EvaluateModel (``count_correct``),
                        # deliberately at whatever precision ``outputs`` was
                        # already produced at (the policy above) rather than
                        # forced to fp32: the val_loss next to it is not
                        # fp32-forced either, and the two must stay
                        # comparable (see the ``precision`` param
                        # description for the consequence -- a lower-
                        # precision logit can flip an argmax on a near-tie).
                        #
                        # Classification-only: see is_classification_loss
                        # above. A regression/BCE loss's outputs are not
                        # [B, C] class logits, so argmax(dim=1) over them is
                        # not "the predicted class" -- it is a shape that
                        # happens to run (or, for a [B, 1] regression head,
                        # a broadcasted comparison that happens NOT to
                        # crash) and a number with no meaning either way.
                        scores_accuracy = is_classification_loss or (
                            is_binary_logit_loss and _single_logit(outputs))
                        if scores_accuracy and targets is not None:
                            # Shared with EvaluateModel so the two agree on
                            # [N, 1] labels and single-output models.
                            # ``outputs`` is already class-dim-first here,
                            # so a [B, T, V] model scores TOKEN accuracy,
                            # skipping the loss's ignore_index the way the
                            # loss does.
                            batch_correct, batch_total = count_correct(
                                outputs, targets, "TrainingLoop",
                                ignore_index=getattr(
                                    loss_fn, "ignore_index", None))
                            val_correct = val_correct + batch_correct
                            val_total += batch_total

                        throttle.emit(lambda: {
                            "event": EVENT_BATCH,
                            "epoch": epoch + 1,
                            "batch": batch_index + 1,
                            "total_batches": total_val_batches,
                            "loss": round(float(val_running_loss)
                                          / max(val_batch_count, 1), 6),
                            "phase": "val",
                        })

                if stopped_at is not None:
                    # This epoch's TRAINING is already banked in
                    # ``epoch_losses``; only its validation is missing. The
                    # resume point is therefore the next epoch.
                    break

                if parallel is not None:
                    # Each rank validated its own shard: sum them all.
                    (val_running_loss, val_batch_count, val_correct,
                     val_total) = parallel.sums(
                        val_running_loss, val_batch_count, val_correct,
                        val_total)
                avg_val_loss = float(val_running_loss) / max(val_batch_count, 1)
                val_epoch_losses.append(avg_val_loss)
                val_total = int(val_total)
                if val_total > 0:
                    avg_val_accuracy = int(val_correct) / val_total
                    val_epoch_accuracies.append(avg_val_accuracy)

            # ── LR Scheduler step ──
            if lr_scheduler is not None:
                # ReduceLROnPlateau needs a metric
                if hasattr(lr_scheduler, "step"):
                    if plateau_follows_accuracy:
                        # mode="max" (#700). An epoch whose validation
                        # produced no accuracy (an empty val_dataloader, a
                        # multi-label head) has no observation to judge, so
                        # the scheduler is not stepped rather than fed a loss
                        # it would read the wrong way round.
                        if avg_val_accuracy is not None:
                            lr_scheduler.step(avg_val_accuracy)
                        elif not plateau_accuracy_missing_warned:
                            logger.warning(
                                "ReduceLROnPlateau(mode='max') follows "
                                "val_accuracy, but epoch %d produced none; "
                                "the scheduler was not stepped.", epoch + 1)
                            plateau_accuracy_missing_warned = True
                    elif scheduler_is_plateau:
                        # Metric-driven: stays per-epoch in BOTH
                        # scheduler_step modes — there is no per-step metric
                        # for it to react to (#297).
                        metric = avg_val_loss if avg_val_loss is not None else avg_train_loss
                        lr_scheduler.step(metric)
                    elif not scheduler_per_step:
                        lr_scheduler.step()

            # ── Early stopping check ──
            stopped_early = False
            if patience > 0:
                if monitor_is_accuracy:
                    monitor_value = avg_val_accuracy
                else:
                    monitor_value = avg_val_loss if avg_val_loss is not None else avg_train_loss
                # monitor_value can only be None here if monitor_is_accuracy
                # but this SPECIFIC epoch produced no accuracy points (e.g.
                # an empty val_dataloader) despite the run-level gates
                # passing. Loud, like the two run-level fallbacks above:
                # silently spending patience on a comparison that never
                # happened would be the same mistake in a smaller dose.
                if (monitor_is_accuracy and monitor_value is None
                        and not monitor_value_missing_warned):
                    logger.warning(
                        "monitor=val_accuracy but epoch %d produced no "
                        "val_accuracy points (e.g. an empty val_dataloader); "
                        "treating it as no improvement for early stopping.",
                        epoch + 1,
                    )
                    monitor_value_missing_warned = True
                improved = monitor_value is not None and (
                    monitor_value > best_monitor_value if monitor_is_accuracy
                    else monitor_value < best_monitor_value
                )
                if improved:
                    best_monitor_value = monitor_value
                    best_epoch = epoch + 1
                    best_state_dict = {k: v.clone() for k, v in model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    stopped_early = True
                    early_stopping_triggered = True

            logger.info(
                "Epoch %d/%d - Train Loss: %.4f%s%s",
                epoch + 1, epochs, avg_train_loss,
                f" - Val Loss: {avg_val_loss:.4f}" if avg_val_loss is not None else "",
                f" - LR: {current_lr:.6f}" if lr_scheduler else "",
            )

            # #122: the durable series, logged BEFORE the progress frame so
            # the run service knows this node reports its own metrics and
            # stops inferring duplicates from the payload below.
            #
            # Because inference stands down per NODE, this list has to cover
            # everything ``scalar_metrics`` used to mine out of the epoch
            # payload, or a series would silently disappear. That payload
            # yields lr, loss, val_loss and -- when early stopping is on --
            # patience_counter and best_epoch. All of them are here; the one
            # deliberate change is that ``loss`` is now ``train_loss``, which
            # names the same number and lines up with ``val_loss``.
            record_metric("train_loss", avg_train_loss, epoch + 1)
            if avg_val_loss is not None:
                record_metric("val_loss", avg_val_loss, epoch + 1)
            if avg_val_accuracy is not None:
                record_metric("val_accuracy", avg_val_accuracy, epoch + 1)
            record_metric("lr", current_lr, epoch + 1)
            if patience > 0:
                record_metric("patience_counter", patience_counter,
                              epoch + 1)
                record_metric("best_epoch", best_epoch, epoch + 1)

            if progress_callback:
                progress_data = {
                    "event": "epoch",
                    "epoch": epoch + 1,
                    "total_epochs": epochs,
                    "loss": round(avg_train_loss, 6),
                    "losses": [round(loss, 6) for loss in epoch_losses],
                    "lr": current_lr,
                }
                if avg_val_loss is not None:
                    progress_data["val_loss"] = round(avg_val_loss, 6)
                    progress_data["val_losses"] = [
                        round(loss, 6) for loss in val_epoch_losses
                    ]
                if avg_val_accuracy is not None:
                    progress_data["val_accuracy"] = round(avg_val_accuracy, 6)
                if patience > 0:
                    progress_data["patience_counter"] = patience_counter
                    progress_data["best_epoch"] = best_epoch
                if start_epoch > 0:
                    # ``losses`` only covers the epochs THIS call ran, so a
                    # consumer plotting it against absolute epochs needs the
                    # offset. Omitted entirely when there is none, so a normal
                    # run's payload is byte-for-byte what it was before #118.
                    progress_data["start_epoch"] = start_epoch
                progress_callback(progress_data)

            # #203: a periodic checkpoint, taken on a HEALTHY run so the
            # server process itself -- the one failure nothing else in this
            # stack survives -- is no longer a single point of failure for
            # hours of completed epochs. Keyed off the ABSOLUTE epoch
            # number, so a resumed run keeps hitting the same multiples it
            # would have hit uninterrupted, exactly like every other
            # epoch-indexed decision in this loop. Placed AFTER the epoch is
            # fully banked (loss, LR, early-stopping bookkeeping, progress)
            # so the checkpoint's own `epoch`/`losses` line up with what was
            # just reported, and BEFORE the early-stopping/step-budget/
            # should_stop exits below so the run's very last epoch is
            # covered too when it happens to land on a multiple.
            if checkpoint_every and (epoch + 1) % checkpoint_every == 0:
                periodic_path = save_periodic_checkpoint(
                    context, model, optimizer,
                    epoch=epoch + 1,
                    losses=torch.tensor(epoch_losses, dtype=torch.float32),
                    lr_scheduler=lr_scheduler,
                    scaler_state=policy.state_dict(),
                )
                # Cumulative, not per-call: retention cannot reach a
                # still-active run (see the class docstring's "Periodic
                # checkpointing" section), so this total can only grow for
                # as long as the run keeps training -- exactly the cost
                # checkpoint_every's own description warns about.
                if periodic_path is not None:
                    try:
                        periodic_checkpoint_bytes += Path(periodic_path).stat().st_size
                        logger.info(
                            "checkpoint_every: %.1f MB written to periodic "
                            "checkpoints so far this run",
                            periodic_checkpoint_bytes / (1024 * 1024),
                        )
                    except OSError:
                        pass  # already logged by save_periodic_checkpoint itself

            if stopped_early:
                logger.info("Early stopping triggered at epoch %d (best epoch: %d)", epoch + 1, best_epoch)
                break

            # The step budget ends the whole run, not just the epoch it was
            # reached in. Checked here, alongside early stopping, because it
            # is the same kind of event: a configured reason to finish, and
            # a normal completion rather than an interruption.
            if step_budget_reached:
                logger.info(
                    "max_steps=%d reached at epoch %d; stopping",
                    max_steps, epoch + 1)
                break

            # #122: a stop that arrives between epochs. Checked AFTER early
            # stopping so a run that finished on its own terms is reported as
            # finished, not interrupted.
            if should_stop():
                stopped_at = {"phase": "epoch", "batch": 0}
                break

        # Restore best model if early stopping was used and found a best.
        # NOT on an interruption: the point of stopping is to resume, and
        # resuming means continuing from where training actually is, not
        # rewinding the weights to an earlier epoch behind the user's back.
        if best_state_dict is not None and stopped_at is None:
            model.load_state_dict(best_state_dict)
            logger.info("Restored best model from epoch %d", best_epoch)

        losses_tensor = torch.tensor(epoch_losses, dtype=torch.float32)
        val_losses_tensor = torch.tensor(val_epoch_losses, dtype=torch.float32) if val_epoch_losses else torch.tensor([], dtype=torch.float32)

        # Complete epochs, which is exactly what CheckpointLoader.epoch has
        # to hand back to start_epoch. A mid-epoch stop does not count the
        # partial epoch (its weight updates are in the model, its loss
        # average is not), so the resumed run re-runs it from batch 0.
        completed_epochs = start_epoch + len(epoch_losses)

        checkpoint_path: str | None = None
        if stopped_at is not None:
            # The epoch the stop landed IN, 1-based. Only the ``train`` phase
            # stops inside an epoch that has not been counted yet; ``val`` and
            # ``epoch`` both stop after one was banked.
            stopped_in_epoch = completed_epochs + (
                1 if stopped_at["phase"] == "train" else 0)
            logger.info(
                "Training interrupted during %s of epoch %d/%d at batch %d",
                stopped_at["phase"], stopped_in_epoch, epochs,
                stopped_at["batch"],
            )
            checkpoint_path = save_interrupt_checkpoint(
                context, model, optimizer,
                epoch=completed_epochs, batch=stopped_at["batch"],
                losses=losses_tensor, lr_scheduler=lr_scheduler,
                scaler_state=policy.state_dict(),
            )

        # Epoch numbers are absolute; counts are for this call only.
        # ``best_epoch`` keeps its pre-#118 value when start_epoch is 0.
        metrics = {
            "final_train_loss": epoch_losses[-1] if epoch_losses else 0.0,
            "final_val_loss": val_epoch_losses[-1] if val_epoch_losses else None,
            "final_val_accuracy": val_epoch_accuracies[-1] if val_epoch_accuracies else None,
            "best_epoch": best_epoch if patience > 0 else completed_epochs,
            "total_epochs_run": len(epoch_losses),
            "start_epoch": start_epoch,
            "last_epoch": completed_epochs,
            # #202 review: was `best_state_dict is not None and
            # patience_counter >= patience`, an indirect proxy that
            # silently read False whenever best_state_dict never got set
            # -- which the monitor=val_accuracy degenerate path (an empty
            # val_dataloader; see early_stopping_triggered's own comment)
            # made newly possible even though the loop DID exit early.
            # early_stopping_triggered is set at the exact point the break
            # actually happens, so it cannot drift from what the loop did.
            "stopped_early": early_stopping_triggered,
            "lr_history": lr_history,
            "interrupted": stopped_at is not None,
            # How much training actually happened, and whether the budget is
            # why it ended. ``total_steps`` is reported unconditionally
            # because "how many optimizer steps was that?" is the question
            # ``max_steps`` makes people ask. It counts OPTIMIZER steps;
            # ``total_batches`` counts the forward passes that fed them, and
            # the two differ exactly when accumulation or an fp16 skip is in
            # play.
            "total_steps": optimizer_steps,
            "total_batches": global_batch,
            "stopped_at_max_steps": step_budget_reached,
            "accumulate_steps": accumulate_steps,
            "precision": policy.precision,
        }
        if policy.fell_back:
            metrics["precision_requested"] = policy.requested
        metrics.update(strategy_facts)
        if patience > 0:
            # Only meaningful when early stopping actually ran -- with
            # patience=0, monitor is not consulted at all, so reporting it
            # would imply a comparison that never happened.
            metrics["monitor"] = "val_accuracy" if monitor_is_accuracy else "val_loss"
            if monitor_fallback_reason is not None:
                metrics["monitor_requested"] = monitor
        # ``tensorboard_logdir`` is added by ``execute`` after the writer is
        # closed and registered, which happens in a ``finally`` outside this
        # method so a run that raises still gets its artifact row.
        if policy.uses_scaler:
            # Zero is a meaningful reading here ("the loss scale never
            # overflowed"), so it is reported whenever there was a scaler
            # to do the skipping rather than only when it did.
            metrics["skipped_steps"] = policy.skipped_steps
        if stopped_at is not None:
            metrics["interrupt_checkpoint"] = checkpoint_path

        result: dict[str, Any] = {
            "model": model,
            # #148: the optimizer _prepare_optimizer settled on, which is NOT
            # always the one on the input port -- the ``rebuilt`` branch
            # constructs a fresh one and the input object never trains. Until
            # this port existed, CheckpointSaver could only be fed from the
            # Optimizer node, so the save was correct only because the other
            # two branches mutate that object in place AND because the
            # train.model -> save.model edge happened to order the two nodes.
            # Returned on every path, interrupted runs included: an interrupt
            # checkpoint is exactly when the optimizer state matters.
            "optimizer": optimizer,
            "losses": losses_tensor,
            "val_losses": val_losses_tensor,
            "metrics": metrics,
            "epoch": completed_epochs,
            # None on every fp32 and bf16 run, which is what CheckpointSaver
            # expects to see for "there is no loss scale to store".
            "grad_norms": (
                torch.stack([n.float().cpu() for n in step_grad_norms])
                if step_grad_norms else torch.zeros(0)),
            "grad_scaler_state": policy.state_dict(),
        }
        # The canvas half of #205/#244 and of #149. ``__log__`` is the only
        # result key the Log tab renders, and dunder-prefixed keys are
        # filtered out of recorded outputs and port summaries, so this adds
        # log lines and nothing else. Set unconditionally of how the run
        # ended -- an interrupted run's schedule was just as wrong. Both
        # notes can fire in one run (a resumed run whose schedule could not
        # be repositioned AND whose length disagrees with epochs), so they
        # are stacked rather than one overwriting the other.
        combined_note = join_notes(resume_note, schedule_note, strategy_note,
                                   loss_watch.note)
        if combined_note is not None:
            result["__log__"] = combined_note
        if loss_watch.hint is not None:
            # Read by core.output_entries onto the Log line's text entry.
            result["__log_hint__"] = loss_watch.hint
        if stopped_at is not None:
            result.update(interrupted_result(
                epoch=completed_epochs, batch=stopped_at["batch"],
                checkpoint_path=checkpoint_path, phase=stopped_at["phase"],
            ))
        return result
