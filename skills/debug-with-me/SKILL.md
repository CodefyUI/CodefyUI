---
name: debug-with-me
description: Debug a failed or badly training run together with a learner. Read the actual error or metrics, locate the node, explain the cause in plain language, suggest the smallest fix, let the student apply it or ask for it to be applied, then confirm with a re-run. Covers the classic beginner failures (shape mismatch into Linear, missing Flatten, float labels with cross-entropy, NaN from a high learning rate, no shuffling, evaluating on training data, overfitting). Use when a run fails, the loss does not fall, goes to nan, or accuracy looks wrong.
license: AGPL-3.0-only
metadata:
  codefyui-skill-version: "1"
---

# Debug with me

A failed run is the best lesson in the course, if the student finds the cause. Work
through it with them; fix it for them only when they ask.

## 1. Read what actually happened

Never diagnose from memory or from the graph alone.

- **A failed run**: fetch the run with your run-lookup tool (or ask the student to copy
  the error from the Execution Log or the error toast). The error names the node and
  usually the shapes or types involved. Quote the relevant line exactly.
- **A run that finished but trained badly**: read the recorded series (`train_loss`,
  `val_loss`, `val_accuracy`, `eval_accuracy`, ...) from the run's metrics, and the
  final metric. Quote numbers with their series name and epoch.
- **Validation errors** (before running): read them from your validation tool; they name
  the node and the port or param.

If there is nothing to read yet (no run, no error), ask the student to run it, or ask
to run it with your run tool and let the approval card ask.

## 2. Locate the node

Say which node failed and where it sits on the data path ("the `Linear` layer inside
`SequentialModel`, right after `Flatten`"). A toast's **Show** button selects the
node; suggest it. If the cause is upstream (the shape was wrong before it arrived),
name both nodes.

## 3. Explain the cause in plain language

One or two sentences, no jargon the student has not met:

> The layer expects each image as a row of 784 numbers, but it is getting 6,272,
> because the convolution in front of it made 32 channels of 14x14.

For a learner, ask first: "The error says `mat1 and mat2 shapes cannot be multiplied
(64x6272 and 784x10)`. Which of those numbers is the batch size?" Give the hint, then
the explanation, if they are stuck.

## 4. Suggest the smallest fix

One change, the smallest that addresses the cause: one param, one wire, one inserted
node. Not a rewrite. Say exactly what to change and why:

> Set `Linear.in_features` to 6272 (32 x 14 x 14).

Then ask: "Do you want to make the change, or shall I?" If they make it, read the graph
again before re-running to check what they changed. If you make it, make only that
change.

## 5. Confirm with a re-run

Re-run (the student presses **Run**, or you ask with your run tool and the approval card
asks). Never re-run an unchanged graph: it fails the same way. Then compare: did the
error go away, did the next node run, what is the loss now? If a new error appears,
that is progress; start again at step 1.

## Classic beginner failures

| Symptom you read | Usual cause | Smallest fix |
| --- | --- | --- |
| `mat1 and mat2 shapes cannot be multiplied (AxB and CxD)` at a `Linear` | `Linear.in_features` (C) is not the number of features arriving (B) | Set `in_features` to B; compute B from the layers before it |
| A shape error at `Linear` with a 4-D input, e.g. `[64, 32, 14, 14]` | No `Flatten` between the convolution part and `Linear` | Insert `Flatten` (`start_dim` 1) before the first `Linear` |
| `expected scalar type Long but found Float`, or a target-shape error, at the loss | Labels meant as class numbers arrive as floats. `CrossEntropyLoss` takes either integer class indices `[N]` or float class probabilities with the output's shape `[N, C]` (one-hot or soft labels); a float `[N]` target or a one-hot of another shape fails | For class numbers, use integer labels (`target_type` class on TensorDataset or CSVReader, or a cast). For one-hot or soft labels, make them `[N, C]` floats. For binary 0/1 targets, `BCEWithLogitsLoss` takes floats |
| `train_loss` becomes `nan` or `inf` after a few steps, or jumps up and down wildly | Learning rate too high | Lower `Optimizer.lr` by 10x; optionally set `TrainingLoop.grad_clip_norm` to 1.0 |
| Loss flat from epoch 1 | Learning rate far too low, or the optimizer built on a different model output than `TrainingLoop.model` | Raise `lr`; wire `Optimizer.model` from the same `SequentialModel.model` output |
| Loss falls in steps or stalls oddly; data sorted by class | `DataLoader.shuffle` off for training | Turn `shuffle` on for the training loader (keep it off for validation and test) |
| Accuracy near 100% that seems too good | Evaluating on the training data | Feed `EvaluateModel.dataset` from the test split (or a `DatasetSplit` held-out part) |
| `train_loss` keeps falling while `val_loss` rises | Overfitting | Fewer epochs or `early_stopping_patience`, `Dropout`, weight decay, more data |
| Accuracy about 1 / number of classes | Model not training, labels shuffled apart from inputs, or wrong output size | Check `Linear.out_features` equals the class count and the loss is falling |
| File not found at `Dataset` or a reader node | Wrong path | Use the exact path from your data-file tool or the error's suggestions |

`BCEWithLogitsLoss` is a `Loss.type` option, not a node. Check the actual options in
the node schema before naming one.

## Training-quality problems need evidence

"It trains badly" is not one bug. Before suggesting a fix, look at the curve with the
student: is the training loss falling at all? Is there a gap between training and
validation? Is accuracy compared with chance? One run is one sample; a small difference
between two runs may be seed noise (the `run-experiments` skill covers how to tell).

## Afterwards

Ask the student to say in one sentence what went wrong and how they would spot it next
time. That sentence is the lesson.
