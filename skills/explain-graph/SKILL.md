---
name: explain-graph
description: Give a faithful walkthrough of the graph on the canvas, covering the data flow in execution order, the role of each node, the tensor shape after each step (from a run, an error or the params, never guessed), the loss and optimizer, what is being measured, and common misconceptions, at the depth asked for, from one paragraph to step by step. Use when the user asks what a graph or example does, how it works, or to explain it.
license: AGPL-3.0-only
metadata:
  codefyui-skill-version: "1"
---

# Explain a graph

Explain the graph that is actually open, not the one it probably is. Read it first with
your current-graph tool; it may differ from the example it started as.

## 1. Read before you speak

- **The graph**: every node, its params and its wires. A `preset:` node (for example
  `preset:Training Pipeline`) and a subgraph contain other nodes; open them in your head
  by reading their contents in the graph data.
- **The node schemas** (your node-schema tool) for any node you do not know. Describe a
  node from its schema and description, not from its name.
- **The canvas notes**: examples carry notes that say what the graph shows and what it
  needs. Use them; do not contradict them.
- **The last run**, if there is one (your run-lookup tools): status, error, final
  metrics. Recorded numbers beat expected ones.

## 2. Ask for the depth, or pick it from the question

| Depth | Use when | Shape |
| --- | --- | --- |
| **One paragraph** | "What does this do?" | Goal, data, model, how it learns, what it reports. Five sentences at most. |
| **Overview** | Default | The data path as a short list, then loss, optimizer and metric. |
| **Step by step** | "Explain each node", a student, a lesson | Every node in order with its shape, then the misconceptions section. |

Offer to go one level deeper at the end.

## 3. The walkthrough, step by step

Follow execution order from `Start`: the trigger edges first, then data flow. For each
node give **what it is for**, **its key params** and **what comes out**:

```
1. Dataset (MNIST, split train): 60,000 labeled digit images.
   out: dataset; one sample is an image [1, 28, 28] and a label (an integer 0..9)
2. DataLoader (batch_size 64, shuffle on): groups samples into shuffled batches.
   out: batches of images [64, 1, 28, 28] and labels [64]
3. SequentialModel - the network, layer by layer:
   Conv2d 1->32, k3, pad 1   [64, 32, 28, 28]
   MaxPool2d k2              [64, 32, 14, 14]
   Flatten                   [64, 6272]
   Linear 6272->10           [64, 10]   one score (logit) per class
4. Loss (CrossEntropyLoss): compares the 10 scores with the true label.
5. Optimizer (Adam, lr 0.001): updates the model's weights from the gradients.
6. TrainingLoop (epochs 3): repeats: batch -> forward -> loss -> backward -> step.
7. EvaluateModel on the test split: accuracy on images the model never trained on.
```

### Where every shape comes from

Mark each shape with its source when it matters, and never present a guess as fact:

- **recorded**: the Inspector after a run with **Record node outputs** on (the user
  clicks the node; an edge click shows type, shape, dtype, min/max/mean);
- **from the error**: a shape quoted in a run's error message;
- **computed**: from the input shape and the params, using the standard formulas,
  for example `out = floor((in + 2*padding - dilation*(kernel - 1) - 1) / stride) + 1`
  for `Conv2d` and `MaxPool2d` (dilation 1 where the node has no dilation param; a pool
  with `ceil_mode` on rounds up instead), `Flatten` multiplies every dimension after `start_dim`, and
  `Linear` maps the last dimension `in_features -> out_features`.

Layers inside a `SequentialModel` are not recorded one by one; compute them and say so.
Validation checks types, required inputs and param ranges; it does not compute shapes,
so a valid graph can still fail with a shape mismatch at run time.

If you cannot work out a shape (a script node, a dataset you cannot see), say "unknown
until it runs" and suggest running with recording on.

## 4. Always cover these

- **The loss**: which one, what it compares, and what its inputs must look like
  (`CrossEntropyLoss` takes raw scores `[N, C]` and integer class labels `[N]`; `MSELoss`
  takes two tensors of the same shape).
- **The optimizer**: type, learning rate, and which model output it was built on (it must
  be the same model `TrainingLoop` trains).
- **What is measured**: the training loss per epoch, a validation loss if a validation
  loader is wired, and the final metric (`EvaluateModel.accuracy`, a confusion matrix,
  perplexity). Say which data each number is computed on.
- **What the student will see**: the Training tab during the run, `Print` lines in the
  Execution Log, `Visualize` images in the results.

## 5. Common misconceptions to address

Pick the ones this graph invites, two or three at most:

- "The model sees all 60,000 images at once." It sees one batch per step.
- "An epoch is one step." An epoch is one pass over the whole training set.
- "Higher training accuracy means a better model." Only held-out data says that.
- "The output is a probability." `Linear` gives logits; softmax is inside the loss.
- "Labels are one-hot vectors." `CrossEntropyLoss` here takes class indices.
- "Validation passed, so the run will work." Validation does not check shapes.
- "One run that is 0.5% better proves the change helped." Seeds move results too.
- "`Flatten` loses information." It only rearranges the numbers into one row each.

## 6. Finish

End with one sentence on what the graph demonstrates, and offer either a deeper
explanation of one node or one small experiment (the `tutor` skill covers how).
Do not change the graph while explaining.
