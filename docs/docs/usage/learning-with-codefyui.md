---
sidebar_position: 0.5
title: Learning with CodefyUI
description: A first hour for students - install, take the tour, build a first graph, train a first model, read an error, ask the Copilot to teach rather than do, and which examples to open next.
---

# Learning with CodefyUI

This page is for students. In about an hour you go from nothing installed to a trained
digit classifier you understand, and you learn how to get help that makes you better at
this instead of doing it for you.

**After this hour you can:**

- build and run a graph, and say what every node does to the tensor;
- train a model, read its loss curve and its test accuracy;
- read an error, find the node it names, and fix it;
- use the Copilot as a tutor that asks you questions instead of editing for you.

**You need:** a laptop (Windows, macOS or Linux; no GPU needed), and a little Python
helps but is not required. Allow 60 to 75 minutes.

## Install and start

If your teacher gave you a web address for a shared CodefyUI, open it and skip to
[The first hour](#the-first-hour). Otherwise install it once:

```bash
# macOS / Linux
curl -fsSL https://raw.githubusercontent.com/CodefyUI/CodefyUI/main/install.sh | bash
```

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/CodefyUI/CodefyUI/main/install.ps1 | iex"
```

Then start the server and open [http://localhost:8000](http://localhost:8000):

```bash
cdui start
```

`cdui start` keeps running in the background; `cdui status` shows it and `cdui stop`
stops it. [Installation](/getting-started/installation) has the details and what to do
when something goes wrong.

## The first hour

### 1. Take the tour (5 minutes)

Open the toolbar's **Settings** popover and press **Start** next to **Getting started
guide**. It shows the main areas one at a time: the **Nodes** palette, the side panels,
the canvas, the node panel, **Run**, the device, **Templates**, the results and
**Settings**. Move with **Next** or the arrow keys.

:::tip Checkpoint
You can say where you would find a ready-made example (**Templates**) and where the
output of a run appears (the results panel at the bottom).
:::

### 2. Build your first graph (15 minutes)

Follow [Your First Graph](./first-graph). You will wire
`TensorInput -> Reshape -> Softmax -> Print`, add a `Start` node, run it, and click
each node to see the tensor in the [Teaching Inspector](./teaching-inspector).

While you do it, write down the shape after every node. Then click each node and check
your guess against the **shape** the Inspector shows. The habit of predicting a shape and
then checking it is most of what the rest of the course needs.

:::tip Checkpoint
You can explain why `Reshape`'s `shape` has to be `1,16` here, and what `Softmax` did to
the 16 numbers (they became positive and add up to 1).
:::

### 3. Train your first model (20 minutes)

1. Press **Templates** on the toolbar to open the **Template Gallery**, choose
   **Quick start**, then **Train CNN on MNIST**, and **Open in new tab**.
2. Read the notes on the canvas. They say what the graph does and what to look at after
   the run.
3. Press **Run**. MNIST ships with CodefyUI, so nothing is downloaded. The model trains
   for 5 epochs, which takes a few minutes on a laptop CPU; for a quicker first try open
   the **Training Pipeline** card and set the training loop's `epochs` to 1 first.
4. While it runs, open the **Training** tab of the results panel: the epoch, the loss
   and the loss curve update live.
5. When it finishes, read the **Execution Log**: the **Test accuracy** line (the note
   says to expect about 99%) and the predicted digits, which should match nearly all of
   the 16 images shown (at 99% accuracy, one miss in 16 is not unusual).

Now ask yourself, before you look anything up:

- Why is the accuracy measured on a second `Dataset` with `split` set to `test`?
- What would happen to the loss curve with a learning rate 100 times larger?

You will test the second one with the Copilot below.

:::tip Checkpoint
You can point at the node that defines the network (`SequentialModel`), the one that
says how wrong it is (the loss), the one that changes the weights (the optimizer) and
the one that measures it on unseen data (`EvaluateModel`).
:::

### 4. Read an error (10 minutes)

Errors are normal and they are information. Make one on purpose:

1. Go back to your first graph and set `Reshape`'s `shape` back to `-1,784`.
2. Press **Run**. The run stops at `Reshape`: an error toast names the node by its title,
   and its **Show** button selects the node and brings it into view.
3. Read the error in full in the **Execution Log**. It says which node failed and why;
   here, 16 values cannot be arranged into rows of 784.
4. Fix the param, run again, and check that the error is gone.

Three questions to ask of any error:

1. **Which node** does it name? Start there, but the cause can be one node earlier
   (a shape is often wrong before it arrives).
2. **What did it expect, and what did it get?** Shape errors print both shapes; the
   difference is your clue.
3. **What is the smallest change** that would make them agree?

**Plain-language hints.** For the common beginner errors, the **Execution Log** adds
two short paragraphs under the raw error, **What this means** and **What to try**, with
the real numbers filled in; the node card's error tooltip shows the same text. For the
Reshape error above, the log reads:

> **What this means:** The tensor holds 16 numbers in total, and the shape [-1, 784]
> needs a different total, so the numbers cannot be rearranged into it.
>
> **What to try:** Pick a shape whose sizes multiply to 16. Writing -1 for one size lets
> PyTorch work it out, for example (batch, -1).

The raw error stays above the hint, so you can still search for it. An error CodefyUI
does not recognise gets no hint rather than a guess; then the three questions are all
you need.

### 5. Ask the Copilot to teach, not do {/* #ask-the-copilot-to-teach-not-do */}

The Copilot is an AI agent plugin. Install it from the **Plugin Center** (toolbar
**Settings**, then **Open Plugin Center**, find **Copilot — General Agent**, **Install**)
or with `cdui plugin install graph-copilot`, then open it from its toolbar toggle and
choose a provider and model in its **Settings**. Your teacher may have set this up
already, possibly with a local model; see [Graph Copilot](/advanced/graph-copilot).

By default the Copilot builds things for you. To learn, ask it to teach you instead.
CodefyUI ships three teaching skills the Copilot follows:

| Skill | What it does | Try |
| --- | --- | --- |
| `tutor` | Asks what you know, explains the graph through the tensor, gives a hint before the answer, suggests one experiment at a time, and does not edit the graph unless you ask | "I am learning. Teach me how this graph works, and do not change it." |
| `explain-graph` | Walks through the open graph node by node with the shape after each step, the loss, the optimizer and what is measured, at the depth you ask for | "Explain this graph step by step." or "Explain it in one paragraph." |
| `debug-with-me` | Reads the real error or metrics, points to the node, explains the cause, suggests the smallest fix, and lets you apply it | "My run failed. Help me find out why, but let me fix it." |

To pick a skill yourself, type `/` in the message box and choose it from the list; it is
sent with your next message. Switch the panel to **Ask** mode when you want to be sure
it cannot change anything: in **Ask** mode it is not offered the tools that edit,
save or run.

A good first conversation, on the MNIST graph from step 3:

1. "I am a beginner. Teach me what happens to one batch of images in this graph."
2. Answer its questions. When you are stuck, ask for a hint, not the answer.
3. "I want to see what a learning rate that is too high does. Let me predict first."
4. Change `lr` yourself, predict the curve, run it, and ask it to compare the two runs.

The Copilot reads real run results; if it ever quotes a number, ask which run it came
from. It never needs your password or API key in the chat.

:::tip Checkpoint
You have changed one param, predicted what would happen, run it, and explained the
difference to the Copilot in your own words.
:::

## Learning paths

A **learning path** is a short course built on the examples: lessons in teaching order,
each with what you will learn, experiments to try and questions to check yourself.
CodefyUI ships four, from **First steps** (tensors, one backward pass, a KNN, the MNIST
CNN) to **How models are trained and evaluated**.

1. Open them with **Learn step by step**, on the welcome screen or on an empty canvas,
   or with the **Learn** toggle at the top of the **Template Gallery**.
2. Pick a path on the left and a lesson in the middle. The preview shows **What you will
   learn**, **Try this** (boxes you tick as you go) and **Check yourself** (questions with
   **Show answer**).
3. Press **Open lesson in new tab**. The lesson's example opens in a new tab, and the
   lesson card stays at the top of the sidebar's **Templates** tab, beside the canvas,
   with **Mark as done** and **Next lesson**.

For example, the first lesson, *Tensors are shaped numbers*, opens **Tensor ops tour** and
asks you to change the first Reshape to `6,4` and work out which later nodes still run.
Each path shows your progress, such as "2 of 5", and opens on the first lesson you have
not done. Progress is kept in this browser only: another browser or computer starts
again from the beginning.

## Which examples to open next

All of these are in the **Template Gallery** and run offline on a CPU in seconds to a
few minutes:

| Next | Example | What you learn |
| --- | --- | --- |
| Look at data first | **Inspect a dataset first** | Counts, samples and pixel statistics before you train |
| Tensors | **Tensor ops tour** | What the reshaping nodes do to a shape |
| Gradients | **One backward pass** | Gradients you can check by hand, with **Capture gradients** on |
| Honest evaluation | **Split and check for leaks** | Train, validation and test splits, and why they must not overlap |
| Overfitting | **Early stopping, keep the best** and **Dropout narrows the overfit gap** | Reading the gap between training and validation loss |
| Learning rate | **Find a learning rate** and **BatchNorm tames a high LR** | Why the learning rate matters most |
| Comparing fairly | **Five seeds, mean and spread** | Why one run is not enough to claim an improvement |
| Classical ML | **Classify Iris with sklearn KNN** and **Six classifiers on two moons** | Models that are not neural networks |

The full list is in the [Examples Gallery](./examples-gallery). If your course uses the
teaching packs (`edu`, `foundations`, `deep`, `rl`, `stats`), their examples appear
under **Courses** once your teacher or you install them.

## Where to go from here

- [Canvas Basics](./canvas-basics) and [Running Graphs](./running-graphs) for the
  editor in depth.
- [Teaching Inspector](./teaching-inspector) for gradients and step-by-step traces.
- [Node Reference](./node-reference) for every node's ports and params.
- [Agent Skills](/advanced/skills) for how the Copilot's skills work.
