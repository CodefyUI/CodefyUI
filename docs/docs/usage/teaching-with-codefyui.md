---
sidebar_position: 0.6
title: Teaching with CodefyUI
description: Running a class with CodefyUI - one shared instance or one install per student, the teaching plugins, handing out graphs and projects through git, a custom node for a lab, the Copilot on a local model, and a 90-minute lab plan.
---

# Teaching with CodefyUI

This page is for teachers and teaching assistants. It covers the decisions you make once
per course (how students reach CodefyUI, which packs to install, whether to use the
Copilot and with which model) and gives a lab plan you can run as is. Students have
their own page: [Learning with CodefyUI](./learning-with-codefyui).

## One shared instance or one install per student

| | One install per student | One shared instance |
| --- | --- | --- |
| Setup | Each student runs the installer and `cdui start` | You start one server on a machine the class can reach |
| Isolation | Complete: own graphs, runs, projects, plugins | None: everyone shares graphs, runs, plugins and credentials |
| Compute | Each laptop's CPU (or GPU) | One machine runs everyone's training |
| Credentials | Each student's own | Whatever the server holds is used by everyone |
| Network | None needed after install | A trusted network; plain HTTP |
| Best for | Courses, homework, anything graded | A short demo or workshop with prepared material |

**Prefer one install per student.** CodefyUI has no user accounts. On a shared instance,
every student can open, change and delete every graph and run, and any credential the
server holds is everyone's: [Shared Instances](./shared-instances) lists them (a ChatGPT
sign-in, LLM keys in `.env`, Kaggle, Hugging Face, git).

### One install per student

Hand out the install line from [Installation](/getting-started/installation) and ask
students to run it before the first lab; the first install downloads PyTorch, which is
the slow part. Check in the first minutes of the lab that `cdui start` works and
[http://localhost:8000](http://localhost:8000) opens.

Install the packs your course needs in the same step, for example:

```bash
cdui plugin install edu foundations stats
```

### One shared instance

Serve the editor on the network ([Publish, Serving on your LAN](./publish#6-serving-on-your-lan)):

```bash
cdui start --host 0.0.0.0 --port 8000
```

Before you do, know what it exposes: anyone who can reach the port controls the
instance, over plain HTTP. Use only a trusted network, and give the server no
credentials you would not share with the whole room. For real sign-in and TLS, bind
loopback and put a reverse proxy in front instead ([Deployment](./deployment)).

On a network bind, installing and removing plugins is refused in every browser, the
server's own included. Install what the course needs first, from the server machine with
`cdui plugin install ...`, or start the server with `CODEFYUI_ALLOW_REMOTE_PLUGIN_INSTALL=1`
if you accept that anyone in the room can install code ([Plugin Center, Installing over
the network](./plugin-center#installing-over-the-network)).

## The teaching plugins

Install them from the **Plugin Center** (toolbar **Settings**, then **Open Plugin
Center**) or with `cdui plugin install <id>`. The first six ship inside CodefyUI; the
others are official plugins fetched from their own repositories.

| Id | What it is for |
| --- | --- |
| `edu` | Hands-on nodes for the textbook's I-series labs: filtering table rows, a sliding window (convolution by hand), sentence embeddings, switchable classifiers (KNN, linear, logistic, SVM, tree, random forest) and stackable MLP blocks with a training node |
| `foundations` | Data representation and classical ML, step by step: column statistics, token embeddings, KNN, linear and logistic regression, a feed-forward network; each step recorded in verbose mode |
| `deep` | Vision and sequence models with every tensor transform visible: a residual block, patchify, self-, cross- and multi-head attention |
| `rl` | Reinforcement learning: a policy-gradient node that exposes softmax, gather, baseline and loss |
| `stats` | Descriptive statistics as single nodes: describe, group-by, histogram, percentiles, correlation, a confusion matrix, and table and chart views |
| `eval` | Evaluation pipelines: JSONL datasets, prompt templates, Hugging Face models, batch inference and the usual metrics (exact match, F1, top-k, BLEU, ROUGE-L), plus run-to-run comparison. Installs `transformers` |
| `graph-copilot` | **Copilot — General Agent**: the AI agent in the editor. With the teaching skills below it tutors instead of doing the work. Needs an LLM provider |
| `self-learning` | Turns a free-form ML problem into a step-by-step lesson: an LLM builds and runs a graph, then the plugin writes a Traditional Chinese Markdown lesson with screenshots, a printable page and a starter exercise. Needs an LLM provider |
| `official-template` | The starter for writing your own plugin: example nodes, a preset, an example graph, tests and a tool panel |

The nodes of a built-in pack are named after the pack in the palette, such as
`edu:FilterRows` or `foundations:Edu-KNN`, so students can search the palette for the
pack id. The packs' examples appear in the Template Gallery under **Courses**.

## Learning paths

### Use the built-in paths in a class

The Template Gallery's **Learn** view (also **Learn step by step** on the welcome screen
and the empty canvas) holds four paths with 20 lessons over the built-in examples:
**First steps**, **Neural networks from the ground up**, **Sequences and attention** and
**How models are trained and evaluated**. Every lesson runs offline on a CPU with the
bundled data. A lesson shows **What you will learn**, **Try this** and **Check yourself**;
**Open lesson in new tab** opens its example with the lesson card at the top of the
sidebar's **Templates** tab.

- Use a path as homework between labs: "finish lessons 1 to 3 of **First steps**".
- Use one lesson as the first ten minutes of a lab: everyone opens it, does **Try this**
  and you discuss **Check yourself** together.
- Progress ("2 of 5", **Done**) is kept in each student's browser only. It is not sent to
  you or the server, so it is not a record of who did what; ask for a hand-in instead.

### Write your own path

The paths live in one file in the CodefyUI install, `examples/learning_paths.json`. To
add your own, add a path to its `paths` list. A minimal path with one lesson:

```json
{
  "version": 1,
  "paths": [
    {
      "id": "week-1",
      "level": "beginner",
      "title":   {"en": "Week 1: tensors", "zh-TW": "第一週：張量"},
      "summary": {"en": "Shapes before models.", "zh-TW": "先懂形狀，再談模型。"},
      "lessons": [
        {
          "id": "week-1-reshape",
          "example": "Others/Tensor-Ops-Tour",
          "title": {"en": "Reshape keeps the numbers", "zh-TW": "Reshape 不改變數字"},
          "objectives": [
            {"en": "Reshape 24 numbers into a 4 x 6 grid.", "zh-TW": "把 24 個數字重塑成 4 x 6 的方格。"},
            {"en": "Read each result's shape in the log.", "zh-TW": "在紀錄中讀出每個結果的形狀。"}
          ],
          "try": [
            {"en": "Change the first Reshape to 6,4 and run again.", "zh-TW": "把第一個 Reshape 改成 6,4 再執行一次。"},
            {"en": "Set Split chunks to 4. How many rows per piece?", "zh-TW": "把 Split 的 chunks 設成 4。每一塊有幾列？"}
          ],
          "check": [
            {"q": {"en": "Does reshaping 4 x 6 to 1 x 1 x 4 x 6 change any value?", "zh-TW": "把 4 x 6 重塑成 1 x 1 x 4 x 6 會改變任何數值嗎？"},
             "a": {"en": "No; only how the same 24 numbers are indexed.", "zh-TW": "不會；只改變同樣 24 個數字的索引方式。"}}
          ]
        }
      ]
    }
  ]
}
```

The rules:

- **Every lesson points at an existing built-in example.** `example` is the example's
  folder under `examples/` (the one holding `graph.json`), relative, with no `..`, no
  leading slash and no backslash. A lesson whose example does not exist is dropped, and a
  path left with no lessons is dropped too. Plugin examples cannot be used yet.
- `id`s use lower-case letters, digits and hyphens. A lesson `id` must be unique across
  all paths, because progress is stored under it.
- `level` is `beginner`, `intermediate` or `advanced`. A path has 1 to 12 lessons; a
  lesson has 2 or 3 `objectives`, 2 or 3 `try` items and 1 or 2 `check` questions.
- Every text has both `en` and `zh-TW`, non-blank, at most 600 characters. Unknown keys
  are refused.
- The optional `requires` list (`"download"`, `"gpu"`, `"plugin:<id>"`) shows a chip on
  the lesson, such as "Downloads data on first run".
- **The file is validated every time the Learn view loads it.** A file that breaks any
  rule gives an **empty list** ("No learning paths are available.") and a warning in the
  server log, `learning paths file failed validation (...)`, naming the problem. Check the
  Learn view after every edit; a developer checkout can also run
  `backend/tests/test_learning_paths.py`.

The file is part of the install, so `cdui update` can replace it. Keep your copy in the
course repository and copy it back after an update.

## Hand out a graph or a project through git

**A single graph.** Open it, then **Export** -> **Export as JSON** on the toolbar. Students
load the file with **Import...** at the foot of the sidebar's **Graphs** tab; it opens in
a new tab and replaces nothing. Good for a one-off exercise.

**A whole lab as a project** (graphs, data, custom nodes, instructions). A
[project directory](./project-directories) is a git repository, so you hand it out like
any repository:

1. Create it: **New project…** in the project chip's menu (at the left of the toolbar),
   or `cdui project init my-lab`.
2. Put the starter graphs in `graphs/`, small data files in `assets/data/`, any lab nodes
   in `mods/nodes/` (see below), and an `AGENTS.md` (see
   [Steer the Copilot for your class](#steer-the-copilot-for-your-class)).
3. If the lab needs plugins, record their exact versions with `cdui project freeze my-lab`.
4. Commit and push it to your course's git host.
5. Students open the project chip's menu, choose **Clone from a git URL…** (https
   only) and paste the address. The project opens with its graphs. A student who needs
   the pinned plugins runs `cdui project restore <folder>`.
6. Students commit their work in **Source Control** and push it to their own fork or
   branch, which is also how they hand it in.

`cdui project validate <folder>` checks every graph in a project, which is useful in a
grading script or in CI on the hand-in repository.

## Write a custom node for a lab

When a lab needs a node CodefyUI does not have (a dataset of your own, a step you want
students to see in isolation), put it in the lab project's `mods/nodes/` as a Python file
with a `BaseNode` subclass. It appears in the palette as `project:<NODE_NAME>`.

- See [Project mods](./project-directories#project-mods) for the file layout, and
  [Creating Custom Nodes](/advanced/custom-nodes) for the node API.
- Nothing in `mods/` runs until each student agrees: opening or cloning the project
  shows a trust prompt listing every file. Tell students to expect it and to read it;
  it is a good moment to talk about running other people's code.
- After you change a node, **Reload Nodes** (on the toolbar, or in the **File** menu on
  a narrow window) loads the new version.
- The Copilot's built-in `author-project-node` skill can draft such a node for you.
- For nodes you reuse across courses, a plugin is the better home: start from the
  `official-template` plugin.

## The Copilot with a local model

The Copilot's requests go from the browser to the CodefyUI server and from there to
the endpoint you configure. With that endpoint on a machine in the room, the Copilot
sends no student text, graph or result out of the room.

1. Install [Ollama](https://ollama.com) (or LM Studio, or vLLM) and pull a model that
   supports tool calling, for example `ollama pull qwen3`. The Copilot works by calling
   tools; a model without tool calling cannot edit or read the graph.
2. Install the Copilot: `cdui plugin install graph-copilot`.
3. Open the Copilot from its toolbar toggle, open its **Settings**, choose **Custom
   (OpenAI-compatible)**, set the base URL to `http://127.0.0.1:11434/v1` (Ollama), leave
   the key empty, and type the model id. Custom endpoints are not queried for models
   until you press **Refresh**.

The base URL is reached **from the CodefyUI server**, not from the student's browser. On
a shared instance, run Ollama on the server machine and `127.0.0.1` is right. With one
install per student, either each laptop runs its own model, or you run one model server
for the room (for Ollama, start it with `OLLAMA_HOST=0.0.0.0`) and students enter
`http://<your-machine's-address>:11434/v1`. Settings and keys are kept in each browser.
See [Graph Copilot](/advanced/graph-copilot) for the providers and how keys are handled.

### Steer the Copilot for your class

- The built-in **teaching skills** turn the Copilot into a tutor: `tutor` (teach
  instead of doing), `explain-graph` (a faithful walkthrough with shapes) and
  `debug-with-me` (debugging together). Students pick one by typing `/` in the message
  box, or simply say they are learning. See [Agent Skills](/advanced/skills#the-built-in-skills).
- An `AGENTS.md` at the root of the lab project is added to the Copilot's instructions
  for everyone who opens the project, for example:

  ```markdown
  This project is a lab for first-year students.
  Follow the tutor skill: ask before explaining, give a hint before the answer,
  and do not edit the graph unless the student explicitly asks.
  ```

- A skill of your own in the project's `skills/<name>/SKILL.md` (a grading rubric, the
  lab's vocabulary) is offered too and takes precedence over a built-in skill of the
  same name; see [Agent Skills](/advanced/skills).
- **Ask** mode (in the Copilot panel) removes every tool that edits, saves or runs. For
  an exam-style exercise, ask students to stay in **Ask** mode. Students can switch
  modes themselves, so this is an agreement, not a lock.

## An example 90-minute lab

Topic: *a first image classifier, and why the learning rate matters.* Each student has
their own install with the Copilot on a local model; the lab is a project they clone.

| Time | Activity | Students do | You check |
| --- | --- | --- | --- |
| 0-10 | Setup | Clone the lab project, accept the trust prompt, open the starter graph | Every screen shows the graph |
| 10-25 | Warm-up: shapes | Build `TensorInput -> Reshape -> Softmax -> Print` ([Your First Graph](./first-graph)); predict each shape, then check it in the Inspector | Ask two students to say a shape and why |
| 25-45 | First model | Open **Train CNN on MNIST**, set `epochs` to 1, run; read the Training tab and the test accuracy | Everyone has a number near the expected one |
| 45-55 | Explain | Ask the Copilot: "Explain this graph step by step" (`explain-graph`); write down the shape after `Flatten` | Compare answers, worked out from the layer params (channels x height x width after the last pooling) and checked against the run |
| 55-75 | Experiment | One change each: `lr` x10, x100, /10. Predict, run, compare with the first run. Use the `tutor` skill to discuss | Collect the results on the board; one seed each, so discuss the spread |
| 75-85 | Debug | You hand out a broken graph (for example `Linear.in_features` wrong, or no `Flatten`); students fix it with `debug-with-me`, applying the fix themselves | The fix is one param or one node |
| 85-90 | Wrap-up | Each student writes one sentence: what a too-high learning rate does, and how they would recognise it | Hand in through Source Control |

Variations: for a classical-ML lab use **Classify Iris with sklearn KNN** and the `edu`
or `foundations` pack; for statistics, the `stats` pack and **Inspect a dataset first**;
for a lab on fair comparison, **Five seeds, mean and spread**.

## See also

- [Learning with CodefyUI](./learning-with-codefyui), the students' first hour.
- [Teaching Inspector](./teaching-inspector): per-node tensors, gradients, step traces.
- [Examples Gallery](./examples-gallery): every shipped example by topic.
- [Plugins](/advanced/plugins) and [Plugin Center](./plugin-center).
