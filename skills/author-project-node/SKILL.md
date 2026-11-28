---
name: author-project-node
description: Write a custom node into the open project's mods/nodes/ folder - a BaseNode subclass with typed ports and params that appears in the palette as project:<NODE_NAME> once the user trusts the project's mods and reloads nodes. Use when the user asks for a node the catalog does not have, or for work a PythonScript may not do (a library outside its import list, files, a reusable block for this project).
license: AGPL-3.0-only
metadata:
  codefyui-skill-version: "1"
---

# Author a project node

A project node is a Python file in the open project's `mods/nodes/` folder. It travels
with the project in git. It **runs in the CodefyUI server with the user's permissions**,
so nothing in `mods/` runs until the user agrees to it. Say so whenever you write one.

Prefer what exists: check the node catalog and the examples first. A few lines over
values the graph already has belong in a `PythonScript` (only `collections`,
`itertools`, `json`, `math`, `numpy`, `re`, `statistics` and `torch`). A project node is
for everything else: another library, reading files, a block the project reuses.

## The file

One or more `BaseNode` subclasses per `.py` file, directly in `mods/nodes/`. Only those
files load: not `__init__.py`, not a sub-folder, nothing elsewhere under `mods/`. A
helper module beside them is imported relatively (`from ._helpers import scale`).

```python
from typing import Any

from app.core.node_base import (
    BaseNode, DataType, ParamDefinition, ParamType, PortDefinition,
)


class ClipNorm(BaseNode):
    NODE_NAME = "ClipNorm"            # appears as project:ClipNorm
    CATEGORY = "Tensor"
    DESCRIPTION = "Scale each row to at most max_norm"   # one line, 56 chars

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR,
                               description="Rows to clip")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR,
                               description="Clipped rows")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [ParamDefinition(name="max_norm", param_type=ParamType.FLOAT,
                                default=1.0, min_value=0.0,
                                description="Largest L2 norm a row may keep")]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        x = inputs["tensor"]
        norms = x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = torch.clamp(float(params["max_norm"]) / norms, max=1.0)
        return {"tensor": x * scale}
```

- **Ports.** `PortDefinition(name, data_type, description, optional=False)`. The types
  are `TENSOR`, `MODEL`, `DATASET`, `DATALOADER`, `OPTIMIZER`, `LOSS_FN`, `SCALAR`,
  `STRING`, `IMAGE`, `LIST`, `TRANSFORM` and `ANY`. `execute` returns a dict keyed by
  output name. An optional input that is not connected is absent from `inputs`.
- **Params.** `ParamType` is `INT`, `FLOAT`, `STRING`, `BOOL`, `SELECT` (with
  `options`), `DATA_FILE`, `IMAGE_FILE`, `MODEL_FILE`, `CODE` or `SECRET`, with
  `default`, `min_value`/`max_value` and `description`. Every declared param reaches
  `execute` at its default when the graph leaves it out.
- **`execute` may also take** `progress_callback=None` and `*, context=None` (the run's
  device and seed). Declare them only when the node uses them.
- **Mutable state** (a node that trains, or returns a live object) sets
  `cacheable = False`. A node passing tensors to numpy, sklearn or PIL sets
  `align_inputs = False`.

The full reference is the Custom Nodes page of the docs (Advanced, Custom Nodes); a
project node is written exactly the same way.

## Names

The palette and saved graphs name it `project:<NODE_NAME>` (`project:ClipNorm`). Use that
full name in `add_node`. A bare `ClipNorm` never means a project node, and a project node
called `Conv2d` is `project:Conv2d`, never the built-in. Two files defining the same
`NODE_NAME` both stay unloaded.

## After writing it: the user has to agree, then reload

1. Write the file with your project-file tool (`mods/nodes/<name>.py`). The write runs
   and imports nothing.
2. **The node is not available yet.** Tell the user. CodefyUI asks them to trust the
   project's mods: the prompt lists every file, what the scan found (for example "Line 3
   imports socket: needs network"), and which files changed. A file the scan had
   findings for loads only if they tick **Trust these files completely**.
3. The user clicks **Reload Nodes** (toolbar, or the File menu on a narrow window), or
   accepts the prompt that appears. Only then does `project:<NODE_NAME>` exist.
4. Do not claim the node works, and do not `add_node` it, until the catalog lists it.
   If it is missing after a reload, the prompt was declined or the file failed to load:
   ask the user what the prompt or the toast said.

A file you write into `mods/` always goes through that prompt, even in a project the
user owns and edits without one.

## Third-party libraries

A project node may import any library **installed in the Python environment that runs
CodefyUI**, which is not the project's. If the node needs `sklearn`, `scipy` or another
package, say which one and that the user must install it into CodefyUI's environment
(for example with `pip` in CodefyUI's backend environment). Import it inside `execute`
so the palette still loads when it is missing, and raise a clear error naming the
package when it is.

## Graphs that use it

A graph with `project:` nodes runs only on **This server**: a worker does not have the
project's mods. Keep the node file in the project and commit it with the graph.
