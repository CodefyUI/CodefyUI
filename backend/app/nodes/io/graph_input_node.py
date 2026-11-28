"""GraphInput node — declares a named input of this graph.

Together with GraphOutput this expresses the graph's transport-agnostic
function signature on the canvas: the CLI runner and Stage 2 published
apps consume the same contract. API callers supply the value via
``POST /api/graph/run/{name}``; canvas runs fall back to the ``default``
param.

Implementation note (the "hidden" ``value`` param): ``value`` is hidden
ONLY in the sense of being UNDECLARED in ``define_params`` — do NOT
declare it. Declaring it would render a text field: the config panel and
node card iterate declared defs only. The API injects it; the canvas
never sets it, so canvas runs fall back to ``default``.
"""

from __future__ import annotations

from typing import Any

from ...core.api_contract import INPUT_TYPES, coerce_input
from ...core.node_base import (
    BaseNode,
    DataType,
    ParamDefinition,
    ParamType,
    PortDefinition,
)


def _resolve_canvas_image_path(path_value: Any) -> Any:
    """Resolve the canvas-only ``default`` image path, without checking it
    exists. Returns ``None`` for an empty/unset value.

    Shared by :func:`_load_canvas_image` (which then loads it) and
    ``GraphInputNode.cache_fingerprint`` (which only needs to stat it), so
    the two can never resolve the same params to two different files
    (#145). Relative paths resolve against IMAGES_DIR so filenames picked
    from the uploaded-files dropdown work without the user typing a full
    path.
    """
    from pathlib import Path

    from ...config import settings

    path_str = str(path_value or "")
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_absolute():
        from ...core.data_paths import bundled_image

        own = settings.IMAGES_DIR / p
        # The image store first; then an image the install bundles, which
        # a project's own store does not hold (round 6 H0b).
        if not own.is_file() and (bundled := bundled_image(path_str)) is not None:
            return bundled
        p = own
    return p


def _load_canvas_image(path_value: Any) -> Any:
    """Load the ``default`` image path into a (C, H, W) float32 tensor.

    Reached whenever no ``value`` was injected: a canvas run, and also an
    exported script run without ``--inputs``. The API path injects ``value``
    (a base64 string) and never touches ``default``.

    Resolution is IMAGES_DIR-only — see :func:`_resolve_canvas_image_path`.
    ImageReader also falls back to the path as written, so an image sitting
    beside an exported script resolves there and not here; do not read this
    helper as following that node.
    """
    from PIL import Image
    from torchvision import transforms

    p = _resolve_canvas_image_path(path_value)
    if p is None:
        raise ValueError(
            "GraphInput(type=image): set 'default' to a server-local image path "
            "for canvas runs (API callers send base64 instead)"
        )
    if not p.exists():
        raise FileNotFoundError(f"GraphInput default image not found: {path_value}")
    img = Image.open(p).convert("RGB")
    return transforms.ToTensor()(img)


class GraphInputNode(BaseNode):
    NODE_NAME = "GraphInput"
    CATEGORY = "IO"
    DESCRIPTION = "Declare a named graph input and output its value"
    DETAILS = (
        "API callers supply the value through POST /api/graph/run; on the canvas "
        "the 'default' param stands in. A Start node must be wired into this node "
        "for it to execute. With type=image the API sends base64 and the canvas "
        "reads a server-local file path."
    )

    # Params include the injected value, so cache keys stay correct on
    # canvas runs (BaseNode default, restated here because it is load-bearing).
    #
    # The one gap: type=image on a CANVAS run. There `default` is a PATH to
    # the pixels, not the pixels themselves, so params alone leave the key
    # incomplete -- cache_fingerprint() below closes exactly that gap (#145)
    # without weakening `cacheable` itself, which would deoptimise every
    # published-app (API) run that never has this problem in the first
    # place.
    cacheable = True

    @classmethod
    def cache_fingerprint(cls, params: dict[str, Any]) -> Any:
        if "value" in params:
            return None  # API path: the value is already in params.
        if str(params.get("type", "string")) != "image":
            return None  # `default` IS the value for every other type.
        from ...core.cache_fingerprint import path_fingerprint

        p = _resolve_canvas_image_path(params.get("default", ""))
        if p is None:
            return None
        return path_fingerprint(p)

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return []

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(
                name="value",
                data_type=DataType.ANY,
                description=(
                    "Value supplied by the API caller (or 'default' when run on canvas)"
                ),
            ),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(
                name="name",
                param_type=ParamType.STRING,
                default="input",
                description=(
                    "Contract name of this input. Must match "
                    "^[a-zA-Z_][a-zA-Z0-9_]{0,63}$ (letters, digits, underscore; "
                    "not starting with a digit)."
                ),
            ),
            ParamDefinition(
                name="type",
                param_type=ParamType.SELECT,
                default="string",
                description="JSON type API callers must send for this input.",
                options=list(INPUT_TYPES),
            ),
            ParamDefinition(
                name="required",
                param_type=ParamType.BOOL,
                default=True,
                description=(
                    "When false, API callers may omit this input and 'default' "
                    "applies. Image inputs must stay required."
                ),
            ),
            ParamDefinition(
                name="default",
                param_type=ParamType.STRING,
                default="",
                description=(
                    "ALWAYS the canvas test value; an API-side fallback ONLY when "
                    "required=false. Parsed per 'type' (string parsing applies here "
                    "only). For type=image: a server-local file path used only by "
                    "canvas runs."
                ),
            ),
            ParamDefinition(
                name="description",
                param_type=ParamType.STRING,
                default="",
                description="Shown in the contract for self-documenting APIs.",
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
        declared_type = str(params.get("type", "string"))
        if "value" in params:
            # API path: routes_graph_run injected the RAW JSON value; the
            # coercion (including base64 image decode) happens exactly once,
            # here. One helper serves both paths, so canvas and API behave
            # identically.
            return {"value": coerce_input(params["value"], declared_type)}
        # Canvas path (or omitted optional API input): fall back to `default`.
        raw_default = params.get("default", "")
        if declared_type == "image":
            return {"value": _load_canvas_image(raw_default)}
        return {"value": coerce_input(raw_default, declared_type, from_string=True)}
