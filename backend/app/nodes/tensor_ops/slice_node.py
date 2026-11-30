from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


def parse_slice_spec(spec: Any, *, node: str = "Slice") -> tuple:
    """``":, 1:3, -1"`` as ``(slice(None), slice(1, 3), -1)``.

    One entry per dim, comma separated, written as in Python indexing:
    ``start:stop:step`` with any part left out, a single index (which drops
    that dim), ``:`` or ``all`` for the whole dim, and ``...`` for every
    dim not listed.
    """
    text = str(spec if spec is not None else "").strip().strip("[]")
    if not text:
        raise ValueError(f"{node}: slices is empty; write one entry per dim, like ':, 0:2'.")
    if text.endswith(","):
        # Python reads x[0,] as x[0]: one trailing comma adds no dim.
        text = text[:-1].rstrip()
        if not text or text.endswith(","):
            raise ValueError(f"{node}: could not read slices {spec!r}; only one trailing comma is allowed.")
    out: list[Any] = []
    for raw_part in text.split(","):
        part = raw_part.strip()
        if part in ("", ":", "::", "all"):
            out.append(slice(None))
            continue
        if part == "...":
            out.append(Ellipsis)
            continue
        pieces = part.split(":")
        try:
            if len(pieces) == 1:
                out.append(int(pieces[0]))
                continue
            if len(pieces) > 3:
                raise ValueError
            nums = [int(p) if p.strip() else None for p in pieces]
        except ValueError:
            raise ValueError(
                f"{node}: could not read {part!r} in slices {spec!r}; each entry is "
                f"start:stop:step (parts optional), one index, ':' or 'all', or '...'."
            ) from None
        while len(nums) < 3:
            nums.append(None)
        if nums[2] is not None and nums[2] <= 0:
            raise ValueError(
                f"{node}: step must be a positive integer, got {nums[2]} in {part!r}; "
                f"torch has no negative step, use a Flip node to reverse a dim."
            )
        out.append(slice(*nums))
    if out.count(Ellipsis) > 1:
        raise ValueError(f"{node}: slices may contain '...' only once, got {spec!r}.")
    return tuple(out)


class SliceNode(BaseNode):
    NODE_NAME = "Slice"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Cut out part of a tensor, written like x[:, 1:3]"
    DETAILS = (
        "Python / torch basic indexing (`x[...]`). `slices` has one comma-separated "
        "entry per dim, starting from dim 0: `start:stop:step` with any part left out, "
        "`:` or `all` to keep a whole dim, a single index such as `0` or `-1` (which "
        "removes that dim, like `x[:, 0]`), and `...` to stand for every dim not listed. "
        "Negative start / stop count from the end, and bounds past the end are clipped. "
        "Dims you do not list are kept whole. Output shape: each sliced dim of size n "
        "becomes `len(range(*slice(start, stop, step).indices(n)))`, so for n=3 "
        "`-2:2` keeps 1 entry. The step must be positive; use Flip to reverse a dim. "
        "The result is a view sharing memory with the input."
    )
    KEYWORDS: tuple[str, ...] = (
        "slice", "slicing", "index", "indexing", "narrow", "crop", "x[:, 0]",
        "torch.narrow", "getitem", "切片", "索引",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Sliced tensor")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(
                name="slices",
                param_type=ParamType.STRING,
                default=":, 0:1",
                description="One entry per dim, like ':, 1:3' or '..., -1' (start:stop:step)",
            ),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        tensor = inputs["tensor"]
        spec = params.get("slices", ":, 0:1")
        key = parse_slice_spec(spec)
        listed = sum(1 for k in key if k is not Ellipsis)
        if listed > tensor.dim():
            raise ValueError(
                f"Slice: slices {spec!r} lists {listed} dims but the tensor has "
                f"{tensor.dim()} {tuple(tensor.shape)}."
            )
        try:
            return {"tensor": tensor[key]}
        except IndexError as exc:
            raise ValueError(f"Slice: {exc} (slices {spec!r}, shape {tuple(tensor.shape)}).") from None
