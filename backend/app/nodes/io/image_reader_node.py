from typing import TYPE_CHECKING, Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition

if TYPE_CHECKING:
    # `pathlib` is imported lazily inside the methods below (startup cost);
    # this makes the "Path" annotations resolvable to a type checker without
    # paying that cost at import time.
    from pathlib import Path


#: Shared with ImageBatchReader so the two ports read the same.
TRANSFORM_INPUT_DESC = (
    "Preprocessing chain, e.g. the eval_transform the training dataset used. "
    "Replaces resize and the [0, 1] conversion when wired, so it must "
    "produce a tensor (end it with ToTensorTransform or a step after it)."
)


def apply_wired_transform(pipeline: Any, img: Any, node_name: str, file_name: str) -> Any:
    """Run a TRANSFORM chain on one PIL image and insist on a tensor result.

    The chain is applied as given, without the per-node seeding wrapper the
    dataset nodes install: that wrapper reseeds per DataLoader sample, and
    the reader is not a dataset. A seeded run already seeds the global RNG
    before this node runs, so a random step stays reproducible.
    """
    import torch

    out = pipeline(img)
    if not isinstance(out, torch.Tensor):
        raise ValueError(
            f"{node_name}: the wired transform returned {type(out).__name__} for "
            f"'{file_name}', not a tensor. Add ToTensorTransform to the chain "
            f"(before NormalizeTransform)."
        )
    return out


class ImageReaderNode(BaseNode):
    NODE_NAME = "ImageReader"
    CATEGORY = "IO"
    DESCRIPTION = "Read an image into a (C, H, W) tensor in [0, 1]"
    DETAILS = (
        "A bare filename resolves in the uploaded-images directory first, then as "
        "written, relative to the working directory of the process running the "
        "graph. resize=0 keeps the original size. Wire the transform chain the "
        "training dataset used into `transform` to preprocess the image the same "
        "way; it then replaces resize and the [0, 1] conversion. add_batch_dim "
        "returns (1, C, H, W) for a model that expects a batch."
    )

    # #144: cacheable again -- cache_fingerprint() below folds the resolved
    # file's (size, mtime, and for small files a content hash) into the
    # cache key, so a replaced image busts the cache instead of the key
    # surviving unchanged because only the `path` string is hashed.
    cacheable = True

    @staticmethod
    def _resolve_path(path: str) -> "Path":
        from pathlib import Path

        from ...config import settings
        from ...core.data_paths import bundled_image, working_dir_file

        p = Path(path)
        if p.is_absolute():
            return p
        if (local := working_dir_file(p)) is not None:
            return local
        # The uploaded-files dropdown writes a bare filename, so the upload
        # store goes first and a graph built from it resolves exactly as it
        # always did. `is_file()`, not `exists()`, so a directory of that name
        # falls through instead of swallowing the lookup -- CSVReader gates
        # its own store the same way.
        candidate = settings.IMAGES_DIR / p
        if candidate.is_file():
            return candidate
        # Then an image the install bundles (``test_digit.png``): in project
        # mode IMAGES_DIR is the project's, which does not have it (round 6
        # H0b). Read in place, never copied.
        if (bundled := bundled_image(path)) is not None:
            return bundled
        # Otherwise the path as written, i.e. relative to the working directory
        # of the process running the graph. That is what CSVReader does outside
        # project mode, and what lets an exported script read an image sitting
        # beside it with no CODEFYUI_IMAGES_DIR set. Reached only where the old
        # code already raised FileNotFoundError.
        return p

    @classmethod
    def cache_fingerprint(cls, params: dict[str, Any]) -> Any:
        from ...core.cache_fingerprint import path_fingerprint

        path = str(params.get("path", "") or "")
        if not path:
            return None
        try:
            resolved = cls._resolve_path(path)
        except Exception:
            return None
        return path_fingerprint(resolved)

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(
                name="transform",
                data_type=DataType.TRANSFORM,
                description=TRANSFORM_INPUT_DESC,
                optional=True,
            ),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="image", data_type=DataType.IMAGE, description="Image as tensor (C, H, W), or (1, C, H, W) with add_batch_dim"),
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Same image as generic tensor"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(
                name="path",
                param_type=ParamType.IMAGE_FILE,
                default="",
                description="Image file — select an uploaded file or upload a new one",
            ),
            ParamDefinition(
                name="mode",
                param_type=ParamType.SELECT,
                default="RGB",
                description="Color mode for the loaded image",
                options=["RGB", "L", "RGBA"],
            ),
            ParamDefinition(
                name="resize",
                param_type=ParamType.INT,
                default=0,
                description="Resize image to a (resize, resize) square (0 = no resize). Ignored when a transform is wired.",
                min_value=0,
            ),
            ParamDefinition(
                name="add_batch_dim",
                param_type=ParamType.BOOL,
                default=False,
                description="Return (1, C, H, W) so the image can go straight into a model that expects a batch",
            ),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        from PIL import Image, ImageFile
        from torchvision import transforms

        ImageFile.LOAD_TRUNCATED_IMAGES = True

        path = params.get("path", "")
        mode = params.get("mode", "RGB")
        # None or a blank field (a param cleared in the editor) means "keep
        # the original size", as 0 does; it used to raise a TypeError at
        # ``resize > 0``.
        raw_resize = params.get("resize", 0)
        if raw_resize is None or (isinstance(raw_resize, str) and not raw_resize.strip()):
            resize = 0
        else:
            try:
                resize = int(raw_resize)
            except (TypeError, ValueError):
                raise ValueError(
                    f"ImageReader: resize must be a whole number of pixels "
                    f"(0 keeps the original size), got {raw_resize!r}."
                ) from None

        if not path:
            raise ValueError("Image path is required")

        p = self._resolve_path(path)

        if not p.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        # Some PNGs contain non-standard trailing chunks (e.g. 'ghtt') that
        # cause Pillow's load_end() to fail with "Truncated File Read".
        # The pixel data is already decoded at that point, so we catch the
        # error and proceed.
        img = Image.open(p)
        try:
            img.load()
        except OSError:
            pass
        img = img.convert(mode)

        wired = inputs.get("transform")
        if wired is not None:
            tensor = apply_wired_transform(wired, img, "ImageReader", p.name)
        else:
            transform_list = []
            if resize > 0:
                # Resize to (resize, resize) square — required by downstream
                # convolutional models that expect a fixed input shape.
                transform_list.append(transforms.Resize((resize, resize)))
            transform_list.append(transforms.ToTensor())
            transform = transforms.Compose(transform_list)

            tensor = transform(img)  # (C, H, W), values in [0, 1]

        if params.get("add_batch_dim", False):
            tensor = tensor.unsqueeze(0)

        return {"image": tensor, "tensor": tensor}
