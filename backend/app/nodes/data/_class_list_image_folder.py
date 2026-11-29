"""``ImageFolder`` numbering a class list given to it, folders or not.

Kept in its own module so the node module does not import torchvision at
load time. Node discovery still imports this module, so the class itself is
built on first use (PEP 562 ``__getattr__``) and stored as a module global
under its plain name, so a DataLoader worker can unpickle it by
``<this module>.ClassListImageFolder``.
"""

from __future__ import annotations

import os
import threading
from typing import Any


def _build() -> type:
    # From the defining module, not the package namespace: a replacement
    # patched onto ``torchvision.datasets.ImageFolder`` before the first lazy
    # read must not become this class's base for the life of the process.
    from torchvision.datasets.folder import DatasetFolder, ImageFolder

    class ClassListImageFolder(ImageFolder):
        """Numbers *classes* in the order given; a class with no folder has no samples.

        ``ImageFolderDataset`` passes the class folders of every split, so a
        val folder missing ``banana`` still labels ``cherry`` with the index the
        training folder gives it.
        """

        def __init__(self, root: str, classes: list[str], **kwargs: Any) -> None:
            # Set before super().__init__, which calls find_classes.
            self._given_classes = list(classes)
            super().__init__(root, **kwargs)

        def find_classes(self, directory: Any) -> tuple[list[str], dict[str, int]]:
            classes = list(self._given_classes)
            return classes, {name: i for i, name in enumerate(classes)}

        @staticmethod
        def make_dataset(directory: Any, class_to_idx: dict[str, int], *args: Any, **kwargs: Any) -> Any:
            # torchvision refuses a class it finds no file for, so only the class
            # folders present in this split are walked; an empty folder that does
            # exist is still refused, as before.
            present = {
                name: index for name, index in class_to_idx.items()
                if os.path.isdir(os.path.join(directory, name))
            }
            return DatasetFolder.make_dataset(directory, present, *args, **kwargs)

    ClassListImageFolder.__qualname__ = "ClassListImageFolder"
    return ClassListImageFolder


_BUILD_LOCK = threading.Lock()


def __getattr__(name: str) -> Any:
    if name != "ClassListImageFolder":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    with _BUILD_LOCK:
        if name not in globals():
            globals()[name] = _build()
    return globals()[name]
