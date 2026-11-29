"""Node discovery does not import torchvision; the classes built on first use still work.

``_batched_vision`` and ``_class_list_image_folder`` subclass torchvision's
own classes. Discovery imports every module under ``app/nodes``, and
torchvision (with the ``torch._dynamo`` its ``ops`` pull in) was about a
second of backend start-up, so those classes are built the first time one
is read off its module. These tests pin both halves: start-up stays free of
torchvision, and the lazily built classes are the importable, picklable,
worker-safe classes they were when they were defined at module level.
"""
from __future__ import annotations

import pickle
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

BACKEND = Path(__file__).resolve().parents[1]


def test_importing_the_app_and_discovering_the_builtin_nodes_does_not_import_torchvision():
    # A fresh interpreter: this test process has long since imported it.
    code = textwrap.dedent("""
        import sys
        from pathlib import Path

        import app.main  # noqa: F401
        import app.nodes
        from app.core.node_registry import registry

        registry.discover(Path(app.nodes.__file__).parent, "app.nodes")
        assert len(registry.nodes) > 100, len(registry.nodes)
        # Discovery must still see the nodes whose helpers are now lazy.
        assert "Dataset" in registry.nodes and "ImageFolderDataset" in registry.nodes
        loaded = sorted(m for m in sys.modules
                        if m == "torchvision" or m.startswith("torchvision."))
        print("LOADED", loaded)
    """)
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=BACKEND, capture_output=True, text=True,
        env={**_clean_env(), "PYTHONPATH": str(BACKEND)},
    )
    assert result.returncode == 0, result.stderr
    assert "LOADED []" in result.stdout, result.stdout


def _clean_env() -> dict[str, str]:
    import os
    return {k: v for k, v in os.environ.items() if not k.startswith("CODEFYUI_")}


def test_the_lazy_names_are_importable_by_their_module_and_qualname():
    from torchvision import datasets, transforms

    from app.nodes.data import _batched_vision as bv
    from app.nodes.data import _class_list_image_folder as clf
    from app.nodes.data._batched_vision import BATCHED_FOR, MNIST, DefaultVisionTransform
    from app.nodes.data._class_list_image_folder import ClassListImageFolder

    assert issubclass(DefaultVisionTransform, transforms.Compose)
    assert BATCHED_FOR[datasets.MNIST] is MNIST is bv.MNIST
    for module, name in [(bv, "DefaultVisionTransform"), (bv, "MNIST"),
                         (bv, "FashionMNIST"), (bv, "CIFAR10"), (bv, "CIFAR100"),
                         (clf, "ClassListImageFolder")]:
        cls = getattr(module, name)
        assert cls.__module__ == module.__name__
        assert cls.__qualname__ == name
        # Built once: every read returns the same class object.
        assert getattr(module, name) is cls
        assert pickle.loads(pickle.dumps(cls)) is cls
    assert issubclass(ClassListImageFolder, datasets.ImageFolder)


def test_an_unknown_name_is_still_an_attribute_error():
    import pytest

    from app.nodes.data import _batched_vision as bv
    from app.nodes.data import _class_list_image_folder as clf
    from app.nodes.data import dataset_node

    for module in (bv, clf, dataset_node):
        with pytest.raises(AttributeError):
            module.no_such_name  # noqa: B018


def test_the_dataset_node_module_still_exposes_the_names_it_imported():
    from app.nodes.data import _batched_vision as bv
    from app.nodes.data import dataset_node

    assert dataset_node.BATCHED_FOR is bv.BATCHED_FOR
    assert dataset_node.DefaultVisionTransform is bv.DefaultVisionTransform


def _mnist(n: int = 12):
    from torchvision import datasets

    from app.nodes.data import _batched_vision as bv

    ds = bv.MNIST.__new__(bv.MNIST)
    datasets.VisionDataset.__init__(ds, root="/nonexistent",
                                    transform=bv.DefaultVisionTransform())
    g = torch.Generator().manual_seed(0)
    ds.train = True
    ds.data = torch.randint(0, 256, (n, 28, 28), generator=g, dtype=torch.uint8)
    ds.targets = torch.randint(0, 10, (n,), generator=g)
    return ds


def test_a_batched_dataset_loads_through_a_spawned_worker():
    """A spawned worker unpickles the dataset by ``module.qualname`` in a fresh
    interpreter, where the class has not been built yet."""
    ds = _mnist()
    in_process = [b for b, _ in DataLoader(ds, batch_size=4, num_workers=0)]
    loader = DataLoader(ds, batch_size=4, num_workers=1,
                        multiprocessing_context="spawn")
    in_worker = [b for b, _ in loader]
    assert len(in_worker) == 3
    for a, b in zip(in_process, in_worker):
        assert torch.equal(a, b)


def test_a_class_list_image_folder_loads_through_a_spawned_worker(tmp_path: Path):
    from PIL import Image
    from torchvision import transforms

    from app.nodes.data._class_list_image_folder import ClassListImageFolder

    for name in ("apple", "cherry"):
        (tmp_path / name).mkdir()
        for i in range(2):
            Image.fromarray(np.full((4, 4, 3), 40 * i, dtype=np.uint8)).save(
                tmp_path / name / f"{i}.png")
    ds = ClassListImageFolder(str(tmp_path), ["apple", "banana", "cherry"],
                              transform=transforms.PILToTensor())
    loader = DataLoader(ds, batch_size=2, num_workers=1, multiprocessing_context="spawn")
    labels = torch.cat([y for _, y in loader]).tolist()
    assert labels == [0, 0, 2, 2]


def test_a_dataset_class_patched_before_the_first_lazy_read_is_not_registered():
    """A replacement for ``torchvision.datasets.MNIST`` (or ImageFolder) put
    in place BEFORE the lazy classes are first built used to become their
    base class and a ``BATCHED_FOR`` key for the life of the process. A fresh
    interpreter, so the first read really is the first."""
    code = textwrap.dedent("""
        import torchvision.datasets as datasets
        from torchvision.datasets import cifar, folder, mnist

        class Fake:
            pass

        genuine = {name: getattr(datasets, name) for name in
                   ("MNIST", "FashionMNIST", "CIFAR10", "CIFAR100", "ImageFolder")}
        for name in genuine:
            setattr(datasets, name, Fake)

        from app.nodes.data import _batched_vision, _class_list_image_folder

        table = _batched_vision.BATCHED_FOR
        lazy_folder = _class_list_image_folder.ClassListImageFolder
        for name, value in genuine.items():
            setattr(datasets, name, value)

        assert Fake not in table, table
        assert set(table) == {mnist.MNIST, mnist.FashionMNIST,
                              cifar.CIFAR10, cifar.CIFAR100}, table
        assert table[mnist.MNIST] is _batched_vision.MNIST
        assert not issubclass(_batched_vision.MNIST, Fake)
        assert issubclass(_batched_vision.MNIST, mnist.MNIST)
        assert not issubclass(lazy_folder, Fake)
        assert issubclass(lazy_folder, folder.ImageFolder)
        print("CLEAN")
    """)
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=BACKEND, capture_output=True, text=True,
        env={**_clean_env(), "PYTHONPATH": str(BACKEND)},
    )
    assert result.returncode == 0, result.stderr
    assert "CLEAN" in result.stdout, result.stdout
