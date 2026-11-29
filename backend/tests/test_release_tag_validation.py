"""``cdui update`` only checks out a release tag made of version characters.

On Windows ``dev.run`` hands the command to cmd.exe (``shell=True`` with
``subprocess.list2cmdline``, which quotes spaces but not ``&``, ``|``, ``^``
or ``%``), and ``update`` runs ``git checkout -f refs/tags/<tag>`` through it. The tag
comes from the GitHub API's ``tag_name``, from the release page's redirect
(percent-decoded), or from ``CODEFYUI_RELEASE_TAG``; ``&`` is legal in a git
ref, so a tag such as ``1.0.0&calc`` would start a second command. A tag
that starts with ``-`` would be read by git as an option on any platform.
install.sh already keeps only ``[A-Za-z0-9._+-]`` from the release page;
dev.py now applies the same rule to every source.
"""

from __future__ import annotations

import json
import subprocess

import pytest

import dev  # scripts/dev.py -- conftest puts scripts/ on sys.path


class _Resp:
    def __init__(self, url: str, body: bytes = b"") -> None:
        self._url, self._body = url, body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, *a):
        body, self._body = self._body, b""
        return body

    def geturl(self):
        return self._url


def _github(api_tag=None, page_url=None):
    def fake(req, timeout=None):
        url = req.full_url
        if "api.github.com" in url:
            if api_tag is None:
                raise OSError("api down")
            return _Resp(url, json.dumps({"tag_name": api_tag}).encode())
        if page_url is None:
            raise OSError("page down")
        return _Resp(page_url)
    return fake


@pytest.mark.parametrize("tag", ["3.5.0", "1.0.0rc9", "v1.2.3", "2.0.0+build.1"])
def test_real_release_tags_are_accepted(monkeypatch, tag):
    monkeypatch.delenv("CODEFYUI_RELEASE_TAG", raising=False)
    monkeypatch.setattr(dev, "urlopen", _github(api_tag=tag))
    assert dev._resolve_release_tag() == tag


@pytest.mark.parametrize("tag", ["1.0.0&calc", "1.0.0|calc", "1.0.0^&calc", "1.0.0%PATH%",
                                 "--upload-pack=x", "-f", "1.0.0 calc", "1.0.0\"&calc"])
def test_api_tag_with_shell_or_option_characters_is_refused(monkeypatch, tag):
    monkeypatch.delenv("CODEFYUI_RELEASE_TAG", raising=False)
    monkeypatch.setattr(dev, "urlopen", _github(api_tag=tag))
    assert dev._resolve_release_tag() is None


def test_percent_encoded_tag_from_the_release_page_is_refused(monkeypatch):
    monkeypatch.delenv("CODEFYUI_RELEASE_TAG", raising=False)
    page = "https://github.com/CodefyUI/CodefyUI/releases/tag/1.0.0%26calc"
    monkeypatch.setattr(dev, "urlopen", _github(api_tag=None, page_url=page))
    assert dev._resolve_release_tag() is None


@pytest.mark.parametrize("encoded", ["1.0.0%0A", "1.0.0%0D%0A", "1.0.0%0Atag=main"])
def test_encoded_newline_from_the_release_page_is_refused(monkeypatch, encoded):
    """Percent-decoded, these end in or hold a line break: fullmatch refuses
    them where a pattern ending in ``$`` would accept a final ``\\n``."""
    monkeypatch.delenv("CODEFYUI_RELEASE_TAG", raising=False)
    page = f"https://github.com/CodefyUI/CodefyUI/releases/tag/{encoded}"
    monkeypatch.setattr(dev, "urlopen", _github(api_tag=None, page_url=page))
    assert dev._resolve_release_tag() is None


@pytest.mark.parametrize("tag", ["1.0.0\n", "1.0.0\ntag=main"])
def test_api_tag_with_a_newline_is_refused(monkeypatch, tag):
    monkeypatch.delenv("CODEFYUI_RELEASE_TAG", raising=False)
    monkeypatch.setattr(dev, "urlopen", _github(api_tag=tag))
    assert dev._resolve_release_tag() is None


def test_explicit_tag_with_shell_characters_is_refused(monkeypatch):
    monkeypatch.setenv("CODEFYUI_RELEASE_TAG", "1.0.0&calc")
    monkeypatch.setattr(dev, "urlopen", _github())
    assert dev._resolve_release_tag() is None


def test_cmd_exe_quoting_is_why(monkeypatch):
    """list2cmdline leaves & bare: cmd.exe would split the line there."""
    line = subprocess.list2cmdline(["git", "checkout", "-f", "1.0.0&calc"])
    assert line == "git checkout -f 1.0.0&calc"
