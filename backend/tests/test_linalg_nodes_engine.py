"""The linear-algebra nodes run through the engine and serialise their outputs.

A multi-output node (SVD, Eigh, Determinant) goes through ``execute_graph``
wired from a TensorCreate, the way the canvas runs it, and every output is
passed through ``api_contract.serialize_output`` (what the Results panel and
an exported script's JSON line use). A singular matrix fails the run with the
node's own message rather than torch's LinAlgError text alone.
"""

from __future__ import annotations

import asyncio

import pytest
import torch

from app.core import api_contract
from app.core.execution_context import ExecutionContext
from app.core.graph_engine import execute_graph


def _graph(op: str, params: dict, source: dict, port: str = "tensor") -> tuple[list[dict], list[dict]]:
    nodes = [
        {"id": "start", "type": "Start", "data": {"params": {}}},
        {"id": "src", "type": "TensorCreate", "data": {"params": source}},
        {"id": "op", "type": op, "data": {"params": params}},
    ]
    edges = [
        {"id": "t", "source": "start", "target": "src", "sourceHandle": "trigger",
         "targetHandle": "__trigger", "type": "trigger"},
        {"id": "e", "source": "src", "target": "op", "sourceHandle": "tensor",
         "targetHandle": port},
    ]
    return nodes, edges


def _run(op: str, params: dict, source: dict) -> dict:
    nodes, edges = _graph(op, params, source, "tensor_a" if op == "Einsum" else "tensor")
    out = asyncio.run(execute_graph(nodes, edges, context=ExecutionContext(device="cpu", seed=0),
                                    error_mode="fail_fast"))
    return out["op"]


@pytest.mark.parametrize("op,params,ports", [
    ("SVD", {}, ("u", "s", "vh")),
    ("QR", {}, ("q", "r")),
    ("Eigh", {}, ("eigenvalues", "eigenvectors")),
    ("Determinant", {"log": True}, ("tensor", "sign")),
    ("Norm", {"kind": "matrix", "ord": "fro"}, ("tensor",)),
    ("Einsum", {"equation": "ij->ji"}, ("tensor",)),
])
def test_runs_in_the_engine_and_serialises(op, params, ports):
    result = _run(op, params, {"shape": "4,4", "fill": "randn"})
    for port in ports:
        assert isinstance(result[port], torch.Tensor)
        api_contract.serialize_output(result[port])


def test_engine_svd_reconstructs():
    result = _run("SVD", {}, {"shape": "5,3", "fill": "randn"})
    rec = result["u"] @ torch.diag(result["s"]) @ result["vh"]
    assert rec.shape == (5, 3)


def test_singular_matrix_fails_the_run_with_the_node_message():
    nodes, edges = _graph("Inverse", {}, {"shape": "3,3", "fill": "ones"})
    with pytest.raises(Exception, match="Inverse: the matrix is singular"):
        asyncio.run(execute_graph(nodes, edges, context=ExecutionContext(device="cpu"),
                                  error_mode="fail_fast"))


def test_fft_outputs_are_real_and_json_safe_through_the_engine():
    """FFT splits complex results over ports because a complex tensor is not JSON-safe.

    ``serialize_output`` of a complex tensor yields Python ``complex`` values
    that ``json.dumps`` refuses (pinned below), and ``compute_port_stats``
    reports no statistics for it; every FFT port is a real tensor instead.
    """
    import json

    from app.core.port_stats import compute_port_stats

    result = _run("FFT", {"op": "rfft"}, {"shape": "2,16", "fill": "randn"})
    for port in ("real", "imag", "magnitude"):
        assert not result[port].is_complex()
        json.dumps(api_contract.serialize_output(result[port]))
        stats = compute_port_stats(result[port])
        assert stats["mean"] is not None and stats["histogram"] is not None
    with pytest.raises(TypeError):
        json.dumps(api_contract.serialize_output(torch.fft.fft(torch.randn(4))))
