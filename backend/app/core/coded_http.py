"""An HTTP refusal with a stable code beside its English ``detail``.

Every client that reads a refusal today reads ``detail`` as a string
(``throw new Error(body.detail ?? ...)`` in ``frontend/src/api/rest.ts``),
so ``detail`` stays the English sentence for them, the API and the CLI.
The code and the values the sentence names ride beside it at the top level
of the body, ``{"detail": "...", "code": "...", "params": {...}}``, where
the editor reads them to say the refusal in its user's language
(``frontend/src/utils/serverMessages.ts``). An editor that does not know a
code shows ``detail``.
"""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse


class CodedHTTPException(HTTPException):
    """``HTTPException`` with a string ``detail``, a ``code`` and ``params``."""

    def __init__(self, status_code: int, detail: str, *, code: str,
                 headers: dict[str, str] | None = None,
                 **params: Any) -> None:
        super().__init__(status_code=status_code, detail=detail,
                         headers=headers)
        self.code = code
        self.params = params


def coded_http_body(exc: CodedHTTPException) -> dict[str, Any]:
    """The JSON body a coded refusal is answered with."""
    return {"detail": exc.detail, "code": exc.code,
            "params": dict(exc.params)}


async def coded_http_exception_handler(
        request: Request, exc: CodedHTTPException) -> JSONResponse:
    return JSONResponse(coded_http_body(exc), status_code=exc.status_code,
                        headers=exc.headers)
