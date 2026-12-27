"""Synchronous httpx client for PitchNet's Spec 1 localhost HTTP control bridge."""

from __future__ import annotations

import json
import math
import time
from typing import Any

import httpx

MAX_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_ERROR_DETAIL_BYTES = 4096


def parse_finite_float(token: str) -> float:
    """Parse a JSON float token and reject non-finite overflow such as 1e500."""
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite JSON float {token!r} is not allowed")
    return val


def reject_non_finite_constant(token: str) -> Any:
    """Reject JSON NaN, Infinity, and -Infinity constants."""
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed")


class BridgeError(Exception):
    """Base exception for PitchNet HTTP bridge errors."""


class BridgeConnectionError(BridgeError):
    """Raised when the PitchNet localhost HTTP server cannot be reached."""


class BridgeApiError(BridgeError):
    """Raised when the PitchNet HTTP server returns an error status or invalid payload."""

    def __init__(self, message: str, *, status_code: int | None = None, detail: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail


class PitchNetClient:
    """Synchronous HTTP client implementing all 5 Spec 1 PitchNet endpoints."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError(f"timeout must be a positive finite number, got {timeout!r}")
        self.base_url = base_url.rstrip("/")
        self._timeout = float(timeout)
        try:
            self._client = httpx.Client(
                base_url=self.base_url,
                timeout=self._timeout,
                transport=transport,
                trust_env=False,
                follow_redirects=False,
                headers={"Accept-Encoding": "identity"},
            )
        except httpx.InvalidURL as exc:
            raise BridgeConnectionError(
                f"Invalid PitchNet bridge URL {self.base_url!r}: {exc}"
            ) from exc

    def __enter__(self) -> PitchNetClient:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying httpx client."""
        self._client.close()

    def _request(self, method: str, path: str, json_body: Any = None) -> Any:
        content: bytes | None = None
        headers: dict[str, str] | None = None
        if json_body is not None:
            try:
                content = json.dumps(json_body, allow_nan=False).encode("utf-8")
            except (TypeError, ValueError, OverflowError, RecursionError) as exc:
                raise BridgeApiError(
                    f"Invalid outgoing JSON payload for {method} {path}: {exc}"
                ) from exc
            headers = {"Content-Type": "application/json"}

        deadline = time.monotonic() + self._timeout
        try:
            with self._client.stream(
                method,
                path,
                content=content,
                headers=headers,
            ) as response:
                status_code = response.status_code
                content_encoding = response.headers.get("Content-Encoding", "").strip().lower()
                if content_encoding and content_encoding != "identity":
                    raise BridgeApiError(
                        f"PitchNet bridge {method} {path} returned unsupported Content-Encoding {content_encoding!r}",
                        status_code=status_code,
                    )
                if not (200 <= status_code < 300):
                    err_chunks: list[bytes] = []
                    err_len = 0
                    for chunk in response.iter_bytes():
                        if time.monotonic() > deadline:
                            raise BridgeConnectionError(
                                f"PitchNet bridge {method} {path} exceeded total timeout of {self._timeout}s"
                            )
                        if not chunk:
                            continue
                        remaining = MAX_ERROR_DETAIL_BYTES - err_len
                        if remaining > 0:
                            err_chunks.append(chunk[:remaining])
                            err_len += min(len(chunk), remaining)
                        if err_len >= MAX_ERROR_DETAIL_BYTES:
                            break
                    detail = b"".join(err_chunks).decode("utf-8", errors="replace").strip()
                    raise BridgeApiError(
                        f"PitchNet bridge {method} {path} returned HTTP {status_code}: {detail}",
                        status_code=status_code,
                        detail=detail,
                    )

                chunks: list[bytes] = []
                total_bytes = 0
                for chunk in response.iter_bytes():
                    if time.monotonic() > deadline:
                        raise BridgeConnectionError(
                            f"PitchNet bridge {method} {path} exceeded total timeout of {self._timeout}s"
                        )
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > MAX_RESPONSE_BYTES:
                        raise BridgeApiError(
                            f"PitchNet bridge {method} {path} response exceeded {MAX_RESPONSE_BYTES} bytes",
                            status_code=status_code,
                        )
                    chunks.append(chunk)
                raw_bytes = b"".join(chunks)
        except (httpx.RequestError, httpx.InvalidURL, httpx.StreamError) as exc:
            raise BridgeConnectionError(
                f"Failed to connect to PitchNet bridge at {self.base_url}{path}: {exc}"
            ) from exc

        try:
            return json.loads(
                raw_bytes.decode("utf-8"),
                parse_float=parse_finite_float,
                parse_constant=reject_non_finite_constant,
            )
        except (UnicodeDecodeError, ValueError, OverflowError, RecursionError) as exc:
            detail = raw_bytes[:512].decode("utf-8", errors="replace")
            raise BridgeApiError(
                f"PitchNet bridge {method} {path} returned invalid JSON: {exc}",
                status_code=status_code,
                detail=detail,
            ) from exc

    def get_state(self) -> dict[str, Any]:
        """GET /state: track metadata, key/scale, bpm, playhead_sec, region_count."""
        data = self._request("GET", "/state")
        if not isinstance(data, dict):
            raise BridgeApiError("Expected JSON object from GET /state")
        return data

    def get_notes(self) -> list[dict[str, Any]]:
        """GET /notes: array of detected note blobs and edit offsets."""
        data = self._request("GET", "/notes")
        if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
            raise BridgeApiError("Expected JSON array of objects from GET /notes")
        return data

    def edit_notes(self, ops: list[dict[str, Any]]) -> dict[str, Any]:
        """POST /notes/edit: apply batch note edit ops."""
        data = self._request("POST", "/notes/edit", json_body={"ops": ops})
        if not isinstance(data, dict):
            raise BridgeApiError("Expected JSON object from POST /notes/edit")
        return data

    def quantize_notes(
        self,
        note_ids: list[int],
        scale_pcs: list[int],
        center_pct: float = 85.0,
        drift_pct: float = 50.0,
    ) -> dict[str, Any]:
        """POST /notes/quantize: scale-aware pitch centering and drift reduction."""
        payload = {
            "note_ids": note_ids,
            "scale_pcs": scale_pcs,
            "center_pct": center_pct,
            "drift_pct": drift_pct,
        }
        data = self._request("POST", "/notes/quantize", json_body=payload)
        if not isinstance(data, dict):
            raise BridgeApiError("Expected JSON object from POST /notes/quantize")
        return data

    def capture_regions(self, start_sample: int, end_sample: int) -> dict[str, Any]:
        """POST /capture/regions: trigger targeted re-capture/analysis."""
        payload = {
            "start_sample": start_sample,
            "end_sample": end_sample,
        }
        data = self._request("POST", "/capture/regions", json_body=payload)
        if not isinstance(data, dict):
            raise BridgeApiError("Expected JSON object from POST /capture/regions")
        return data
