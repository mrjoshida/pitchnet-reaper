"""Synchronous httpx client for PitchNet's Spec 1 localhost HTTP control bridge."""

from __future__ import annotations

from typing import Any

import httpx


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
        self.base_url = base_url.rstrip("/")
        try:
            self._client = httpx.Client(
                base_url=self.base_url,
                timeout=timeout,
                transport=transport,
                trust_env=False,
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
        try:
            response = self._client.request(method, path, json=json_body)
        except (httpx.RequestError, httpx.InvalidURL) as exc:
            raise BridgeConnectionError(
                f"Failed to connect to PitchNet bridge at {self.base_url}{path}: {exc}"
            ) from exc

        if response.status_code >= 400:
            detail = response.text.strip()
            raise BridgeApiError(
                f"PitchNet bridge {method} {path} returned HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
                detail=detail,
            )

        try:
            return response.json()
        except ValueError as exc:
            raise BridgeApiError(
                f"PitchNet bridge {method} {path} returned invalid JSON: {exc}",
                status_code=response.status_code,
                detail=response.text,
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
        if not isinstance(data, list):
            raise BridgeApiError("Expected JSON array from GET /notes")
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
