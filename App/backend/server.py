"""Localhost-only Python stdlib HTTP server for the QUICK-EIT v6 prototype.

Serves:
- `GET  /api/health`
- `GET  /api/sources`
- `POST /api/source/select`
- `POST /api/source/upload`
- `POST /api/infer`
- `GET  /assets/Pix32.ttf` (local uncommitted font; zero traversal)
- `GET  /*` (static assets strictly inside `App/frontend/`)

Zero external web frameworks; binds strictly to `127.0.0.1` and never returns
filesystem paths in API responses.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import time
from email import policy
from email.parser import BytesParser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple
from urllib.parse import unquote, urlsplit

from App.backend.constants import (
    ALLOWED_RUNS,
    APP_DIR,
    BYTES_SCOPE_TAG,
    EVAL_SCOPE_TAG,
    FOOTPRINT_STRING,
    MAX_UPLOAD_BYTES,
    MODEL_NAME,
    RATIO_CEILING_NOTE,
    RING_MODE,
    SCOPE_TAGS,
    TH_POLICY,
)
from App.backend.frame_source import (
    ALLOWED_SPLIT_FILTERS,
    SourceRegistry,
    UploadValidationError,
    validate_single_frame_mapping,
)
from App.backend.inference import InferenceEngine
from App.backend.state_mapper import map_runtime_state

DEFAULT_HOST: str = "127.0.0.1"
DEFAULT_PORT: int = 8000
MAX_REQUEST_BYTES: int = MAX_UPLOAD_BYTES + 256 * 1024  # 25 MB + header overhead
MAX_API_JSON_BYTES: int = 4 * 1024 * 1024  # 4 MB for non-upload JSON payloads

ALLOWED_STATIC_MIME: Dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".ico": "image/x-icon",
    ".ttf": "font/ttf",
}

_DEMO_OVERRIDES = ("fault", "invalid_cal")


class AppState:
    """Thread-safe container shared across request handlers."""

    def __init__(
        self,
        *,
        engine: Optional[InferenceEngine] = None,
        registry: Optional[SourceRegistry] = None,
        frontend_dir: Optional[Path] = None,
        font_path: Optional[Path] = None,
    ) -> None:
        self.engine = engine if engine is not None else InferenceEngine()
        self.registry = registry if registry is not None else SourceRegistry()
        self.frontend_dir = (
            frontend_dir if frontend_dir is not None else (APP_DIR / "frontend")
        ).resolve()
        self.font_path = (font_path if font_path is not None else (APP_DIR / "Pix32.ttf")).resolve()
        self.lock = threading.Lock()


class QuickEITHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying an isolated `AppState` instance."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        state: AppState,
    ) -> None:
        self.app_state = state
        super().__init__(server_address, QuickEITRequestHandler)


def _has_traversal_syntax(raw_path: str) -> bool:
    if "\x00" in raw_path or "\\" in raw_path:
        return True
    decoded = unquote(raw_path)
    if "\x00" in decoded or "\\" in decoded:
        return True
    if any(part == ".." for part in decoded.split("/")):
        return True
    # Also guard double-encoded traversal attempts
    decoded2 = unquote(decoded)
    if "\x00" in decoded2 or "\\" in decoded2:
        return True
    if any(part == ".." for part in decoded2.split("/")):
        return True
    return False


def _parse_multipart_upload(
    content_type_header: str,
    body: bytes,
) -> Tuple[str, bytes, Dict[str, str]]:
    """Parse `multipart/form-data` using stdlib `email.parser.BytesParser`."""
    synthetic = f"Content-Type: {content_type_header}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = BytesParser(policy=policy.default).parsebytes(synthetic)
    if not msg.is_multipart():
        raise UploadValidationError(
            "INVALID_MULTIPART",
            "Malformed multipart/form-data upload.",
            status_code=400,
        )

    file_name: Optional[str] = None
    file_bytes: Optional[bytes] = None
    fields: Dict[str, str] = {}

    for part in msg.iter_parts():
        field_name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True)
        if payload is None:
            payload = b""
        if filename is not None or field_name == "file":
            if filename:
                file_name = filename
            elif file_name is None:
                file_name = "upload.npz"
            file_bytes = payload
        elif field_name:
            fields[str(field_name)] = payload.decode("utf-8", errors="replace").strip()

    if file_bytes is None or file_name is None:
        raise UploadValidationError(
            "MISSING_FILE",
            "Multipart upload must include a 'file' field.",
            status_code=400,
        )
    return file_name, file_bytes, fields


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant '{token}' is not allowed")


class QuickEITRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler implementing the QUICK-EIT localhost JSON + static API."""

    protocol_version = "HTTP/1.1"
    server: QuickEITHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if getattr(self.server, "quiet", False):
            return
        super().log_message(format, *args)

    def _send_bytes(
        self,
        status: int,
        payload: bytes,
        content_type: str,
        *,
        cache_control: str = "no-store",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", cache_control)
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, status: int, data: Mapping[str, Any]) -> None:
        raw = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(status, raw, "application/json; charset=utf-8", cache_control="no-store")

    def _send_error_json(self, status: int, code: str, message: str) -> None:
        self._send_json(status, {"error": {"code": code, "message": message}})

    def _read_body(self, max_bytes: int) -> Optional[bytes]:
        te = self.headers.get("Transfer-Encoding", "")
        if "chunked" in te.lower():
            self._send_error_json(
                HTTPStatus.LENGTH_REQUIRED,
                "LENGTH_REQUIRED",
                "Explicit Content-Length is required for POST requests.",
            )
            return None
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_error_json(
                HTTPStatus.LENGTH_REQUIRED,
                "LENGTH_REQUIRED",
                "Missing Content-Length header.",
            )
            return None
        try:
            length = int(raw_len)
        except ValueError:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "INVALID_CONTENT_LENGTH",
                "Invalid Content-Length header.",
            )
            return None
        if length < 0:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "INVALID_CONTENT_LENGTH",
                "Negative Content-Length header.",
            )
            return None
        if length > max_bytes:
            self.close_connection = True
            self._send_error_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "PAYLOAD_TOO_LARGE",
                f"Request body exceeds maximum allowed size ({max_bytes} bytes).",
            )
            return None
        if length == 0:
            return b""
        data = self.rfile.read(length)
        if len(data) != length:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "INCOMPLETE_BODY",
                "Request body shorter than Content-Length.",
            )
            return None
        return data

    def _read_json_object(self, max_bytes: int = MAX_API_JSON_BYTES) -> Optional[Dict[str, Any]]:
        body = self._read_body(max_bytes)
        if body is None:
            return None
        if not body:
            return {}
        try:
            parsed = json.loads(body.decode("utf-8"), parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "INVALID_JSON",
                f"Malformed JSON body: {exc}",
            )
            return None
        if not isinstance(parsed, dict):
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "INVALID_JSON",
                "Request body must be a JSON object.",
            )
            return None
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlsplit(self.path)
        raw_path = parsed.path

        if _has_traversal_syntax(raw_path):
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "PATH_TRAVERSAL_BLOCKED",
                "Blocked unsafe path sequence.",
            )
            return

        path = unquote(raw_path)
        if path == "/api/health":
            self._handle_health()
            return
        if path == "/api/sources":
            self._handle_sources()
            return
        if path == "/assets/Pix32.ttf":
            self._serve_font()
            return
        if path.startswith("/api/"):
            self._send_error_json(HTTPStatus.NOT_FOUND, "NOT_FOUND", "Unknown API endpoint.")
            return
        self._serve_static(path)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlsplit(self.path)
        raw_path = parsed.path

        if _has_traversal_syntax(raw_path):
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "PATH_TRAVERSAL_BLOCKED",
                "Blocked unsafe path sequence.",
            )
            return

        path = unquote(raw_path)
        if path == "/api/source/select":
            self._handle_source_select()
            return
        if path == "/api/source/upload":
            self._handle_source_upload()
            return
        if path == "/api/infer":
            self._handle_infer()
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, "NOT_FOUND", "Unknown API endpoint.")

    def _handle_health(self) -> None:
        state = self.server.app_state
        with state.lock:
            cache_rows = state.engine.list_cached_bundles()
            active_id = state.registry.active_source_id
        ready = sum(1 for r in cache_rows if r["status"] == "ready")
        self._send_json(
            HTTPStatus.OK,
            {
                "status": "ok",
                "cache_ready_count": ready,
                "cache_total": len(ALLOWED_RUNS),
                "active_source_id": active_id,
                "model": MODEL_NAME,
                "ring_mode": RING_MODE,
                "th_policy": TH_POLICY,
                "eval_scope": EVAL_SCOPE_TAG,
                "bytes_scope": BYTES_SCOPE_TAG,
                "scope_tags": list(SCOPE_TAGS),
                "footprint": FOOTPRINT_STRING,
                "ratio_ceiling_note": RATIO_CEILING_NOTE,
            },
        )

    def _handle_sources(self) -> None:
        state = self.server.app_state
        with state.lock:
            cache_rows = state.engine.list_cached_bundles()
            listing = state.registry.list_sources(cache_rows)
        self._send_json(HTTPStatus.OK, listing)

    def _handle_source_select(self) -> None:
        payload = self._read_json_object()
        if payload is None:
            return
        source_id = payload.get("source_id")
        if not isinstance(source_id, str) or not source_id.strip():
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "INVALID_SOURCE_ID",
                "Field 'source_id' must be a non-empty string.",
            )
            return
        split_filter = payload.get("split_filter")
        if split_filter is not None:
            if not isinstance(split_filter, str) or split_filter not in ALLOWED_SPLIT_FILTERS:
                self._send_error_json(
                    HTTPStatus.BAD_REQUEST,
                    "INVALID_SPLIT_FILTER",
                    f"split_filter must be one of {ALLOWED_SPLIT_FILTERS}.",
                )
                return

        state = self.server.app_state
        try:
            with state.lock:
                summary = state.registry.select(source_id.strip(), split_filter=split_filter)
                cache_rows = state.engine.list_cached_bundles()
        except KeyError:
            self._send_error_json(
                HTTPStatus.NOT_FOUND,
                "SOURCE_NOT_FOUND",
                f"Unknown source_id '{source_id}'.",
            )
            return
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "SELECT_FAILED", str(exc))
            return

        cache_map = {str(r["id"]): r for r in cache_rows}
        c_row = cache_map.get(f"{summary['anatomy']}:{summary['protocol']}", {})
        summary["cache_status"] = c_row.get("status", "unknown")
        summary["cache_error"] = c_row.get("error_code")
        summary["th_val"] = c_row.get("th_val")
        summary["th_binding_source"] = c_row.get("th_binding_source")
        self._send_json(HTTPStatus.OK, {"source": summary})

    def _handle_source_upload(self) -> None:
        body = self._read_body(MAX_REQUEST_BYTES)
        if body is None:
            return
        ctype = self.headers.get("Content-Type", "")
        state = self.server.app_state

        try:
            if ctype.lower().startswith("multipart/form-data"):
                filename, file_bytes, fields = _parse_multipart_upload(ctype, body)
                overrides = {
                    k: fields[k]
                    for k in ("protocol", "anatomy", "input_rel_order", "contact_fault", "sensor_type")
                    if k in fields and fields[k] != ""
                }
                with state.lock:
                    summary = state.registry.register_upload(
                        filename,
                        file_bytes,
                        overrides=overrides or None,
                    )
            elif ctype.lower().startswith("application/json"):
                if len(body) > MAX_UPLOAD_BYTES:
                    raise UploadValidationError(
                        "UPLOAD_TOO_LARGE",
                        f"Uploaded JSON exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
                        status_code=413,
                    )
                with state.lock:
                    summary = state.registry.register_upload("inline_frame.json", body)
            else:
                raise UploadValidationError(
                    "UNSUPPORTED_CONTENT_TYPE",
                    "Expected multipart/form-data or application/json.",
                    status_code=400,
                )
        except UploadValidationError as exc:
            self._send_error_json(exc.status_code, exc.code, exc.message)
            return

        self._send_json(
            HTTPStatus.CREATED,
            {
                "source": summary,
                "active_source_id": summary["id"],
                "active_split_filter": summary["split_filter"],
            },
        )

    def _handle_infer(self) -> None:
        payload = self._read_json_object(MAX_REQUEST_BYTES)
        if payload is None:
            return

        scanning_raw = payload.get("scanning", True)
        if not isinstance(scanning_raw, bool):
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "INVALID_REQUEST",
                "Field 'scanning' must be a boolean.",
            )
            return
        scanning = scanning_raw

        demo_override = payload.get("demo_override")
        if demo_override is not None and demo_override not in _DEMO_OVERRIDES:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "INVALID_DEMO_OVERRIDE",
                f"demo_override must be null or one of {_DEMO_OVERRIDES}.",
            )
            return

        state = self.server.app_state
        is_inline = any(k in payload for k in ("V_10k", "V_100k", "V_ref_10k", "V_ref_100k"))

        t0 = time.perf_counter()
        if is_inline:
            try:
                frame = validate_single_frame_mapping(payload)
            except UploadValidationError as exc:
                self._send_error_json(exc.status_code, exc.code, exc.message)
                return
            frame_meta: Dict[str, Any] = {
                "source_id": "inline",
                "frame_index": 0,
                "frame_count": 1,
                "raw_index": 0,
                "anatomy": frame["anatomy"],
                "protocol": frame["protocol"],
                "sensor_type": frame["sensor_type"],
                "subject_id": frame["subject_id"],
                "split": "INLINE",
                "contact_fault": frame["contact_fault"],
                "input_rel_order": frame["input_rel_order"],
                "ground_truth": None,
            }
            if demo_override is not None:
                result = map_runtime_state(
                    pair=frame["anatomy"],
                    protocol=frame["protocol"],
                    scanning=scanning,
                    invalid_cal_code="DEMO_INVALID_CAL" if demo_override == "invalid_cal" else None,
                    sensor_fault_code="DEMO_CONTACT_FAULT" if demo_override == "fault" else None,
                    extra_telemetry={
                        **frame_meta,
                        "demo_override": True,
                        "mockup_illustrative": True,
                        "demo_override_kind": demo_override,
                    },
                )
            else:
                with state.lock:
                    result = state.engine.infer_frame(
                        pair=frame["anatomy"],
                        protocol=frame["protocol"],
                        V_10k=frame["V_10k"],
                        V_100k=frame["V_100k"],
                        V_ref_10k=frame["V_ref_10k"],
                        V_ref_100k=frame["V_ref_100k"],
                        scanning=scanning,
                        input_rel_order=frame["input_rel_order"],
                        contact_fault=frame["contact_fault"],
                        frame_meta=frame_meta,
                    )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            result["telemetry"]["desktop_cpu_infer_ms"] = round(elapsed_ms, 3)
            result["telemetry"]["timing_scope"] = "DESKTOP_CPU_TIMING_ONLY"
            result["source"] = frame_meta
            self._send_json(HTTPStatus.OK, result)
            return

        source_id = payload.get("source_id")
        if source_id is not None and (not isinstance(source_id, str) or not source_id.strip()):
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "INVALID_SOURCE_ID",
                "Field 'source_id' must be a non-empty string.",
            )
            return
        frame_index = payload.get("frame_index")
        if frame_index is not None and (isinstance(frame_index, bool) or not isinstance(frame_index, int)):
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "INVALID_FRAME_INDEX",
                "Field 'frame_index' must be an integer.",
            )
            return
        split_filter = payload.get("split_filter")
        if split_filter is not None and (
            not isinstance(split_filter, str) or split_filter not in ALLOWED_SPLIT_FILTERS
        ):
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "INVALID_SPLIT_FILTER",
                f"split_filter must be one of {ALLOWED_SPLIT_FILTERS}.",
            )
            return

        try:
            with state.lock:
                frame_data = state.registry.resolve_frame(
                    source_id=source_id.strip() if isinstance(source_id, str) else None,
                    frame_index=frame_index,
                    split_filter=split_filter,
                )
        except KeyError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, "SOURCE_NOT_FOUND", str(exc))
            return
        except (IndexError, ValueError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "INVALID_FRAME_REQUEST", str(exc))
            return

        meta = frame_data.to_meta()
        if demo_override is not None:
            result = map_runtime_state(
                pair=frame_data.anatomy,
                protocol=frame_data.protocol,
                scanning=scanning,
                invalid_cal_code="DEMO_INVALID_CAL" if demo_override == "invalid_cal" else None,
                sensor_fault_code="DEMO_CONTACT_FAULT" if demo_override == "fault" else None,
                extra_telemetry={
                    **meta,
                    "demo_override": True,
                    "mockup_illustrative": True,
                    "demo_override_kind": demo_override,
                },
            )
        else:
            with state.lock:
                result = state.engine.infer_frame(
                    pair=frame_data.anatomy,
                    protocol=frame_data.protocol,
                    V_10k=frame_data.V_10k,
                    V_100k=frame_data.V_100k,
                    V_ref_10k=frame_data.V_ref_10k,
                    V_ref_100k=frame_data.V_ref_100k,
                    scanning=scanning,
                    input_rel_order=frame_data.input_rel_order,
                    contact_fault=frame_data.contact_fault,
                    frame_meta=meta,
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        result["telemetry"]["desktop_cpu_infer_ms"] = round(elapsed_ms, 3)
        result["telemetry"]["timing_scope"] = "DESKTOP_CPU_TIMING_ONLY"
        result["source"] = meta
        self._send_json(HTTPStatus.OK, result)

    def _serve_font(self) -> None:
        font_path = self.server.app_state.font_path
        if font_path.parent != APP_DIR.resolve() or font_path.name != "Pix32.ttf":
            self._send_error_json(HTTPStatus.FORBIDDEN, "FORBIDDEN", "Font path rejected.")
            return
        if not font_path.is_file():
            self._send_error_json(
                HTTPStatus.NOT_FOUND,
                "FONT_NOT_FOUND",
                "Local App/Pix32.ttf is not present.",
            )
            return
        data = font_path.read_bytes()
        self._send_bytes(
            HTTPStatus.OK,
            data,
            "font/ttf",
            cache_control="public, max-age=3600",
        )

    def _serve_static(self, url_path: str) -> None:
        frontend_dir = self.server.app_state.frontend_dir
        rel = "index.html" if url_path in ("/", "") else url_path.lstrip("/")
        if rel.startswith("assets/"):
            self._send_error_json(HTTPStatus.NOT_FOUND, "NOT_FOUND", "Asset not found.")
            return

        candidate = (frontend_dir / rel).resolve()
        try:
            candidate.relative_to(frontend_dir)
        except ValueError:
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "PATH_TRAVERSAL_BLOCKED",
                "Blocked path outside frontend root.",
            )
            return

        if not candidate.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, "NOT_FOUND", "Resource not found.")
            return

        ext = candidate.suffix.lower()
        content_type = ALLOWED_STATIC_MIME.get(ext) or mimetypes.guess_type(candidate.name)[0]
        if not content_type or ext not in ALLOWED_STATIC_MIME:
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "FILE_TYPE_BLOCKED",
                "Static file type is not allowlisted.",
            )
            return

        data = candidate.read_bytes()
        self._send_bytes(HTTPStatus.OK, data, content_type, cache_control="no-cache")


def create_server(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    cache_dir: Optional[Path | str] = None,
    data_dir: Optional[Path] = None,
    frontend_dir: Optional[Path] = None,
    font_path: Optional[Path] = None,
    quiet: bool = False,
) -> QuickEITHTTPServer:
    """Create a localhost-only `QuickEITHTTPServer` instance."""
    if host != "127.0.0.1":
        raise ValueError("Server must bind strictly to 127.0.0.1 (localhost-only)")

    engine = InferenceEngine(cache_dir=cache_dir)
    upload_dir = (engine.cache_dir / "uploads").resolve()
    registry = SourceRegistry(data_dir=data_dir, upload_dir=upload_dir)
    state = AppState(
        engine=engine,
        registry=registry,
        frontend_dir=frontend_dir,
        font_path=font_path,
    )
    httpd = QuickEITHTTPServer((host, int(port)), state)
    httpd.quiet = bool(quiet)  # type: ignore[attr-defined]
    return httpd


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the QUICK-EIT v6 localhost prototype server.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Must stay 127.0.0.1 (localhost-only).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="TCP port (default: 8000).")
    parser.add_argument("--cache-dir", default=None, help="Optional override for model bundle cache dir.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-request access logs.")
    args = parser.parse_args()

    httpd = create_server(
        host=args.host,
        port=args.port,
        cache_dir=args.cache_dir,
        quiet=args.quiet,
    )
    actual_port = httpd.server_address[1]
    print(f"QUICK-EIT prototype server listening on http://127.0.0.1:{actual_port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down QUICK-EIT prototype server.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
