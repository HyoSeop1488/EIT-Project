"""HTTP API integration tests for `App/backend/server.py` bound to `127.0.0.1`."""

from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from App.backend.constants import ERR_CACHE_MISSING, MAX_UPLOAD_BYTES, STATE_INVALID_CAL, STATE_SENSOR_FAULT, STATE_STANDBY
from App.backend.server import create_server


def _assert_no_local_paths(test: unittest.TestCase, text: str) -> None:
    forbidden = (
        "/" + "home/",
        "/" + "Users/",
        "C:" + "\\Users\\",
    )
    for bad in forbidden:
        test.assertNotIn(bad, text, f"Unexpected local path fragment {bad!r} leaked in API output")


def _encode_multipart(
    field_name: str,
    filename: str,
    file_bytes: bytes,
    *,
    content_type: str = "application/octet-stream",
    extra_fields: Optional[Dict[str, str]] = None,
) -> Tuple[bytes, str]:
    boundary = "----QuickEITTestBoundary7MA4YWxkTrZu0gW"
    parts = []
    if extra_fields:
        for k, v in extra_fields.items():
            parts.append(
                (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
                    f"{v}\r\n"
                ).encode("utf-8")
            )
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class TestQuickEITServerAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.httpd = create_server(host="127.0.0.1", port=0, quiet=True)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)

    def _req(
        self,
        method: str,
        path: str,
        *,
        body: Optional[bytes] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            raw = resp.read()
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, hdrs, raw
        finally:
            conn.close()

    def _req_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = (
            {"Content-Type": "application/json", "Content-Length": str(len(body))}
            if body is not None
            else {}
        )
        status, _, raw = self._req(method, path, body=body, headers=headers)
        txt = raw.decode("utf-8")
        _assert_no_local_paths(self, txt)
        return status, json.loads(txt)

    def test_reject_non_localhost_host(self) -> None:
        with self.assertRaises(ValueError):
            create_server(host="0.0.0.0", port=0, quiet=True)

    def test_health_and_sources(self) -> None:
        status, health = self._req_json("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["cache_ready_count"], 10)
        self.assertEqual(health["cache_total"], 10)
        self.assertIn("SIMULATED_INT8_EVAL", health["scope_tags"])
        self.assertIn("1,716 B", health["footprint"])

        s_status, sources = self._req_json("GET", "/api/sources")
        self.assertEqual(s_status, 200)
        self.assertEqual(len(sources["sources"]), 10)
        self.assertTrue(all(s["cache_status"] == "ready" for s in sources["sources"]))

    def test_source_select_and_errors(self) -> None:
        status, res = self._req_json(
            "POST",
            "/api/source/select",
            {"source_id": "cranial_ring:opp_unique_d8", "split_filter": "test"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(res["source"]["ta2_label"], "REGIO CRANII")

        s_bad, _ = self._req_json("POST", "/api/source/select", {"source_id": "nonexistent:skip5_d6"})
        self.assertEqual(s_bad, 404)

        s_split, _ = self._req_json(
            "POST",
            "/api/source/select",
            {"source_id": "thigh_ring:skip5_d6", "split_filter": "invalid"},
        )
        self.assertEqual(s_split, 400)

    def test_infer_standby_real_frame_and_demo_overrides(self) -> None:
        s0, r0 = self._req_json(
            "POST",
            "/api/infer",
            {"source_id": "thigh_ring:skip5_d6", "frame_index": 0, "scanning": False},
        )
        self.assertEqual(s0, 200)
        self.assertEqual(r0["state"], STATE_STANDBY)
        self.assertEqual(r0["display"]["signal_label"], "SIGNAL")
        self.assertEqual(r0["telemetry"]["timing_scope"], "DESKTOP_CPU_TIMING_ONLY")

        s1, r1 = self._req_json(
            "POST",
            "/api/infer",
            {"source_id": "thigh_ring:skip5_d6", "frame_index": 0, "scanning": True},
        )
        self.assertEqual(s1, 200)
        self.assertNotIn(r1["state"], (STATE_INVALID_CAL, STATE_SENSOR_FAULT))
        self.assertIn("delta_l", r1["telemetry"])
        self.assertIsNotNone(r1["telemetry"]["p_bin"])

        sf, rf = self._req_json(
            "POST",
            "/api/infer",
            {"source_id": "thigh_ring:skip5_d6", "scanning": True, "demo_override": "fault"},
        )
        self.assertEqual(sf, 200)
        self.assertEqual(rf["state"], STATE_SENSOR_FAULT)
        self.assertTrue(rf["telemetry"]["mockup_illustrative"])

        si, ri = self._req_json(
            "POST",
            "/api/infer",
            {"source_id": "thigh_ring:skip5_d6", "scanning": True, "demo_override": "invalid_cal"},
        )
        self.assertEqual(si, 200)
        self.assertEqual(ri["state"], STATE_INVALID_CAL)
        self.assertTrue(ri["telemetry"]["mockup_illustrative"])

    def test_static_assets_and_pix32_font(self) -> None:
        for path, mime_prefix in (
            ("/", "text/html"),
            ("/tokens.css", "text/css"),
            ("/app.js", "application/javascript"),
            ("/assets/Pix32.ttf", "font/ttf"),
        ):
            with self.subTest(path=path):
                status, hdrs, raw = self._req("GET", path)
                self.assertEqual(status, 200)
                self.assertTrue(hdrs.get("content-type", "").startswith(mime_prefix))
                self.assertGreater(len(raw), 100)

    def test_path_traversal_blocked(self) -> None:
        for bad_path in (
            "/../AGENTS.md",
            "/%2e%2e/AGENTS.md",
            "/%252e%252e/AGENTS.md",
            "/assets/../../AGENTS.md",
            "/tokens.css%5c..%5c..%5cAGENTS.md",
        ):
            with self.subTest(path=bad_path):
                status, _, raw = self._req("GET", bad_path)
                self.assertIn(status, (403, 404))
                self.assertNotIn(b"AGENTS.md", raw)

    def test_upload_endpoint_validation_and_413_411(self) -> None:
        # Missing Content-Length -> 411 (use raw putrequest so http.client doesn't inject Content-Length: 0)
        conn_411 = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn_411.putrequest("POST", "/api/source/upload")
            conn_411.putheader("Content-Type", "application/json")
            conn_411.endheaders()
            resp_411 = conn_411.getresponse()
            resp_411.read()
            self.assertEqual(resp_411.status, 411)
        finally:
            conn_411.close()

        # Oversized Content-Length header -> 413
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.putrequest("POST", "/api/source/upload")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(MAX_UPLOAD_BYTES + 512 * 1024))
            conn.endheaders()
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 413)
        finally:
            conn.close()

        # Excluded filename via multipart -> 400
        body_bad, ctype_bad = _encode_multipart("file", "breast_planar.npz", b"dummy")
        s_bad, _, raw_bad = self._req(
            "POST",
            "/api/source/upload",
            body=body_bad,
            headers={"Content-Type": ctype_bad, "Content-Length": str(len(body_bad))},
        )
        self.assertEqual(s_bad, 400)
        self.assertEqual(json.loads(raw_bad.decode("utf-8"))["error"]["code"], "EXCLUDED_SCOPE")

        # Valid inline JSON single-frame upload -> 201
        arr = [1.0 + 0.001 * i for i in range(96)]
        good_json = json.dumps(
            {
                "protocol": "opp_unique_d8",
                "anatomy": "thigh_ring",
                "V_10k": {"real": arr, "imag": [0.0] * 96},
                "V_100k": {"real": arr, "imag": [0.0] * 96},
                "V_ref_10k": {"real": arr, "imag": [0.0] * 96},
                "V_ref_100k": {"real": arr, "imag": [0.0] * 96},
            }
        ).encode("utf-8")
        body_ok, ctype_ok = _encode_multipart("file", "valid_frame.json", good_json, content_type="application/json")
        s_ok, _, raw_ok = self._req(
            "POST",
            "/api/source/upload",
            body=body_ok,
            headers={"Content-Type": ctype_ok, "Content-Length": str(len(body_ok))},
        )
        self.assertEqual(s_ok, 201)
        ok_data = json.loads(raw_ok.decode("utf-8"))
        self.assertEqual(ok_data["source"]["kind"], "upload")
        self.assertEqual(ok_data["active_split_filter"], "all")

    def test_cache_missing_returns_invalid_cal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_httpd = create_server(host="127.0.0.1", port=0, cache_dir=Path(tmp), quiet=True)
            t = threading.Thread(target=empty_httpd.serve_forever, daemon=True)
            t.start()
            try:
                port = empty_httpd.server_address[1]
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                try:
                    conn.request("GET", "/api/health")
                    h_resp = conn.getresponse()
                    h_data = json.loads(h_resp.read().decode("utf-8"))
                    self.assertEqual(h_resp.status, 200)
                    self.assertEqual(h_data["cache_ready_count"], 0)

                    body = json.dumps({"source_id": "thigh_ring:skip5_d6", "frame_index": 0, "scanning": True}).encode("utf-8")
                    conn.request("POST", "/api/infer", body=body, headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
                    i_resp = conn.getresponse()
                    i_data = json.loads(i_resp.read().decode("utf-8"))
                    self.assertEqual(i_resp.status, 200)
                    self.assertEqual(i_data["state"], STATE_INVALID_CAL)
                    self.assertEqual(i_data["telemetry"]["error_code"], ERR_CACHE_MISSING)
                finally:
                    conn.close()
            finally:
                empty_httpd.shutdown()
                empty_httpd.server_close()
                t.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
