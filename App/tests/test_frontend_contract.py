"""Static contract checks linking `App/frontend/` to the locked v6 FigCraft design."""

from __future__ import annotations

import json
import re
import unittest
import zipfile
from html.parser import HTMLParser

from App.backend.constants import APP_DIR


class _ChassisTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.depth = 0
        self.in_chassis = False
        self.in_button = False
        self.chassis_texts: list[str] = []
        self.button_texts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if attr_map.get("id") == "chassis":
            self.in_chassis = True
            self.depth = 1
        elif self.in_chassis:
            self.depth += 1
        if self.in_chassis and attr_map.get("id") == "btn-start-stop":
            self.in_button = True

    def handle_endtag(self, tag: str) -> None:
        if self.in_chassis:
            if tag == "button" and self.in_button:
                self.in_button = False
            self.depth -= 1
            if self.depth == 0:
                self.in_chassis = False

    def handle_data(self, data: str) -> None:
        if not self.in_chassis:
            return
        txt = data.strip()
        if not txt:
            return
        self.chassis_texts.append(txt)
        if self.in_button:
            self.button_texts.append(txt)


class TestFrontendLockedV6Contract(unittest.TestCase):
    def test_css_variables_match_figcraft_document(self) -> None:
        figcraft_path = APP_DIR / "design" / "quick-eit-base-layout.figcraft"
        with zipfile.ZipFile(figcraft_path, "r") as zf:
            doc = json.loads(zf.read("document.json").decode("utf-8"))

        expected_vars: dict[str, str] = {}
        raw_vars = doc.get("variables", {})
        var_list = raw_vars.get("variables", []) if isinstance(raw_vars, dict) else raw_vars
        for var in var_list:
            web_name = (var.get("codeSyntax") or {}).get("WEB")
            if not web_name:
                continue
            vals = var.get("valuesByMode") or var.get("values") or {}
            first_entry = next(iter(vals.values()), None)
            if isinstance(first_entry, dict) and "value" in first_entry:
                val_type = first_entry.get("type")
                first_val = first_entry["value"]
            else:
                val_type = var.get("resolvedType")
                first_val = first_entry
            if val_type == "color" and isinstance(first_val, dict) and {"r", "g", "b"}.issubset(first_val.keys()):
                hex_val = "#{:02X}{:02X}{:02X}".format(
                    round(float(first_val["r"]) * 255),
                    round(float(first_val["g"]) * 255),
                    round(float(first_val["b"]) * 255),
                )
                expected_vars[web_name] = hex_val
            elif val_type == "number" and isinstance(first_val, (int, float)):
                expected_vars[web_name] = (
                    f"{int(round(first_val))}px" if float(first_val).is_integer() else f"{first_val}px"
                )

        self.assertEqual(len(expected_vars), 27)
        css_text = (APP_DIR / "frontend" / "tokens.css").read_text(encoding="utf-8")
        defined_vars = dict(re.findall(r"(--[a-z0-9-]+)\s*:\s*([^;]+);", css_text))
        for name, expected in expected_vars.items():
            with self.subTest(var=name):
                self.assertIn(name, defined_vars)
                self.assertEqual(defined_vars[name].strip().upper(), expected.upper())

    def test_chassis_copy_icon_only_button_and_signal_label(self) -> None:
        html_text = (APP_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
        js_text = (APP_DIR / "frontend" / "app.js").read_text(encoding="utf-8")
        css_text = (APP_DIR / "frontend" / "tokens.css").read_text(encoding="utf-8")

        for fname, content in (("index.html", html_text), ("app.js", js_text), ("tokens.css", css_text)):
            self.assertNotIn("SIGNAL vs LIMIT", content, f"Stale label found in {fname}")

        parser = _ChassisTextExtractor()
        parser.feed(html_text)
        joined = " | ".join(parser.chassis_texts)
        self.assertIn("PROTOTYPE · NON-CLINICAL", joined)
        self.assertIn("SIGNAL", joined)
        self.assertIn("Orientation unverified", joined)
        self.assertEqual(parser.button_texts, [], "Button/StartStop must be icon-only")
        for txt in parser.chassis_texts:
            self.assertFalse(
                any(ch in ("g", "p", "q") for ch in txt),
                f"Lowercase g/p/q found inside chassis static text: {txt!r}",
            )


if __name__ == "__main__":
    unittest.main()
