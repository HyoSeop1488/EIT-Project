"""Fetch companion open-access dielectric references: IFAC Gabriel Appendix C (CSF) & open PMC papers."""
from __future__ import annotations

import ssl
import urllib.error
import urllib.request
from pathlib import Path

CACHE_DIR = Path("eit_audit/stage3b_explore_fdeit/lit_cache")
TARGETS = [
    ("ifac_appendix_c.html", "https://niremf.ifac.cnr.it/docs/DIELECTRIC/AppendixC.html"),
    ("ifac_csf.html", "https://niremf.ifac.cnr.it/tissprop/htmlclie/htmlclie.php"),
    ("yang_2016_sensors_16_1942.pdf", "https://www.mdpi.com/1424-8220/16/11/1942/pdf"),
    ("yang_2017_plosone_contact.xml", "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0170563&type=manuscript"),
]
MAX_BYTES = 6 * 1024 * 1024
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
}

def main() -> None:
    ctx = ssl.create_default_context()
    for fname, url in TARGETS:
        out = CACHE_DIR / fname
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=20, context=ctx) as resp:
                data = resp.read(MAX_BYTES + 1)
                if len(data) > MAX_BYTES:
                    print(f"SKIP_SIZE {fname}")
                    continue
                out.write_bytes(data)
                print(f"OK {fname}: {len(data)} B, ct={resp.headers.get('Content-Type','')}, magic={data[:12]!r}")
        except Exception as e:
            print(f"ERR {fname}: {type(e).__name__}: {e}")

if __name__ == "__main__":
    main()
