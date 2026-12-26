"""Fetch open-access primary dielectric & brain pathology bioimpedance literature."""
from __future__ import annotations

import ssl
import urllib.error
import urllib.request
from pathlib import Path

CACHE_DIR = Path("eit_audit/stage3b_explore_fdeit/lit_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    ("gabriel_1996c_pmb41.pdf", "https://mriquestions.com/uploads/3/4/5/7/34572113/s_gabriel_1996_phys._med._biol._41_003.pdf"),
    ("gabriel_1996_ada309764.pdf", "https://apps.dtic.mil/sti/pdfs/ADA309764.pdf"),
    ("yang_2017_sensors_17_791.pdf", "https://www.mdpi.com/1424-8220/17/4/791/pdf"),
    ("yang_2017_sensors_17_791.html", "https://www.mdpi.com/1424-8220/17/4/791"),
]

MAX_BYTES = 12 * 1024 * 1024
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
}

def main() -> None:
    ctx = ssl.create_default_context()
    total = 0
    for fname, url in TARGETS:
        out = CACHE_DIR / fname
        req = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=25, context=ctx) as resp:
                ct = resp.headers.get("Content-Type", "")
                data = resp.read(MAX_BYTES + 1)
                if len(data) > MAX_BYTES:
                    print(f"SKIP_SIZE {fname}: > {MAX_BYTES} bytes (ct={ct})")
                    continue
                out.write_bytes(data)
                total += len(data)
                head = data[:12]
                print(f"OK {fname}: {len(data)} B, ct={ct}, magic={head!r}")
        except urllib.error.HTTPError as e:
            print(f"HTTP_ERR {fname}: {e.code} {e.reason}")
        except Exception as e:
            print(f"ERR {fname}: {type(e).__name__}: {e}")
    print(f"Total downloaded: {total} B ({total/1e6:.2f} MB SI)")

if __name__ == "__main__":
    main()
