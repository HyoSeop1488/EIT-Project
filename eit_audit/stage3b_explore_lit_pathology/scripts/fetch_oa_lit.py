import os
import urllib.request

OUT_DIR = "eit_audit/stage3b_explore_lit_pathology/lit_cache"
MAX_TOTAL_BYTES = 14 * 1024 * 1024
MAX_SINGLE_BYTES = 6 * 1024 * 1024

TARGETS = [
    ("yang_2016_ncbi.xml", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC5134601&retmode=xml"),
    ("mikic_2024_ncbi.xml", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC10981464&retmode=xml"),
    ("lok_2023_ncbi.xml", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC9723310&retmode=xml"),
    ("mccann_2019_ncbi.xml", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC6708046&retmode=xml"),
    ("abboud_2021_abs.xml", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=34461294&retmode=xml"),
    ("latikka_2001_abs.xml", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=11419627&retmode=xml"),
    ("fuse_2015.pdf", "https://www.jstage.jst.go.jp/article/jbr/29/1/29_15/_pdf"),
    ("rasool_2023_landing.html", "https://epub.uni-regensburg.de/54718/"),
    ("yang_2016.pdf", "https://mdpi-res.com/d_attachment/sensors/sensors-16-01942/article_deploy/sensors-16-01942.pdf"),
    ("lei_2013_ncbi.xml", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC3792074&retmode=xml"),
]

os.makedirs(OUT_DIR, exist_ok=True)
total = sum(
    os.path.getsize(os.path.join(OUT_DIR, f))
    for f in os.listdir(OUT_DIR)
    if os.path.isfile(os.path.join(OUT_DIR, f))
)

headers = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "*/*",
}

for fname, url in TARGETS:
    dest = os.path.join(OUT_DIR, fname)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"SKIP {fname} ({os.path.getsize(dest)} B)")
        continue
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=12) as r:
            cl = r.headers.get("Content-Length")
            ctype = r.headers.get("Content-Type", "")
            if cl and int(cl) > MAX_SINGLE_BYTES:
                print(f"SKIP {fname} (Content-Length {cl} > {MAX_SINGLE_BYTES})")
                continue
            data = r.read(MAX_SINGLE_BYTES + 1)
            if len(data) > MAX_SINGLE_BYTES:
                print(f"SKIP {fname} (body > {MAX_SINGLE_BYTES})")
                continue
            if total + len(data) > MAX_TOTAL_BYTES:
                print(f"SKIP {fname} (budget exceeded)")
                continue
            head = data[:80].lstrip()
            if fname.endswith(".pdf") and not head.startswith(b"%PDF"):
                print(f"FAIL {fname}: not PDF (ctype={ctype}, head={head[:40]!r})")
                continue
            if fname.endswith(".xml") and not head.startswith(b"<"):
                print(f"FAIL {fname}: not XML (ctype={ctype}, head={head[:40]!r})")
                continue
            with open(dest, "wb") as fp:
                fp.write(data)
            total += len(data)
            print(f"OK   {fname}: {len(data)} B (ctype={ctype}, total={total} B)")
    except Exception as e:
        print(f"ERR  {fname}: {e}")

print(f"DONE total_bytes={total}")
