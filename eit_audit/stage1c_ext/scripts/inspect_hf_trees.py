#!/usr/bin/env python3
"""Inspect file trees and READMEs (<=64KB) for candidate HF repos (no payload downloads)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

OUT = Path("eit_audit/stage1c_ext/raw_hf/trees")
REPOS = [
    "hongxi/eit_ct",
    "cocoaholic/eitdataset",
    "g19-f/Group_15_impedance_images",
    "haydar175/Plants-bioimpedance-stress",
]
UA = {"User-Agent": "EIT-Project-Stage1CA-MetadataAudit/1.0"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for repo in REPOS:
        info: dict = {"repo": repo}
        for key, url in [
            ("tree", f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"),
            ("meta", f"https://huggingface.co/api/datasets/{repo}"),
        ]:
            try:
                req = urllib.request.Request(url, headers=UA)
                with urllib.request.urlopen(req, timeout=20) as r:
                    info[key] = json.loads(r.read().decode("utf-8", "replace"))
                    info[f"{key}_status"] = r.status
            except urllib.error.HTTPError as e:
                info[key] = None
                info[f"{key}_status"] = e.code
                info[f"{key}_err"] = e.read().decode("utf-8", "replace")[:300]
            except Exception as e:
                info[key] = None
                info[f"{key}_err"] = repr(e)
            time.sleep(0.4)

        gated = (info.get("meta") or {}).get("gated")
        if not gated:
            try:
                url = f"https://huggingface.co/datasets/{repo}/raw/main/README.md"
                req = urllib.request.Request(url, headers=UA)
                with urllib.request.urlopen(req, timeout=20) as r:
                    info["readme_status"] = r.status
                    info["readme_text"] = r.read(65536).decode("utf-8", "replace")
            except urllib.error.HTTPError as e:
                info["readme_status"] = e.code
            except Exception as e:
                info["readme_err"] = repr(e)
        else:
            info["readme_status"] = "SKIPPED_GATED"

        safe = repo.replace("/", "__")
        (OUT / f"{safe}.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        tree = info.get("tree") if isinstance(info.get("tree"), list) else []
        files = [x for x in tree if x.get("type") == "file"]
        tbytes = sum((x.get("size") or 0) for x in files)
        sample = [x.get("path") for x in files[:8]]
        meta_st = info.get("meta_status")
        tree_st = info.get("tree_status")
        rd_st = info.get("readme_status")
        print(
            f"{repo} | gated={gated} | meta={meta_st} | tree={tree_st} | "
            f"nfiles={len(files)} | bytes={tbytes} | readme={rd_st} | sample={sample}",
            flush=True,
        )
        time.sleep(0.4)


if __name__ == "__main__":
    main()
