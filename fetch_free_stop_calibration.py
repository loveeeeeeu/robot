#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按 stop_gesture_labels.csv 从 Pexels/Unsplash/Wikimedia 抓取免费样本图。"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import urllib.error
import urllib.request
from html import unescape
from pathlib import Path

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/122.0.0.0 Safari/537.36"
)


def fetch_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def fetch_bytes(url: str, timeout: int = 60, referer: str | None = None) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": UA,
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
            "Referer": referer or "https://www.google.com/",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def unsplash_photo_id(page_url: str) -> str | None:
    # .../photos/<slug>-<id>，id 通常是末段 11 位
    slug = page_url.rstrip("/").split("/")[-1]
    pid = slug.rsplit("-", 1)[-1]
    return pid if re.fullmatch(r"[A-Za-z0-9_-]{7,15}", pid) else None


def meta_content(html: str, prop: str) -> str | None:
    patterns = [
        rf'<meta[^>]+property=["\']{re.escape(prop)}["\'][^>]+content=["\']([^"\']+)["\']',
        rf'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']{re.escape(prop)}["\']',
        rf'<meta[^>]+name=["\']{re.escape(prop)}["\'][^>]+content=["\']([^"\']+)["\']',
    ]
    for pat in patterns:
        m = re.search(pat, html, flags=re.I)
        if m:
            return unescape(m.group(1))
    return None


def resolve_image_url(page_url: str) -> str:
    if "commons.wikimedia.org" in page_url and "/wiki/File:" in page_url:
        fname = page_url.split("/wiki/File:", 1)[1]
        return "https://commons.wikimedia.org/wiki/Special:FilePath/" + fname

    html = fetch_text(page_url)
    for key in ("og:image", "twitter:image", "og:image:secure_url"):
        val = meta_content(html, key)
        if val and val.startswith("http"):
            return val.split("?")[0] if "wikimedia" in page_url else val

    if "unsplash.com" in page_url:
        pid = unsplash_photo_id(page_url)
        if pid:
            # 公开下载入口；仍可能需页面 Referer
            return f"https://unsplash.com/photos/{pid}/download?force=true&w=1280"
        m = re.search(r'https://images\.unsplash\.com/[^"\']+', html)
        if m:
            return unescape(m.group(0))

    m = re.search(r'https://upload\.wikimedia\.org/[^"\']+\.(?:jpg|jpeg|png|webp)', html, flags=re.I)
    if m:
        return m.group(0)
    raise RuntimeError(f"no image url found for {page_url}")


def normalize_stop(value: str) -> str:
    v = (value or "").strip()
    if v in {"1", "0", "不确定"}:
        return v
    raise ValueError(f"invalid is_stop_gesture: {value}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", default="runs/clip_calibration/free_stock")
    parser.add_argument("--sleep", type=float, default=0.8)
    args = parser.parse_args()

    out = Path(args.out)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rows_in = list(csv.DictReader(Path(args.labels).open(encoding="utf-8-sig")))
    rows_out = []
    failures = []

    for row in rows_in:
        name = Path(row["image_path"]).name
        page = row["source_url"].strip()
        dst = img_dir / name
        status = "ok"
        try:
            if not dst.is_file() or dst.stat().st_size < 1000:
                image_url = resolve_image_url(page)
                data = fetch_bytes(image_url, referer=page)
                if len(data) < 1000:
                    raise RuntimeError("downloaded image too small")
                # 简单魔数校验，避免把 HTML/JSON 误存成图
                if not (data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:4] == b"RIFF"):
                    raise RuntimeError("response is not an image")
                dst.write_bytes(data)
                time.sleep(args.sleep)
            stop = normalize_stop(row["is_stop_gesture"])
            rows_out.append(
                {
                    "image": str(dst).replace("\\", "/"),
                    "has_person": int(row["has_person"]),
                    "is_stop_gesture": stop,
                    "source": "free_stock",
                    "notes": row.get("note", ""),
                    "source_url": page,
                }
            )
            print(f"OK {name}", flush=True)
        except Exception as exc:  # noqa: BLE001
            status = f"{type(exc).__name__}: {exc}"
            failures.append({"image": name, "url": page, "error": status})
            print(f"FAIL {name}: {status}", flush=True)

    # Calibration CSV: drop uncertain from supervised metrics file, keep separate list
    supervised = [r for r in rows_out if r["is_stop_gesture"] in {"0", "1"}]
    uncertain = [r for r in rows_out if r["is_stop_gesture"] == "不确定"]
    for r in supervised:
        r["is_stop_gesture"] = int(r["is_stop_gesture"])

    labels_path = out / "labels.csv"
    with labels_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["image", "has_person", "is_stop_gesture", "source", "notes", "source_url"],
        )
        w.writeheader()
        w.writerows(supervised)

    meta = {
        "n_input": len(rows_in),
        "n_downloaded": len(rows_out),
        "n_supervised": len(supervised),
        "n_uncertain": len(uncertain),
        "positives": sum(int(r["is_stop_gesture"]) for r in supervised),
        "negatives": sum(1 - int(r["is_stop_gesture"]) for r in supervised),
        "failures": failures,
        "uncertain": uncertain,
        "labels": str(labels_path).replace("\\", "/"),
    }
    (out / "download_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in meta if k != "uncertain"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
