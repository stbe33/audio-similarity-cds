#!/usr/bin/env python3
"""Resume official audio shards with bounded parallel ranges. Verify with prepare_verified_sample.py."""

import concurrent.futures
import requests
import shutil
import time
from pathlib import Path


def fetch_shard(number):
    name = f"raw_30s_audio-low-{number:02d}.tar"
    dest = Path("data/shards") / name
    url = "https://cdn.freesound.org/mtg-jamendo/raw_30s/audio-low/" + name
    r = requests.head(url, timeout=30)
    r.raise_for_status()
    size = int(r.headers["Content-Length"])
    start = dest.stat().st_size if dest.exists() else 0
    if start == size:
        return
    if start > size:
        raise ValueError(f"Local archive exceeds upstream size: {dest}")
    width = 64 * 1024 * 1024
    ranges = [
        (offset, min(offset + width, size) - 1) for offset in range(start, size, width)
    ]

    def part(pair):
        a, b = pair
        p = Path(str(dest) + f".part-{a}")
        if p.exists() and p.stat().st_size == b - a + 1:
            return p
        for attempt in range(6):
            try:
                with requests.get(
                    url + f"?part={a}&attempt={attempt}",
                    headers={"Range": f"bytes={a}-{b}"},
                    stream=True,
                    timeout=(30, 120),
                ) as response:
                    response.raise_for_status()
                    if (
                        response.status_code != 206
                        or response.headers.get("Content-Range")
                        != f"bytes {a}-{b}/{size}"
                    ):
                        raise ValueError("Invalid range response")
                    with p.open("wb") as f:
                        for chunk in response.iter_content(1024 * 1024):
                            f.write(chunk)
                if p.stat().st_size != b - a + 1:
                    raise ValueError("Incomplete range")
                print(name, a, b, "complete", flush=True)
                return p
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(min(30, 2**attempt))

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        parts = list(pool.map(part, ranges))
    with dest.open("ab") as out:
        for p in parts:
            with p.open("rb") as f:
                shutil.copyfileobj(f, out)
            p.unlink()
    print(name, "download complete", size, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", nargs="+", type=int)
    args = parser.parse_args()
    if any(n < 0 or n > 99 for n in args.shards):
        parser.error("shard IDs must be 0–99")
    Path("data/shards").mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch_shard, sorted(set(args.shards))))
