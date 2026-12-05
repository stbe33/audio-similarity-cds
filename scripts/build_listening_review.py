#!/usr/bin/env python3
"""Create a local listening worksheet. Human ratings remain pending."""

import argparse
import html
import json
import os
from pathlib import Path
import random
from audio_similarity.config import Config
from audio_similarity.data.metadata import load_autotagging_tsv


def build(report_path, config_path, out, count=12):
    report = json.loads(Path(report_path).read_text())
    cfg = Config.load(config_path)
    tracks = load_autotagging_tsv(Path(cfg.paths.metadata_dir) / "autotagging.tsv")
    rankings = report["results"]["different_artist"]["rankings"]
    rng = random.Random(42)
    keys = sorted(rankings)
    rng.shuffle(keys)
    # Prefer varied query genres; every method uses the same sampled queries.
    selected = []
    seen = set()
    for key in keys:
        genres = tuple(sorted(tracks[key].tags_in("genre")))
        if genres in seen:
            continue
        seen.add(genres)
        selected.append(key)
        if len(selected) == count:
            break
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def player(key):
        source = Path(cfg.paths.raw_audio_dir) / tracks[key].path
        url = html.escape(
            os.path.relpath(source.resolve(), out.parent.resolve()), quote=True
        )
        return f'<audio controls preload="none" src="{url}"></audio>'

    sections = []
    mapping = {}
    for number, key in enumerate(selected, 1):
        methods = list(rankings[key])
        rng.shuffle(methods)
        rows = []
        for label, method in zip("ABC", methods):
            candidates = rankings[key][method][:3]
            mapping[f"{number}-{label}"] = {
                "query": key,
                "method": method,
                "candidates": candidates,
            }
            players = "".join(
                f"<li>{player(candidate)}</li>" for candidate in candidates
            )
            rows.append(
                f'<div class="set"><h3>Set {label}</h3><ol>{players}</ol><label>Overall sonic similarity <select data-id="{number}-{label}"><option value="">Unrated</option><option>1 — poor</option><option>2</option><option>3 — mixed</option><option>4</option><option>5 — strong</option></select></label></div>'
            )
        sections.append(
            f'<section><h2>Query {number}</h2>{player(key)}<div class="sets">'
            + "".join(rows)
            + '</div><label>Notes <textarea data-id="notes-'
            + str(number)
            + '"></textarea></label></section>'
        )
    document = (
        """<!doctype html><html lang="en"><meta charset="utf-8"><title>Music similarity listening review</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto;padding:20px;background:#f5f4ef;color:#20251e}section{background:white;border:1px solid #ddd;padding:24px;margin:24px 0}audio{max-width:100%;width:290px}.sets{display:flex;gap:24px;flex-wrap:wrap}.set{flex:1;min-width:280px}li{margin:12px 0}select,textarea,button{font:inherit;padding:8px}textarea{display:block;width:90%}button{position:sticky;top:10px;background:#243d30;color:white;border:0}</style><h1>Music similarity listening review</h1><p>Listen to each query and its three candidate sets. Rate how similar they sound in instrumentation, mood, rhythm, and production. Set order is randomized; artist matches are excluded. Players contain full tracks; listen to roughly 30 seconds and seek as needed. No ratings have been supplied yet.</p><p>Rate the set as a whole from 1 (poor) to 5 (strong), and note standout matches or failures. Avoid using genre tags as the answer. Your ratings are saved only when you download the JSON.</p><button id="save">Download ratings</button>"""
        + "".join(sections)
        + """<details><summary>Reveal methods after rating</summary><pre>"""
        + html.escape(json.dumps(mapping, indent=2))
        + """</pre></details><script>document.getElementById('save').onclick=()=>{const ratings={};document.querySelectorAll('[data-id]').forEach(e=>ratings[e.dataset.id]=e.value);const data={ratings,mapping:MAPPING,created:new Date().toISOString()};const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));a.download='listening-ratings.json';a.click();URL.revokeObjectURL(a.href)}</script></html>"""
    )
    document = document.replace("mapping:MAPPING", "mapping:" + json.dumps(mapping))
    out.write_text(document)
    return selected


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report", required=True)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", default="embeddings/general/listening-review.html")
    a = p.parse_args()
    print(build(a.report, a.config, a.out))
