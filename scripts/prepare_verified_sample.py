#!/usr/bin/env python3
"""Verify complete official shards, copy tagged audio safely, sample by genre.

Download raw_30s/audio-low shards first; supply official checksum manifests.
No tar paths are extracted directly. Only metadata-listed paths are written.
"""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from audio_similarity.data.metadata import load_autotagging_tsv
from audio_similarity.data.subset import stratified_sample


def checksums(path):
    return {
        row.split()[1]: row.split()[0]
        for row in Path(path).read_text().splitlines()
        if row.strip()
    }


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(
    shards, tar_checks, track_checks, n=1000, seed=42, verify_all_members=False
):
    tracks = load_autotagging_tsv("data/metadata/autotagging.tsv")
    by_path = {m.path: key for key, m in tracks.items()}
    available = {}
    provenance = {}
    archive_integrity = {}
    for archive in sorted(map(Path, shards)):
        actual = sha256(archive)
        matches = actual == tar_checks[archive.name]
        if not matches and not verify_all_members:
            raise ValueError(f"Archive checksum mismatch: {archive}")
        seen = set()
        with tarfile.open(archive, "r|") as tar:
            for member in tar:
                original = member.name.removeprefix("./")
                path = original.replace(".low.mp3", ".mp3")
                if not member.isfile() or original not in track_checks:
                    continue
                content = tar.extractfile(member).read()
                digest = hashlib.sha256(content).hexdigest()
                if digest != track_checks[original]:
                    raise ValueError(f"Track checksum mismatch: {original}")
                seen.add(original)
                if path not in by_path:
                    continue
                key = by_path[path]
                available[key] = tracks[key]
                destination = Path("data/raw") / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists() or sha256(destination) != digest:
                    destination.write_bytes(content)
                provenance[key] = {
                    "archive": archive.name,
                    "member": original,
                    "sha256": digest,
                }
        if not matches:
            # A mismatching container is acceptable only if every official
            # audio member is present exactly as specified by its SHA-256.
            prefix = archive.name.rsplit("-", 1)[-1].removesuffix(".tar") + "/"
            expected = {name for name in track_checks if name.startswith(prefix)}
            if not expected or seen != expected:
                raise ValueError(f"Incomplete member verification: {archive}")
        archive_integrity[archive.name] = {
            "expected_sha256": tar_checks[archive.name],
            "observed_sha256": actual,
            "archive_matches": matches,
            "verified_members": len(seen),
            "verification": (
                "archive and per-track hashes"
                if matches
                else "complete official member set and per-track hashes; container mismatch retained"
            ),
        }
        print(archive.name, len(available), "tagged tracks available", flush=True)
    # Exclude untagged-genre tracks rather than treating them as a genre stratum.
    eligible = {k: v for k, v in sorted(available.items()) if v.tags_in("genre")}
    selected = stratified_sample(eligible, n, seed=seed)
    if len(selected) < n:
        raise ValueError(f"Only {len(selected)} eligible tracks; requested {n}")
    Path("data/subset-1000.txt").write_text("\n".join(selected) + "\n")
    manifest = {
        "seed": seed,
        "requested": n,
        "eligible": len(eligible),
        "sampling": "round robin across lexically first genre tag; seeded shuffle within stratum",
        "source": "MTG-Jamendo raw_30s/audio-low; full tracks (duration checked by decoding)",
        "metadata_sha256": sha256("data/metadata/autotagging.tsv"),
        "archives": archive_integrity,
        "tracks": {k: provenance[k] for k in selected},
    }
    Path("data/sample-1000-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("shards", nargs="+")
    p.add_argument("--tar-checks", required=True)
    p.add_argument("--track-checks", required=True)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument(
        "--verify-all-members",
        action="store_true",
        help="For a container hash mismatch, require complete official member coverage and every member hash instead",
    )
    a = p.parse_args()
    prepare(
        a.shards,
        checksums(a.tar_checks),
        checksums(a.track_checks),
        a.n,
        verify_all_members=a.verify_all_members,
    )
