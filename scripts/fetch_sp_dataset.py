"""Fetch Spicy Lyrics syllable-level timings for the local song library.

Spicy's API is keyed by Spotify track id, so each song is matched through
Spotify's anonymous web search (same flow the PulseSync add-on uses).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

EMBED_URL = "https://open.spotify.com/embed/track/4uLU6hMCjMI75M1A2tKUQC"
PATHFINDER_URL = "https://api-partner.spotify.com/pathfinder/v1/query"
SEARCH_SHA256 = "eff59fa0a3d026b88b56fddbcf4bdfa16a186b8175a5c1a358c072e053c2e5b0"
SPICY_API = "https://api.spicylyrics.org/v1/lyrics/"
SPICY_KEY = os.environ.get("SPICY_KEY", "")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0 Safari/537.36"
NEXT_DATA = re.compile(r'<script[^>]*id=["\']__NEXT_DATA__["\'][^>]*>([\s\S]*?)</script>', re.I)
MAX_DURATION_DELTA_MS = 3000
MIN_SCORE = 4


def get(url: str, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return resp.read()


def probe(path: Path) -> dict:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:format_tags=title,artist",
         "-of", "json", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    try:
        fmt = json.loads(proc.stdout).get("format") or {}
    except json.JSONDecodeError:
        fmt = {}
    tags = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
    return {
        "title": tags.get("title") or path.stem,
        "artist": tags.get("artist") or "",
        "duration": float(fmt.get("duration") or 0.0),
    }


def normalize_title(value: str) -> str:
    return (
        value.lower()
        .replace("ё", "е")
        .replace("’", "")
        .replace("'", "")
        .replace("[", " ")
        .replace("]", " ")
        .replace("(", " ")
        .replace(")", " ")
        .replace(" ", "")
    )


def similarity(a: str, b: str, equal: int, partial: int) -> int:
    if not a or not b:
        return 0
    if a == b:
        return equal
    return partial if a in b or b in a else 0


def spotify_session() -> str:
    html = get(EMBED_URL).decode("utf-8", "replace")
    match = NEXT_DATA.search(html)
    if not match:
        raise SystemExit("Spotify embed page has no __NEXT_DATA__")
    data = json.loads(match.group(1))
    return data["props"]["pageProps"]["state"]["settings"]["session"]["accessToken"]


def search(term: str, token: str) -> list[dict]:
    params = {
        "operationName": "searchDesktop",
        "variables": json.dumps(
            {
                "searchTerm": term,
                "offset": 0,
                "limit": 10,
                "numberOfTopResults": 5,
                "includeAudiobooks": False,
                "includePreReleases": True,
                "includeAlbumPreReleases": False,
                "includeAuthors": False,
                "includeEpisodeContentRatingsV2": False,
            },
            ensure_ascii=False,
        ),
        "extensions": json.dumps({"persistedQuery": {"version": 1, "sha256Hash": SEARCH_SHA256}}),
    }
    url = PATHFINDER_URL + "?" + urllib.parse.urlencode(params)
    payload = json.loads(get(url, {"Authorization": f"Bearer {token}", "app-platform": "WebPlayer"}))
    items = payload["data"]["searchV2"]["tracksV2"]["items"]
    out = []
    for entry in items:
        data = entry.get("item", {}).get("data", {})
        artists = [a.get("profile", {}).get("name", "") for a in data.get("artists", {}).get("items", [])]
        out.append(
            {
                "id": data.get("id"),
                "name": data.get("name"),
                "artists": artists,
                "duration_ms": data.get("duration", {}).get("totalMilliseconds"),
                "album": data.get("albumOfTrack", {}).get("name"),
            }
        )
    return out


def pick_candidate(meta: dict, items: list[dict]) -> dict | None:
    title = normalize_title(meta["title"])
    artist = normalize_title(meta["artist"])
    best: tuple[int, int, dict] | None = None
    for item in items:
        if not item.get("id"):
            continue
        delta = abs((item.get("duration_ms") or 0) - meta["duration"] * 1000)
        if meta["duration"] and delta > MAX_DURATION_DELTA_MS:
            continue
        name = normalize_title(item.get("name") or "")
        title_score = similarity(name, title, 3, 2)
        artist_score = 0
        for candidate in item.get("artists") or []:
            artist_score = max(artist_score, similarity(normalize_title(candidate), artist, 2, 1))
        score = title_score + artist_score
        if score < MIN_SCORE:
            continue
        if best is None or score > best[0] or (score == best[0] and delta < best[1]):
            best = (score, delta, item)
    return best[2] if best else None


def fetch_spicy(spotify_id: str) -> dict | None:
    if not SPICY_KEY:
        raise SystemExit(
            "Задайте переменную окружения SPICY_KEY — ключ API Spicy Lyrics. "
            "Например: SPICY_KEY=... python scripts/fetch_sp_dataset.py ..."
        )
    data = json.loads(
        get(SPICY_API + spotify_id, {"Authorization": f"Bearer {SPICY_KEY}", "Origin": "null"})
    )
    body = data.get("Body")
    return body if isinstance(body, dict) else None


def count_syllables(body: dict) -> tuple[int, int, int]:
    lines = body.get("Content") or []
    syllables = 0
    background = 0
    for line in lines:
        lead = line.get("Lead") or {}
        syllables += len(lead.get("Syllables") or [])
        background += len(line.get("Background") or [])
    return len(lines), syllables, background


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Spicy Lyrics timings for local songs")
    parser.add_argument("--manifest", default="data/songs/manifest.jsonl")
    parser.add_argument("--out-dir", default="data/sp_lyrics")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--artist", default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument("--duration", type=float, default=0.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.json"
    index: dict = {}
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))

    songs: dict[str, str] = {}
    if args.artist and args.title:
        songs[f"query:{args.artist} - {args.title}"] = ""
    else:
        for line in Path(args.manifest).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("song_audio"):
                songs.setdefault(row["song_audio"], row.get("voice", ""))
    audio_paths = sorted(songs)[: args.limit] if args.limit else sorted(songs)

    token = spotify_session()
    found = 0
    for i, audio_path in enumerate(audio_paths, 1):
        entry = index.get(audio_path)
        if entry and entry.get("spotify_id") and (out_dir / f"{entry['spotify_id']}.json").exists():
            print(f"[{i}/{len(audio_paths)}] cached: {Path(audio_path).name}")
            found += 1
            continue
        if audio_path.startswith("query:"):
            meta = {"title": args.title, "artist": args.artist, "duration": args.duration}
        else:
            meta = probe(Path(audio_path))
            if not meta["artist"]:
                voice = songs[audio_path]
                if " - " in voice:
                    meta["artist"], _, meta["title"] = voice.partition(" - ")
        print(f"[{i}/{len(audio_paths)}] {meta['artist']} - {meta['title']} ({meta['duration']:.0f}s)")
        try:
            items = search(f"{meta['artist']} {meta['title']}", token)
        except Exception as exc:  # noqa: BLE001 - keep going on search failures
            print(f"  spotify search failed: {exc}")
            continue
        item = pick_candidate(meta, items)
        if not item:
            print("  no spotify match")
            index[audio_path] = {"spotify_id": None, "title": meta["title"], "artist": meta["artist"]}
            continue
        spotify_id = item["id"]
        print(f"  spotify: {spotify_id} | {item['name']} - {', '.join(item['artists'])}")
        try:
            body = fetch_spicy(spotify_id)
        except Exception as exc:  # noqa: BLE001
            print(f"  spicy fetch failed: {exc}")
            continue
        if not body:
            print("  spicy: no body")
            index[audio_path] = {"spotify_id": spotify_id, "title": meta["title"], "artist": meta["artist"]}
            continue
        (out_dir / f"{spotify_id}.json").write_text(
            json.dumps(body, ensure_ascii=False), encoding="utf-8"
        )
        lines, syllables, background = count_syllables(body)
        print(f"  spicy: {body.get('Type')} | lines={lines} syllables={syllables} bg={background}")
        index[audio_path] = {
            "spotify_id": spotify_id,
            "title": item["name"],
            "artist": ", ".join(item["artists"]),
            "type": body.get("Type"),
            "lines": lines,
            "syllables": syllables,
            "background": background,
        }
        if syllables:
            found += 1
        time.sleep(0.4)

    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    total = len(audio_paths)
    print(f"with syllable lyrics: {found}/{total}")


if __name__ == "__main__":
    main()
