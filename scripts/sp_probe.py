"""Probe Spicy Lyrics API: resolve a Spotify track id and inspect timing granularity."""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request

EMBED_URL = "https://open.spotify.com/embed/track/4uLU6hMCjMI75M1A2tKUQC"
PATHFINDER_URL = "https://api-partner.spotify.com/pathfinder/v1/query"
SEARCH_SHA256 = "eff59fa0a3d026b88b56fddbcf4bdfa16a186b8175a5c1a358c072e053c2e5b0"
SPICY_API = "https://api.spicylyrics.org/v1/lyrics/"
SPICY_KEY = "sl_pk_32klmKAfIgnlV31Fwj5L0YFM0JzMIEi_RQCEhtGIcMA"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0 Safari/537.36"
NEXT_DATA = re.compile(r'<script[^>]*id=["\']__NEXT_DATA__["\'][^>]*>([\s\S]*?)</script>', re.I)


def get(url: str, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return resp.read()


def spotify_session() -> str:
    html = get(EMBED_URL).decode("utf-8", "replace")
    data = json.loads(NEXT_DATA.search(html).group(1))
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


def inspect(track_id: str) -> None:
    body = json.loads(get(SPICY_API + track_id, {"Authorization": f"Bearer {SPICY_KEY}"}))["Body"]
    print("body keys:", sorted(body.keys())[:15])
    print("type:", body.get("Type"), "source:", body.get("source"), "start:", body.get("StartTime"))
    content = body.get("Content") or []
    print("lines:", len(content))
    syllables = 0
    first = None
    for line in content:
        lead = line.get("Lead") or {}
        sy = lead.get("Syllables") or []
        syllables += len(sy)
        if first is None and sy:
            first = sy[0]
    print("syllables:", syllables)
    if first:
        print("first syllable:", {k: first.get(k) for k in ("Text", "StartTime", "EndTime", "IsPartOfWord")})
    if content:
        lead = content[0].get("Lead") or {}
        print("first line timing:", lead.get("StartTime"), lead.get("EndTime"), "bg groups:", len(content[0].get("Background") or []))


def main() -> None:
    token = spotify_session()
    items = search("Scally Milano Скам", token)
    for item in items[:5]:
        print(item["id"], item["name"], "-", ", ".join(item["artists"]), item["duration_ms"] // 1000, "s")
    candidates = [i for i in items if "scally" in " ".join(i["artists"]).lower()]
    if candidates:
        best = min(candidates, key=lambda i: abs((i["duration_ms"] or 0) - 154_000))
        print("chosen:", best["id"], best["name"])
        inspect(best["id"])


if __name__ == "__main__":
    main()
