"""Harvest the person and place links of the ArtEmpire documents (public JSON service, no login).

The document records were harvested on 2026-11-30 (RQ/data/raw/renascor_2026-11g/artempire). They carry no
sender, addressee or place. The site's own document page reads those from four more addresses, which this
script fetches the same way (one request per second, cached on disk, nothing behind a login):

    /api/_/documento/basic_info/<doc>                 dates and places of issue and of reception
    /api/_/persona_rol_pertenencia/_/doc/<doc>        persons of the document (tipo_atr_doc = Emisor / Destinatario / ...)
    /api/_/lugar/_/doc/<doc>                          places of the document
    /api/_/lugar/place_for_document/<doc>/<place>     one place of one document, with its point (GeoJSON), once per place (when the place is first seen)

Output: RQ/data/raw/renascor_2026-11g/artempire_links/files/. Letters ("Carta") are fetched first. A 401 / 403
answer stops the run: nothing is worked around.

    python3 -I scripts/artempire_links_harvest.py [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://artempire.cica.es/api"
RAW = Path(__file__).resolve().parents[2] / "RQ" / "data" / "raw" / "renascor_2026-11g"      # the raw harvest, next to this repository
SRC = RAW / "artempire" / "files"
OUT = RAW / "artempire_links"
UA = "research-harvester/0.1 (polite: one request per second)"
DELAY = 1.0
_last = 0.0


class Refused(Exception):
    pass


def get(url: str, rel: str) -> str:
    """Cached, polite GET. Three tries on network errors; 401 / 403 raise Refused."""
    global _last
    p = OUT / "files" / rel
    if p.exists():
        return p.read_text(encoding="utf-8")
    err: Exception | None = None
    for attempt in range(3):
        wait = DELAY - (time.time() - _last)
        if wait > 0:
            time.sleep(wait)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read().decode("utf-8")
            _last = time.time()
            json.loads(data)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(data, encoding="utf-8")
            tmp.replace(p)
            return data
        except urllib.error.HTTPError as e:
            _last = time.time()
            if e.code in (401, 403):
                raise Refused(f"{e.code} on {url}") from e
            err = e
        except Exception as e:  # noqa: BLE001
            _last = time.time()
            err = e
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed {url}: {err}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    docs = json.loads((SRC / "list.json").read_text(encoding="utf-8"))
    docs.sort(key=lambda d: (d.get("tipo") != "Carta", d["id_documento"]))
    if a.limit:
        docs = docs[: a.limit]
    failed: list[str] = []
    place_doc: dict[int, int] = {}
    t0 = time.time()
    for i, it in enumerate(docs):
        did = it["id_documento"]
        for kind, url in (("basic", f"{BASE}/_/documento/basic_info/{did}"),
                          ("people", f"{BASE}/_/persona_rol_pertenencia/_/doc/{did}"),
                          ("places", f"{BASE}/_/lugar/_/doc/{did}")):
            try:
                data = get(url, f"{kind}-{did}.json")
            except Refused as e:
                print("STOP (refused):", e, file=sys.stderr)
                return 2
            except Exception as e:  # noqa: BLE001
                failed.append(f"{kind}-{did}: {e}")
                continue
            if kind == "places":
                for pl in json.loads(data):
                    pid = int(pl["id_lugar"])
                    if pid in place_doc:
                        continue
                    place_doc[pid] = did
                    try:                      # the point of a place, once, as soon as the place is first seen
                        get(f"{BASE}/_/lugar/place_for_document/{did}/{pid}", f"place-{pid}.json")
                    except Refused as e:
                        print("STOP (refused):", e, file=sys.stderr)
                        return 2
                    except Exception as e:  # noqa: BLE001
                        failed.append(f"place-{pid}: {e}")
        if i % 100 == 0:
            print(f"{i}/{len(docs)} docs, {len(place_doc)} places, {len(failed)} failed, {time.time() - t0:.0f}s", flush=True)
    rep = {"documents": len(docs), "places": len(place_doc), "failed": failed,
           "method": "Public JSON service of the ArtEmpire web application, the four addresses the document page calls; "
                     "one request per second, cached; no login.",
           "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (OUT / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: (v if k != "failed" else len(v)) for k, v in rep.items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
