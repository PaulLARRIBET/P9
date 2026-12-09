"""Collecte et nettoyage du corpus OpenAgenda de Bordeaux."""
import argparse
import calendar
import json
import re
from collections import Counter
from datetime import datetime, time
from html.parser import HTMLParser
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

class PlainText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden += 1
        if tag in {"p", "br", "div", "li"}:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.hidden = max(0, self.hidden - 1)
        if tag in {"p", "div", "li"}:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def clean_text(value):
    parser = PlainText()
    parser.feed(str(value or ""))
    return re.sub(r"\s+", " ", "".join(parser.parts)).strip()


def parse_date(value):
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Date sans fuseau horaire")
    return parsed


PARIS = ZoneInfo("Europe/Paris")
EXPORT_URL = (
    "https://public.opendatasoft.com/api/explore/v2.1/"
    "catalog/datasets/evenements-publics-openagenda/exports/json"
)

def collection_query(reference):
    today = reference.date()
    cutoff_date = today.replace(
        year=today.year - 1,
        day=min(today.day, calendar.monthrange(today.year - 1, today.month)[1]),
    )
    cutoff = datetime.combine(cutoff_date, time.min, tzinfo=PARIS)
    return cutoff, {
        "lang": "fr",
        "timezone": "Europe/Paris",
        "where": f'location_city = "Bordeaux" AND lastdate_end >= date\'{cutoff.isoformat()}\'',
    }


def fetch_events(params):
    response = requests.get(EXPORT_URL, params=params, timeout=180)
    response.raise_for_status()
    raw_events = response.json()
    if not isinstance(raw_events, list):
        raise ValueError("L'export API doit contenir une liste d'événements.")

    return raw_events


def clean_events(raw_events, cutoff, reference):
    counts = Counter()
    by_uid = {}
    # À UID identique, conserver la version mise à jour le plus récemment.
    for event in sorted(raw_events, key=lambda e: e.get("updatedat") or "", reverse=True):
        if clean_text(event.get("location_city")).casefold() != "bordeaux":
            counts["hors_bordeaux"] += 1
            continue
        try:
            start = parse_date(event.get("firstdate_begin"))
            end = parse_date(event.get("lastdate_end"))
            if end < start:
                raise ValueError("Dates inversées")
        except (ValueError, TypeError):
            counts["dates_invalides"] += 1
            continue
        if end < cutoff:
            counts["trop_anciens"] += 1
            continue
        uid = str(event.get("uid") or "").strip()
        title = clean_text(event.get("title_fr"))
        description = clean_text(event.get("longdescription_fr")) or clean_text(event.get("description_fr"))
        if not uid or not title or not description:
            counts["identifiant_titre_ou_description_manquant"] += 1
            continue
        if uid in by_uid:
            counts["doublons_uid"] += 1
            continue
        source_url = event.get("canonicalurl") or ""
        if not source_url:
            counts["sans_lien_source"] += 1
        # Les horaires détaillés servent à distinguer les occurrences passées et futures.
        by_uid[uid] = {
            "uid": uid,
            "title": title,
            "description": description,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "city": "Bordeaux",
            "venue": clean_text(event.get("location_name")),
            "address": clean_text(event.get("location_address")),
            "source_url": source_url,
            "keywords": event.get("keywords_fr") or [],
            "conditions": clean_text(event.get("conditions_fr")),
            "timings": event.get("timings"),
            "updated_at": event.get("updatedat"),
            "is_upcoming_at_collection": end >= reference,
            "text": f"{title}\n{description}",
        }

    return list(by_uid.values()), counts


def collect(project_root, reference=None):
    reference = (reference or datetime.now(PARIS)).astimezone(PARIS)
    cutoff, params = collection_query(reference)
    raw_events = fetch_events(params)
    evenements_bordeaux, counts = clean_events(raw_events, cutoff, reference)
    raw_path = project_root / "data/raw/evenements_bordeaux.json"
    processed_path = project_root / "data/processed/evenements_bordeaux.json"
    report_path = project_root / "data/processed/collection_report.json"
    report = {
        "collected_at": reference.isoformat(),
        "history_start": cutoff.isoformat(),
        "query": params,
        "raw_count": len(raw_events),
        "clean_count": len(evenements_bordeaux),
        "upcoming_count": sum(e["is_upcoming_at_collection"] for e in evenements_bordeaux),
        "quality_counts": dict(counts),
    }
    for path, content in [(raw_path, raw_events), (processed_path, evenements_bordeaux), (report_path, report)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(json.dumps(collect(args.root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
