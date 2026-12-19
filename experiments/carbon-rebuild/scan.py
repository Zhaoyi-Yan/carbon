"""Collect complete official event summaries with a conservative per-IP request rate."""
from collections import Counter
import json
from pathlib import Path
import sys
import time
import urllib.request
import urllib.error

ROOT = "https://117.72.210.134"
V9 = "0f9896ed3dc3cd7bfad29fe2dd38d6fb"
LEADER = "f8c4e527982d0b107de2fb2aac78c51f"


def fetch(url):
    # The competition hosts its public read-only endpoint on a bare IP.
    for attempt in range(5):
        try:
            with urllib.request.urlopen(ROOT + url, timeout=20) as res:
                return json.load(res)
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 503) or attempt == 4:
                raise
            time.sleep(max(5, int(exc.headers.get("Retry-After", 20))))
        finally:
            time.sleep(2.25)


def summaries(folder):
    schedule = []
    for file, name, strategy in [('ycl-v9-matches', 'yan-QQ-v9', V9), ('ycl-first', 'Daoloth', LEADER)]:
        catalog = folder / (file + '.json')
        if not catalog.exists():
            page = fetch(f"/api/matches?compact=1&limit=100&strategy={strategy}")
            catalog.write_text(json.dumps(page, ensure_ascii=False))
        rows = json.loads(catalog.read_text())['matches']
        used = Counter()
        for row in rows:
            opponent = row['name_a'] if row['name_b'] == name else row['name_b']
            if strategy == LEADER and (used[opponent] >= 4 or sum(used.values()) >= 20):
                continue
            used[opponent] += 1
            schedule.append((row, strategy))
    for row, strategy in schedule:
        url = f"/api/summary/{row['id']}/{row['game']}"
        file = folder / f"{row['id']}-{row['game']}.json"
        if not file.exists():
            data = fetch(url)
            while data['next_events_offset'] is not None:
                page = fetch(f"{url}?events_offset={data['next_events_offset']}")
                data['events'].extend(page['events'])
                data['next_events_offset'] = page['next_events_offset']
            assert len(data['events']) == data['total_events']
            file.write_text(json.dumps(data, ensure_ascii=False))
        game = json.loads(file.read_text())
        info = game['metadata']
        seat = next(i for i, slot in enumerate(info['order']) if info['strategies'][slot]['id'] == strategy)
        yield game, strategy, seat


def metrics(game, target, seat):
    info = game['metadata']
    ours, theirs = info['order'][seat], info['order'][1 - seat]
    events = game['events']
    def side(i):
        team = [e for e in events if e[2] == i]
        hires = [e for e in team if e[1] == 'recruit']
        deposits = [e for e in events if e[1] == 'deposit' and e[5] == i]
        losses = [e for e in team if e[1] == 'death']
        return dict(
            first_hires=hires[:2], first_tree=next((e[0] for e in team if e[1] == 'plant'), None),
            income=round(sum(e[3] for e in deposits), 2),
            early_income=round(sum(e[3] for e in deposits if e[0] <= 100), 2),
            late_income=round(sum(e[3] for e in deposits if e[0] > 250), 2),
            dead_cargo=round(sum(e[4] or 0 for e in losses), 2),
            deaths=len(losses), collectors_lost=sum(e[3] == 'collector' for e in losses),
            plants=sum(e[1] == 'plant' for e in team), seizures=sum(e[1] == 'seize' for e in team),
            mean_trees=sum(s[i+1][3] for s in game['samples']) / len(game['samples']),
            recruits=len(hires), deposits=len(deposits))
    return dict(id=info['id'], game=info['game'], seat=seat, strategy=target, opponent=info['strategies'][theirs],
                steps=info['steps'], statuses=info['statuses'], margin=round(info['scores'][ours] - info['scores'][theirs], 2),
                own=side(seat), rival=side(1-seat))


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    rows = [metrics(*sample) for sample in summaries(folder)]
    Path(sys.argv[2]).write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
