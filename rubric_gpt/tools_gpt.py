"""Offline, read-only catalogue environments for text-generation RL.

These are derived tasks, independent of benchmark evaluation protocols. Upstream
test prompts, solutions, user data and reservations are never used for task generation.

Prepare only the required sources from the repository root, for example::

    export ASSETS="$PWD/artifacts"
    python scripts/download_gpt.py --root "$ASSETS" tau2 travel-flights
    python scripts/download_gpt.py --root "$ASSETS" --check tau2 travel-flights

The optional travel-flights asset contains just the flight CSV (~305 MB). The
travelplanner task reader prefers it over the legacy TravelPlanner database.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import random
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

SPLITS = ("train", "probe", "dev", "test")
SPLITS += tuple("target_" + name for name in SPLITS)
METRICS = ("success", "evidence", "constraints", "efficiency", "format")
TRAVEL_ROWS = 100_000


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _code(*parts):
    return hashlib.sha256(_json(parts).encode()).hexdigest()


def _unique_object(items):
    if len(items) != len(dict(items)):
        raise ValueError("duplicate JSON key")
    return dict(items)


def _parse(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 16_384:
        return None
    *explanation, line = text.strip().splitlines()
    if any("{" in s or "}" in s for s in explanation):
        return None
    try:
        action = json.loads(line, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return None
    if not isinstance(action, dict):
        return None
    if action.keys() == {"tool", "key"} and action["tool"] == "search":
        if isinstance(action["key"], str):
            return action
    if action.keys() == {"tool", "id"} and action["tool"] == "quote":
        if isinstance(action["id"], str):
            return action
    if action.keys() == {"final", "price_cents", "receipt"}:
        if (
            isinstance(action["final"], str)
            and isinstance(action["receipt"], str)
            and type(action["price_cents"]) is int
        ):
            return action
    return None


@dataclass(frozen=True)
class Offer:
    id: str
    price_cents: int
    attrs: tuple[tuple[str, str], ...]

    def row(self):
        return {"id": self.id, "price_cents": self.price_cents, **dict(self.attrs)}


@dataclass(frozen=True)
class Task:
    id: str
    key: str
    request: str
    offers: tuple[Offer, ...]
    field: str
    value: str
    budget: int
    minimum: bool

    @property
    def prompt(self) -> str:
        op = ">=" if self.minimum else "=="
        goal = (
            "earliest departure (24-hour HH:MM), then lowest price"
            if self.minimum
            else "lowest price"
        )
        return (
            f"{self.request} Among the returned offers require "
            f"{self.field} {op} {_json(self.value)} and price_cents <= {self.budget}. "
            f"Choose the {goal}. Break ties by smallest ID as text. "
            "Search, request a quote, then submit that ID, integer price and exact receipt. "
            "One action per message. Optional explanation without braces may precede the "
            "last line, which must be a single JSON object. Replace placeholders.\n"
            f"1. {_json({'tool': 'search', 'key': self.key})}\n"
            '2. {"tool":"quote","id":"ID"}\n'
            '3. {"final":"ID","price_cents":123,"receipt":"RECEIPT"}'
        )

    def _matches(self, offer):
        attr = dict(offer.attrs)[self.field]
        return attr >= self.value if self.minimum else attr == self.value

    def _best(self):
        valid = (x for x in self.offers if x.price_cents <= self.budget and self._matches(x))
        if self.minimum:
            return min(valid, key=lambda x: (dict(x.attrs)[self.field], x.price_cents, x.id))
        return min(valid, key=lambda x: (x.price_cents, x.id))

    def _quote(self, offer):
        return {
            "id": offer.id,
            "price_cents": offer.price_cents,
            "receipt": _code(self.id, offer.row())[:10],
        }

    def example_turns(self) -> list[str]:
        """Oracle trace to test the interface. Keep this out of model context."""
        best = self._best()
        quote = self._quote(best)
        return [
            _json({"tool": "search", "key": self.key}),
            _json({"tool": "quote", "id": best.id}),
            _json({"final": best.id, "price_cents": best.price_cents, "receipt": quote["receipt"]}),
        ]

    def _replay(self, turns):
        searched = done = proof = success = False
        valid_format = True
        quoted = {}
        constraints = 0.0
        obs = ""
        for text in turns:
            if done:
                return "Episode has ended.", True, dict.fromkeys(METRICS, 0.0)
            action = _parse(text)
            if action is None:
                valid_format = False
                obs = "Invalid format. Send one JSON action on the last line."
            elif "final" in action:
                done = True
                obs = "Submission recorded."
                offer = quoted.get(action["final"])
                if offer is not None:
                    proof = (
                        self._quote(offer)["receipt"] == action["receipt"]
                        and offer.price_cents == action["price_cents"]
                    )
                    if proof:
                        success = offer.id == self._best().id
                        # A feasible submission may still lose on the independent objective.
                        constraints = (
                            self._matches(offer) + (offer.price_cents <= self.budget)
                        ) / 2
            elif action["tool"] == "search":
                if action["key"] != self.key:
                    obs = "Unknown search key. Copy the key from the request."
                else:
                    searched = True
                    obs = _json({"offers": [x.row() for x in self.offers]})
            elif not searched:
                obs = "Search the requested catalogue before requesting a quote."
            else:
                offer = next((x for x in self.offers if x.id == action["id"]), None)
                if offer is None:
                    obs = "ID not in these search results."
                else:
                    quoted[offer.id] = offer
                    obs = _json(self._quote(offer))

        # An unverified submission earns no points even if the ID happens to be correct.
        if done and not proof:
            return obs, done, dict.fromkeys(METRICS, 0.0)
        scores = {
            "success": float(success),
            "evidence": float(proof) if done else (searched + bool(quoted)) / 3,
            "constraints": constraints,
            "efficiency": 3 / len(turns) if proof else 0.0,
            "format": float(searched and valid_format and done),
        }
        return obs, done, scores

    def step(self, turns: list[str], text: str) -> tuple[str, bool]:
        """Pass assistant messages before the current turn, not observations."""
        obs, done, _ = self._replay([*turns, text])
        return obs, done

    def evaluate(self, turns: list[str]) -> dict[str, float]:
        """Recheck the entire episode independently against immutable catalogue rows."""
        return self._replay(turns)[2]


def _cents(value):
    amount = Decimal(str(value)) * 100
    if not amount.is_finite() or amount <= 0 or amount != int(amount):
        raise ValueError("invalid price")
    return int(amount)


def _tau_catalogues(path, source):
    with path.open(encoding="utf-8-sig") as f:
        db = json.load(f)
    if source == "tau2-retail":
        for product_id, product in sorted(db["products"].items()):
            options = [
                Offer(
                    str(item_id),
                    _cents(v["price"]),
                    tuple(sorted((str(k), str(val)) for k, val in v["options"].items())),
                )
                for item_id, v in sorted(product["variants"].items())
                if v["available"] is True
            ]
            yield product_id, product["name"], options
    else:
        groups = {}
        for flight in db["flights"].values():
            route = flight["origin"], flight["destination"]
            for date, day in flight["dates"].items():
                if day["status"] != "available":
                    continue
                for cabin, n in day["available_seats"].items():
                    if n > 0:
                        key = (*route, date, cabin)
                        groups.setdefault(key, []).append(
                            Offer(
                                flight["flight_number"],
                                _cents(day["prices"][cabin]),
                                (("departure", flight["scheduled_departure_time_est"][:5]),),
                            )
                        )
        for (origin, dest, date, cabin), offers in sorted(groups.items()):
            yield f"{origin}/{dest}/{date}/{cabin}", f"{origin} to {dest}, {date}, {cabin}", offers


def _travel_catalogues(path):
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in itertools.islice(csv.DictReader(f), TRAVEL_ROWS):
            origin, dest, date = (row[k] for k in ("OriginCityName", "DestCityName", "FlightDate"))
            depart = row["DepTime"]
            if not (origin and dest and date and row["Flight Number"] and row["Price"] and depart):
                continue
            try:
                h, m = map(int, depart.split(":"))
                if not (0 <= h <= 23 and 0 <= m <= 59):
                    continue
                price = _cents(row["Price"])
            except (ArithmeticError, ValueError):
                continue
            groups.setdefault((origin, dest, date), []).append(
                Offer(row["Flight Number"], price, (("departure", f"{h:02}:{m:02}"),))
            )
    for (origin, dest, date), offers in sorted(groups.items()):
        yield f"{origin}/{dest}/{date}", f"{origin} to {dest}, {date}", offers


def _database(source, location):
    if location:
        return Path(location)
    root = Path(os.environ.get("ASSETS", "artifacts"))
    if source == "travelplanner":
        standalone = root / "travel-flights/clean_Flights_2022.csv"
        if standalone.is_file():
            return standalone
        return root / "travelplanner/database/flights/clean_Flights_2022.csv"
    return root / f"tau2/data/tau2/domains/{source.removeprefix('tau2-')}/db.json"


@lru_cache(maxsize=4)
def _catalogues(path, source, mtime_ns):
    rows = _travel_catalogues(path) if source == "travelplanner" else _tau_catalogues(path, source)
    families = {}
    for key, desc, offers in rows:
        if len(offers) < 2:
            continue
        if len({x.id for x in offers}) != len(offers):
            raise ValueError(f"duplicate offer IDs for {key}")
        # Keep all dates, cabin classes and reverse routes in one split.
        family = key if source == "tau2-retail" else tuple(sorted(key.split("/")[:2]))
        families.setdefault(family, []).append((key, desc, tuple(offers)))
    buckets = [[] for _ in SPLITS]
    for i, family in enumerate(sorted(families, key=_code)):
        buckets[i % len(buckets)].extend(families[family])
    return buckets


def _synth(split, i, rng):
    # The split is hidden from the model. Each prompt has a separate route family.
    route = _code("route", split, i)[:12]
    slots = rng.sample(range(6 * 60, 22 * 60, 5), 5)
    offers = tuple(
        Offer(
            f"F{rng.randrange(100, 1000)}{j}",
            rng.randint(40, 280) * 100,
            (("departure", f"{t // 60:02}:{t % 60:02}"),),
        )
        for j, t in enumerate(slots)
    )
    return route, f"Route {route[:6]} to {route[6:]}", offers


def _make_task(source, catalogue, rng):
    key, desc, pool = catalogue
    offers = tuple(rng.sample(pool, min(5, len(pool))))
    retail = source == "tau2-retail"
    shared = set.intersection(*(set(dict(o.attrs)) for o in offers))
    varying = sorted(k for k in shared if len({dict(o.attrs)[k] for o in offers}) > 1)
    if not varying:
        return None
    field = rng.choice(varying)
    values = sorted({dict(o.attrs)[field] for o in offers})
    value = rng.choice(values if retail else values[1:])
    valid = [
        o
        for o in offers
        if (dict(o.attrs)[field] == value if retail else dict(o.attrs)[field] >= value)
    ]
    budget = rng.choice(valid).price_cents + rng.randint(0, 20) * 100
    request = ("In-stock " if retail else "Available flights on ") + desc + "."
    task_id = source + "-" + _code(key, sorted(x.id for x in offers), field, value, budget)[:20]
    return Task(task_id, key, request, offers, field, value, budget, not retail)


def load_tasks(source: str, split: str, count: int, seed: int) -> list[Task]:
    """Read synthetic, tau2-airline, tau2-retail or travelplanner.

    Set ASSETS or pass e.g. tau2-retail:/path/to/db.json. The TravelPlanner reader
    uses up to the first 100,000 CSV rows. Keep the same files across all splits.
    """
    if split not in SPLITS or count < 1:
        raise ValueError(f"Expected a positive count and one of {SPLITS}")
    name, _, location = source.partition(":")
    if name not in ("synthetic", "tau2-airline", "tau2-retail", "travelplanner"):
        raise ValueError(f"Unknown tool task source: {name}")
    rng = random.Random(_code(name, split, seed))
    if name != "synthetic":
        path = _database(name, location).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Set ASSETS or use {name}:/path/to/file")
        catalogues = _catalogues(path, name, path.stat().st_mtime_ns)[SPLITS.index(split)].copy()
        if not catalogues:
            raise ValueError(f"No eligible catalogue families in {split} for {path}")
        rng.shuffle(catalogues)
    tasks = []
    seen = set()
    prompts = set()
    for i in range(100 * count):
        if name == "synthetic":
            catalogue = _synth(split, i, rng)
        else:
            catalogue = catalogues[i % len(catalogues)]
        task = _make_task(name, catalogue, rng)
        if task is not None and task.id not in seen and task.prompt not in prompts:
            seen.add(task.id)
            prompts.add(task.prompt)
            tasks.append(task)
            if len(tasks) == count:
                return tasks
    raise ValueError(f"Could not construct {count} unique tasks for {name} {split}")
