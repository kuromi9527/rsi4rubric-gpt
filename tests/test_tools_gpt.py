"""Small public-schema fixtures. No network, external models or dataset downloads."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rubric_gpt.tools_gpt import METRICS, SPLITS, Offer, Task, load_tasks


def _trip():
    def flight(i, price, hh):
        return Offer(i, price, (("departure", f"{hh:02}:00"),))

    return Task(
        "sample",
        "TEST",
        "Find a flight.",
        (
            flight("E", 500, 7),  # Too early
            flight("X", 2000, 8),  # Over budget
            flight("A", 1200, 9),
            flight("B", 1200, 9),
            flight("C", 1000, 10),
        ),
        "departure",
        "08:00",
        1500,
        True,
    )


def _quote(task, which):
    search = task.example_turns()[0]
    call = json.dumps({"tool": "quote", "id": which})
    obs, done = task.step([search], call)
    assert not done
    offer = json.loads(obs)
    final = {"final": offer.pop("id"), **offer}
    return [search, call, json.dumps(final)]


def test_valid_episode_receipts_and_constraints():
    task = _trip()
    turns = _quote(task, "A")
    offers, done = task.step([], turns[0])
    assert not done and len(json.loads(offers)["offers"]) == 5
    assert not task.step(turns[:1], turns[1])[1]
    assert task.step(turns[:2], turns[2])[1]
    assert task.evaluate(turns) == dict.fromkeys(METRICS, 1)
    for wrong in ("E", "X", "B", "C"):
        scores = task.evaluate(_quote(task, wrong))
        assert scores["success"] == 0
        assert scores["evidence"] == 1
        assert scores["constraints"] == (0.5 if wrong in ("E", "X") else 1)
    assert task.evaluate(["I will look it up.\n" + t for t in turns])["success"] == 1
    assert task.evaluate(turns[:1])["evidence"] < task.evaluate(turns[:2])["evidence"] < 1
    assert task.evaluate([turns[0], *turns])["efficiency"] == 0.75
    scores = task.evaluate(["oops", *turns])
    assert scores["success"] == 1 and scores["format"] == 0


def test_no_credit_for_forgery_out_of_order_calls_or_guessing():
    task = _trip()
    a, b, c = task.example_turns()
    other = _quote(task, "X")
    for turns in [
        [],
        [c],
        [b, c],
        [a, c],
        [b, a, c],
        [a, other[1], c],
        [a, b, c, a],
        [a, b, json.dumps({**json.loads(c), "price_cents": 1})],
        [a, b, json.dumps({**json.loads(c), "receipt": "forged"})],
        [a, '{"tool":"quote","id":"fake"}', c],
        ['{"tool":"search","key":"wrong"}', b, c],
    ]:
        assert not any(task.evaluate(turns).values())
    assert task.step([a, b, c], a)[1]


@pytest.mark.parametrize(
    "input_text",
    [
        '{"tool":"search","tool":"search","key":"TEST"}',
        '{"tool":"search","key":"TEST","debug":true}',
        '{"tool":"search","key":"TEST"}\n{"tool":"quote","id":"A"}',
        '{"tool":"search","key":"TEST"} trailing',
        '{"tool":"quote","id":["A"]}',
        '{"final":"A","price_cents":true,"receipt":"fake"}',
        '["search", "TEST"]',
        "NaN",
        'print("not executable")',
        "[" * 1500 + "]" * 1500,
    ],
)
def test_invalid_text_is_recoverable_and_never_executed(input_text):
    assert _trip().step([], input_text)[0].startswith("Invalid format")
    assert not _trip().step([], input_text)[1]


def _fixture(tmp_path, source):
    if source == "tau2-retail":
        products = {
            str(i): {
                "name": f"Item {i}",
                "variants": {
                    f"{i}-{j}": {
                        "options": {"color": str(j)},
                        "price": 5.99 + j,
                        "available": j < 2,
                    }
                    for j in range(3)
                },
            }
            for i in range(16)
        }
        return json.dumps({"products": products})
    if source == "tau2-airline":
        flights = {}
        for i in range(16):
            for j in range(3):
                key = f"HAT{i}-{j}"
                flights[key] = {
                    "origin": "A",
                    "destination": str(i),
                    "flight_number": key,
                    "scheduled_departure_time_est": f"{j + 6:02}:00:00",
                    "dates": {
                        "2024-05-20": {
                            "status": "available",
                            "available_seats": {"economy": 2 - j},
                            "prices": {"economy": 19 + j},
                        },
                        "2024-05-21": {"status": "cancelled"},
                    },
                }
        return json.dumps({"flights": flights})
    lines = ["Flight Number,Price,DepTime,FlightDate,OriginCityName,DestCityName"]
    for i in range(16):
        for j in range(2):
            lines.append(f"F{i}-{j},12.14,1{j}:30,2022-04-04,A,{i}")
            lines.append(f"R{i}-{j},12.14,1{j}:30,2022-04-05,{i},A")
    return "\n".join(lines)


@pytest.mark.parametrize("source", ["synthetic", "tau2-airline", "tau2-retail", "travelplanner"])
def test_catalogue_splits_determinism_and_oracle(tmp_path, source):
    name = source
    if source != "synthetic":
        path = tmp_path / "fixture"
        path.write_text(_fixture(tmp_path, source), encoding="utf8")
        name = f"{source}:{path}"
    families = set()
    seen_ids = set()
    for n, split in enumerate(SPLITS):
        tasks = load_tasks(name, split, 6, n)
        assert len(tasks) == 6 and tasks[:3] == load_tasks(name, split, 3, n)
        group = set()
        for task in tasks:
            assert task.id not in seen_ids
            seen_ids.add(task.id)
            group.add(tuple(sorted(task.key.split("/")[:2])))
            turns = task.example_turns()
            assert task.evaluate(turns)["success"] == 1
            assert not any(task.evaluate(turns[-1:]).values())
            if source.startswith("tau2"):
                assert all(not offer.id.endswith("-2") for offer in task.offers)
            if source == "travelplanner":
                assert all(offer.price_cents == 1214 for offer in task.offers)
        assert group.isdisjoint(families)
        families.update(group)


def test_sources_do_not_fall_back_to_synthetic(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSETS", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        load_tasks("tau2-retail", "train", 1, 7)
    with pytest.raises(ValueError):
        load_tasks("bogus", "dev", 2, 7)
    with pytest.raises(ValueError):
        load_tasks("synthetic", "heldout", 2, 7)
    with pytest.raises(ValueError):
        load_tasks("synthetic", "dev", 0, 7)
    db = tmp_path / "tau2/data/tau2/domains/retail/db.json"
    db.parent.mkdir(parents=True)
    db.write_text(_fixture(tmp_path, "tau2-retail"), encoding="utf8")
    assert load_tasks("tau2-retail", "probe", 2, 2) == load_tasks(
        f"tau2-retail:{db}", "probe", 2, 2
    )


def test_distinct_prompts_even_when_offer_samples_change(tmp_path):
    products = {
        str(i): {
            "name": f"Item {i}",
            "variants": {
                f"{i}-{j}": {
                    "options": {"color": str(j % 2)},
                    "price": 5.99,
                    "available": True,
                }
                for j in range(8)
            },
        }
        for i in range(len(SPLITS))
    }
    path = tmp_path / "db.json"
    path.write_text(json.dumps({"products": products}), encoding="utf8")
    name = f"tau2-retail:{path}"
    tasks = load_tasks(name, "train", 30, 123)
    assert len({t.prompt for t in tasks}) == 30
    assert tasks[:5] == load_tasks(name, "train", 5, 123)


def test_optional_flights_download_and_path_priority(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import download_gpt as download

    monkeypatch.setenv("ASSETS", str(tmp_path))
    assert "travel-flights" not in download.select(["training", "benchmarks"])
    for domain in ["retail", "airline"]:
        assert f"data/tau2/domains/{domain}/db.json" in download.CHECKS["tau2"]
    old = tmp_path / "travelplanner/database/flights/clean_Flights_2022.csv"
    old.parent.mkdir(parents=True)
    contents = _fixture(tmp_path, "travelplanner")
    old.write_text(contents, encoding="utf8")
    assert load_tasks("travelplanner", "dev", 1, 0)[0].offers[0].price_cents == 1214
    payload = contents.replace(",12.14,", ",10.55,").encode()
    repo = dict(
        download.ASSETS["travel-flights"],
        size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    monkeypatch.setitem(download.ASSETS, "travel-flights", repo)
    calls = []

    def mock_download(*, repo_id, filename, revision, repo_type, local_dir):
        calls.append((repo_id, filename, revision, repo_type))
        (local_dir / filename).write_bytes(payload)

    hub = SimpleNamespace(hf_hub_download=mock_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(sys, "argv", ["download_gpt.py", "--root", str(tmp_path), "travel-flights"])
    download.main()
    sys.argv.append("--check")
    download.main()
    assert calls == [(repo["repo"], "clean_Flights_2022.csv", repo["revision"], "dataset")]
    assert load_tasks("travelplanner", "dev", 1, 0)[0].offers[0].price_cents == 1055
    assert load_tasks(f"travelplanner:{old}", "dev", 1, 0)[0].offers[0].price_cents == 1214
    folder = tmp_path / "travel-flights"
    csv = folder / repo["filename"]
    csv.write_bytes(b"x" * len(payload))
    with pytest.raises(ValueError, match="SHA-256"):
        download.verify("travel-flights", folder, repo)
    csv.write_bytes(b"")
    with pytest.raises(ValueError, match="size"):
        download.verify("travel-flights", folder, repo)
