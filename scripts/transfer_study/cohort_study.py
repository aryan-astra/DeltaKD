"""Draw the new paired cohort and detach its keys before making any predictions."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from transformers import AutoTokenizer

from components import Components, BASE, SEED, key, read, exposures
from items import encode, save
from preload import REVISIONS
from restore_study import fingerprint
from sample import MAIN, queries

EXTERNAL = ("mqp", "stsh", "pit", "opus")
CAP = 2048


def prompts(row, swap=False):
    g = "qqp" if row["domain"] == "mqp" else row["domain"]
    parts = [row["a"], row["b"]]
    return queries(g, parts[::-1] if swap else parts)


def eligible(tok, r):
    limit = 3 if r["domain"] in MAIN else 1
    if any(len(t.split()) < limit or "<|" in t or "|>" in t for t in [r["a"], r["b"]]):
        return False
    return all(len(encode(tok, p)) <= 160 for p in [*prompts(r), prompts(r, True)[0]])


def candidates(part):
    f = Path(part + "_candidates.jsonl")
    assert read(BASE / "graph.json")[part]["digest"] == fingerprint(f)
    with f.open() as h:
        for row in h:
            g, i, a, b, y, aux, cluster = json.loads(row)
            r = dict(domain=g, idx=i, a=a, b=b, group=cluster, cluster=cluster)
            if g in MAIN:
                r["origin"] = "validation" if g == "qqp" and aux == "test" else aux
            elif g == "pit":
                r["topic"] = aux
            elif g == "mqp":
                r["writer"] = aux
                r["anchor"] = key(a).hex()
            yield r, y


def choose_main(tok, stats):
    use = set()
    groups = {(g, y): [] for g in MAIN for y in [0, 1]}
    for r, y in candidates("main"):
        g = r["domain"]
        assert y in [0, 1]
        if len(groups[g, y]) == CAP:
            continue
        if r["group"] in use:
            stats[g + "_connected"] += 1
        elif not eligible(tok, r):
            stats[g + "_input"] += 1
        else:
            use.add(r["group"])
            groups[g, y].append((r, y))
        if all(len(v) == CAP for v in groups.values()):
            break
    n = min(map(len, groups.values()))
    print("Usable supervised cells", {k: len(v) for k, v in groups.items()}, flush=True)
    assert n > 0
    main = [x for v in groups.values() for x in v[:n]]
    assert len({r["cluster"] for r, _ in main}) == len(main)
    return main


def choose_external(tok, main, stats):
    used = {r["group"] for r, _ in main}
    sources, seen = defaultdict(set), defaultdict(list)
    topics = Components()
    for r, y in candidates("outside"):
        g = r["domain"]
        sources[r["group"]].add(g)
        if g == "pit":
            topics.add("group-" + r["group"], "topic-" + str(r["topic"]))
        if y in [0, 1]:
            pair = tuple(sorted((key(r["a"]), key(r["b"]))))
            seen[g, pair].append((r, y))
        else:
            stats[g + "_ambiguous"] += 1
    rows = []
    by_anchor = defaultdict(list)
    for items in seen.values():
        r, y = items[0]
        g = r["domain"]
        if len({label for _, label in items}) != 1:
            stats[g + "_conflict"] += len(items)
            continue
        stats[g + "_duplicate"] += len(items) - 1
        if len(sources[r["group"]]) > 1 or r["group"] in used:
            stats[g + "_collision"] += 1
        elif not eligible(tok, r):
            stats[g + "_input"] += 1
        elif g == "mqp":
            by_anchor[r["anchor"]].append((r, y))
        else:
            if g == "pit":
                r["cluster"] = topics.root("group-" + r["group"])
            rows.append((r, y))
    for items in by_anchor.values():
        if sorted(y for _, y in items) == [0, 1]:
            rows.extend(items)
        else:
            stats["mqp_incomplete"] += len(items)
    return rows


def main():
    name, rev = REVISIONS["student"]
    tok = AutoTokenizer.from_pretrained(name, revision=rev, local_files_only=True)
    stats = Counter()
    core = choose_main(tok, stats)
    ex = choose_external(tok, core, stats)
    everything = core + ex
    random.Random(SEED + 1).shuffle(everything)
    raw, gold = map(list, zip(*everything))
    assert set(x["domain"] for x in raw) == set(MAIN + EXTERNAL)
    old = exposures()
    assert all(key(r[k]) not in old for r in raw for k in ["a", "b"])
    assert len({tuple(sorted([key(r["a"]), key(r["b"])])) for r in raw}) == len(raw)
    assert all("y" not in r for r in raw)
    save(BASE / "cases.json", raw)
    save(BASE / "key.json", gold)
    sizes = Counter(f'{r["domain"]}/{r.get("origin", "external")}/{y}' for r, y in everything)
    clusters = {g: len({r["cluster"] for r in raw if r["domain"] == g}) for g in MAIN + EXTERNAL}
    files = ["cases.json", "key.json", "releases.json", "graph.json"]
    paths = [BASE / f for f in files] + [Path(k) for k in
             ("cohort_study.py", "components.py", "tables_study.py", "DESIGN.md")]
    save(BASE / "panel.json", dict(seed=SEED, counts=sizes, clusters=clusters, excluded=stats,
                                  files={str(f): fingerprint(f) for f in paths}))
    print("Sizes", sizes, "clusters", clusters, "n", len(raw))
    print("Cohort hash", fingerprint(BASE / "panel.json"))


if __name__ == "__main__":
    main()
