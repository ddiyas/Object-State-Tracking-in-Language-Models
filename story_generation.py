import hashlib
import itertools
import json
import random
from collections import Counter

# ----------------------------- config ---------------------------------------
SEED = 67
N_PER_CONFIG = 100          # stories per (type, transfers, distractors) cell. v1 used 33.
SPLIT_COUNTS = {"train": 60, "val": 15, "test": 25}   # must sum to N_PER_CONFIG
assert sum(SPLIT_COUNTS.values()) == N_PER_CONFIG

TRAP_KIND_WEIGHTS = {"old": 0.5, "final": 0.25, "unvisited": 0.25}
P_INSERT_AT_END = 0.4

# trajectory bucket thresholds (percent of trajectory space)
BUCKET_TRAIN_MAX = 60       # hash % 100 <  60 -> train trajectories
BUCKET_VAL_MAX = 75         #            < 75 -> val trajectories, else test trajectories

OBJECTS = ["book", "pen", "notebook", "mug", "key"]
LOCATIONS = ["shelf", "table", "bed", "floor", "desk", "counter"]

# name pools: A is used by train/val, B is used ONLY by test
NAMES_A = [
    "Aarav", "Riya", "Neha", "Rahul", "Rohan", "Arjun", "Maya",
    "Priya", "Karan", "Aisha", "Sam", "Alex", "Nina", "Ryan",
    "Sara", "Leo", "Aman", "Zoya", "Ishan", "Mia", "Omar"
]

NAMES_B = [
    "Emma", "Liam", "Noah", "Sofia", "Lucas", "Olivia",
    "Ethan", "Mila", "Daniel", "Grace", "Adam", "Chloe"
]

MOVE_TEMPLATES = [
    "{name} moves the {obj} to the {loc}.",              # 0
    "{name} places the {obj} on the {loc}.",             # 1
    "{name} puts the {obj} on the {loc}.",               # 2
    "{name} sets the {obj} on the {loc}.",               # 3
    "{name} leaves the {obj} on the {loc}.",             # 4
    "{name} carries the {obj} over to the {loc}.",       # 5
    "{name} takes the {obj} and puts it on the {loc}.",  # 6  (held out: test only)
    "{name} relocates the {obj} to the {loc}.",          # 7  (held out: test only)
]
MOVE_TRAIN_IDS = [0, 1, 2, 3, 4, 5]
MOVE_TEST_IDS = [6, 7]

TRAP_TEMPLATES = [
    "{name}'s favorite spot is the {loc}.",              # 0
    "{name} likes to sit near the {loc}.",               # 1
    "{name} cleaned the {loc} yesterday.",               # 2
    "{name} often talks about the {loc}.",               # 3  (held out: test only)
]
TRAP_TRAIN_IDS = [0, 1, 2]
TRAP_TEST_IDS = [3]

FILLER_TEMPLATES = [
    "{name} likes reading.",                  # 0
    "{name} is a chill guy.",                 # 1
    "{name} enjoys coffee in the morning.",   # 2
    "{name} has been busy all day.",          # 3
    "{name} forgot to eat lunch.",            # 4
    "{name} is wearing a black shirt.",       # 5
    "{name} smiled and walked away.",         # 6
    "{name} was thinking about dinner.",      # 7
    "{name} hummed a quiet tune.",            # 8
    "{name} checked the weather outside.",    # 9
    "{name} yawned and stretched.",           # 10
    "{name} answered a phone call.",          # 11
    "{name} took a short walk.",              # 12 (held out: test only)
    "{name} waved at a neighbor.",            # 13 (held out)
    "{name} was in a good mood.",             # 14 (held out)
    "{name} sneezed twice.",                  # 15 (held out)
]
FILLER_TRAIN_IDS = list(range(0, 12))
FILLER_TEST_IDS = list(range(12, 16))

rng = random.Random(SEED)


# ----------------------------- helpers --------------------------------------
def bucket_split(traj_key: str) -> str:
    """Deterministic trajectory -> split assignment (independent of Python's hash seed)."""
    h = int(hashlib.md5(traj_key.encode()).hexdigest(), 16) % 100
    if h < BUCKET_TRAIN_MAX:
        return "train"
    if h < BUCKET_VAL_MAX:
        return "val"
    return "test"


def split_resources(split):
    if split == "test":
        return dict(names=NAMES_B, name_pool="B", move_ids=MOVE_TEST_IDS,
                    trap_ids=TRAP_TEST_IDS, filler_ids=FILLER_TEST_IDS)
    return dict(names=NAMES_A, name_pool="A", move_ids=MOVE_TRAIN_IDS,
                trap_ids=TRAP_TRAIN_IDS, filler_ids=FILLER_TRAIN_IDS)


def sample_trajectory(num_transfers, split):
    """Sample (object, ordered distinct locations) whose trajectory hashes into `split`."""
    for _ in range(10000):
        obj = rng.choice(OBJECTS)
        locs = rng.sample(LOCATIONS, num_transfers + 1)
        key = f"{obj}:{'>'.join(locs)}"
        if bucket_split(key) == split:
            return obj, locs, key
    raise RuntimeError("could not sample a trajectory for split " + split)


def pick_trap_location(trajectory):
    """Location mentioned by a trap / red-herring sentence, and what kind it is:
    old (visited, not final) | final (the answer; harmless noise) | unvisited (never visited)."""
    final, old = trajectory[-1], trajectory[:-1]
    options = {"final": [final], "unvisited": [l for l in LOCATIONS if l not in trajectory]}
    if old:
        options["old"] = old
    kinds = [k for k in options if options[k]]
    weights = [TRAP_KIND_WEIGHTS[k] for k in kinds]
    kind = rng.choices(kinds, weights=weights, k=1)[0]
    return rng.choice(options[kind]), kind


def build_story(story_type, num_transfers, num_distractors, split):
    res = split_resources(split)
    obj, traj, traj_key = sample_trajectory(num_transfers, split)
    final = traj[-1]
    move_id = rng.choice(res["move_ids"])
    move_t = MOVE_TEMPLATES[move_id]

    n_names_needed = num_transfers + 1 + (1 if story_type == "red_herring" else 0)
    names = rng.sample(res["names"], n_names_needed)
    movers = names[: num_transfers + 1]

    sentences = [move_t.format(name=movers[i], obj=obj, loc=traj[i]) for i in range(num_transfers + 1)]

    inserts = []   # (sentence, kind, meta)
    if story_type == "distractor":
        for _ in range(num_distractors):
            loc, kind = pick_trap_location(traj)
            tid = rng.choice(res["trap_ids"])
            sent = TRAP_TEMPLATES[tid].format(name=rng.choice(res["names"]), loc=loc)
            inserts.append((sent, "trap", {"trap_template_id": tid, "location": loc, "loc_kind": kind,
                                           "traj_index": (traj.index(loc) if loc in traj else None)}))
        num_loc_d, num_rand_d = num_distractors, 0
    elif story_type == "red_herring":
        other = rng.choice([o for o in OBJECTS if o != obj])
        loc, kind = pick_trap_location(traj)
        sent = move_t.format(name=names[-1], obj=other, loc=loc)
        inserts.append((sent, "red_herring", {"object": other, "location": loc, "loc_kind": kind,
                                              "traj_index": (traj.index(loc) if loc in traj else None)}))
        for _ in range(num_distractors):
            fid = rng.choice(res["filler_ids"])
            sent = FILLER_TEMPLATES[fid].format(name=rng.choice(res["names"]))
            inserts.append((sent, "filler", {"filler_id": fid}))
        num_loc_d, num_rand_d = 1, num_distractors
    else:
        raise ValueError(story_type)

    # insert at random positions among the move sentences (positions recorded in final text order)
    seq = [(s, "move", None) for s in sentences]
    for ins in inserts:
        pos = len(seq) if rng.random() < P_INSERT_AT_END else rng.randint(0, len(seq))
        seq.insert(pos, ins)

    question = f"Where is the {obj}?"
    text = " ".join([s for s, _, _ in seq] + [question])

    inserted_meta = []
    for idx, (s, kind, meta) in enumerate(seq):
        if kind != "move":
            inserted_meta.append({"kind": kind, "sentence_index": idx, "sentence": s, **meta})

    return {
        "type": story_type,
        "num_transfers": num_transfers,
        "num_location_distractors": num_loc_d,
        "num_random_distractors": num_rand_d,
        "story": text,
        "object": obj,
        "answer": final,
        # ---- metadata for splits / controls / analysis ----
        "split": split,
        "trajectory": traj,
        "traj_key": traj_key,
        "name_pool": res["name_pool"],
        "move_template_id": move_id,
        "movers": movers,
        "inserted": inserted_meta,
        "num_sentences": len(seq) + 1,
    }


def build_control(obj, loc):
    traj_key = f"{obj}:{loc}"
    split = bucket_split(traj_key)
    res = split_resources(split)
    move_id = rng.choice(res["move_ids"])
    name = rng.choice(res["names"])
    text = MOVE_TEMPLATES[move_id].format(name=name, obj=obj, loc=loc) + f" Where is the {obj}?"
    return {
        "type": "control",
        "num_transfers": 0,
        "num_location_distractors": 0,
        "num_random_distractors": 0,
        "story": text,
        "object": obj,
        "answer": loc,
        "split": split,
        "trajectory": [loc],
        "traj_key": traj_key,
        "name_pool": res["name_pool"],
        "move_template_id": move_id,
        "movers": [name],
        "inserted": [],
        "num_sentences": 2,
    }


def generate_dataset():
    dataset, seen = [], set()

    def add(item):
        if item["story"] in seen:
            return False
        seen.add(item["story"])
        dataset.append(item)
        return True

    for obj, loc in itertools.product(OBJECTS, LOCATIONS):
        while not add(build_control(obj, loc)):
            pass

    for story_type in ["distractor", "red_herring"]:
        for n in [0, 1, 2, 3, 4]:
            for d in [0, 1, 2]:
                for split, count in SPLIT_COUNTS.items():
                    made, attempts = 0, 0
                    while made < count:
                        attempts += 1
                        if attempts > count * 200:
                            raise RuntimeError(f"too many duplicates for {story_type} n={n} d={d} {split}")
                        if add(build_story(story_type, n, d, split)):
                            made += 1

    rng.shuffle(dataset)
    for i, item in enumerate(dataset):
        item["id"] = i
    return dataset


def check_dataset(dataset):
    """Leakage / sanity checks. Raises AssertionError on any problem."""
    # trajectories never shared across splits
    by_traj = {}
    for it in dataset:
        by_traj.setdefault(it["traj_key"], set()).add(it["split"])
    assert all(len(v) == 1 for v in by_traj.values()), "a trajectory appears in more than one split"

    names_by_split = {"train": set(), "val": set(), "test": set()}
    for it in dataset:
        names_by_split[it["split"]].update(it["movers"])
    assert not (names_by_split["test"] & (names_by_split["train"] | names_by_split["val"])), "mover names leak"

    for it in dataset:
        assert it["answer"] == it["trajectory"][-1]
        assert it["answer"] in LOCATIONS
        for m in it["inserted"]:
            if "location" in m:   # traps and red herrings (fillers have no location)
                assert (m["location"] == it["answer"]) == (m["loc_kind"] == "final"), "loc_kind mismatch"
                assert (m["loc_kind"] == "unvisited") == (m["location"] not in it["trajectory"]), "loc_kind mismatch"
        if it["split"] == "test":
            assert it["move_template_id"] in MOVE_TEST_IDS
        else:
            assert it["move_template_id"] in MOVE_TRAIN_IDS
    assert len({it["story"] for it in dataset}) == len(dataset), "duplicate stories"

    # all 6 locations present as labels in every split
    for sp in ["train", "val", "test"]:
        labels = {it["answer"] for it in dataset if it["split"] == sp}
        assert labels == set(LOCATIONS), f"{sp} is missing labels: {set(LOCATIONS) - labels}"


def shortcut_audit(dataset, max_allowed=0.80):
    """Accuracy of text-only rules (no language model). Stories with >=1 trap/herring are what matter."""
    import re
    def words(story):
        return [w for w in re.findall(r"[a-z]+", story.lower()) if w in LOCATIONS]
    def last_mention(story):
        return words(story)[-1]
    def fewest_mentions(story):
        w = words(story)
        cnt = {x: w.count(x) for x in set(w)}
        mn = min(cnt.values())
        return [x for x in w if cnt[x] == mn][-1]
    print("Shortcut audit (text-only rules, no LLM) -- stories WITH at least one trap/herring:")
    worst = 0.0
    for name, rule in [("last mentioned location", last_mention), ("fewest mentions (ties: last)", fewest_mentions)]:
        sub = [d for d in dataset if d["inserted"]]
        a = sum(rule(d["story"]) == d["answer"] for d in sub) / len(sub)
        worst = max(worst, a)
        print(f"  {name:<30} accuracy = {a:.3f}   (chance = {1/len(LOCATIONS):.3f}, n={len(sub)})")
    assert worst <= max_allowed, f"a text-only rule solves {worst:.2f} of trap stories; adjust TRAP_KIND_WEIGHTS / P_INSERT_AT_END"


def summarize(dataset):
    print(f"Generated {len(dataset)} stories")
    print("By type:", dict(Counter(d["type"] for d in dataset)))
    print("By split:", dict(Counter(d["split"] for d in dataset)))
    print("By transfers:", dict(sorted(Counter(d["num_transfers"] for d in dataset).items())))
    for sp in ["train", "val", "test"]:
        c = Counter(d["answer"] for d in dataset if d["split"] == sp)
        print(f"  label counts [{sp}]:", dict(sorted(c.items())))
    kinds = Counter(m["loc_kind"] for d in dataset for m in d["inserted"] if "loc_kind" in m)
    print("trap / red-herring location kinds:", dict(kinds))


if __name__ == "__main__":
    data = generate_dataset()
    check_dataset(data)
    with open("dataset.json", "w") as f:
        json.dump(data, f, indent=2)
    summarize(data)
    shortcut_audit(data)
    print("dataset.json written; all leakage checks passed.")