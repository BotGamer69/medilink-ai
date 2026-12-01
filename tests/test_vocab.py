import json
from collections import Counter

from ai.config import CFG, ROOT
from ai.data_prep import build_matrix

VOCAB = json.loads((ROOT / CFG["paths"]["vocab"]).read_text(encoding="utf-8"))
SYMPTOMS = set(build_matrix(ROOT / CFG["paths"]["raw"]).columns[1:])
IDS = [v["id"] for v in VOCAB["symptoms"]]
ENTRIES = VOCAB["symptoms"] + VOCAB["triage_only"]


def test_forty_entries_with_valid_ids():
    assert len(IDS) == len(set(IDS)) == 40
    assert set(IDS) <= SYMPTOMS
    only = [v["id"] for v in VOCAB["triage_only"]]
    assert len(only) == len(set(only)) and not set(only) & set(IDS)
    assert set(only) - {"severe_headache"} <= SYMPTOMS  # the one sign the dataset has no column for


def test_every_entry_has_both_languages():
    assert all(v["display"] and v["en"] and v["ur"] for v in ENTRIES)


def test_only_the_multi_list_maps_a_term_to_several_ids():
    per_entry = [{s.lower() for s in (v["display"], *v["en"], *v["ur"])} for v in ENTRIES]
    per_entry += [set(m["terms"]) for m in VOCAB["multi"]] + [set(VOCAB["fever"]["terms"])]
    per_entry += [set(words) for words in VOCAB["negation"].values()]
    counts = Counter(t for terms in per_entry for t in terms)
    assert max(counts.values()) == 1, [t for t, c in counts.items() if c > 1]
    valid = set(IDS) | {VOCAB["fever"]["id"], "severe_headache"}
    assert all(len(m["ids"]) >= 2 and set(m["ids"]) <= valid for m in VOCAB["multi"])


def test_stop_stems_never_start_a_negator_or_conjunction():
    neg = VOCAB["negation"]
    words = neg["before"] + neg["after"] + neg["conjunctions"] + neg["boundaries"]
    assert not [w for w in words if w.startswith(tuple(neg["exceptions"]))]


def test_fever_targets_exist():
    assert {VOCAB["fever"]["high"], VOCAB["fever"]["mild"]} <= set(IDS)
