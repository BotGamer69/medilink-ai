"""Triage by forward chaining over the red flag rules in kb/red_flags.yaml, with the proof chain."""
import yaml

from ai.config import ROOT

RULES = yaml.safe_load((ROOT / "kb" / "red_flags.yaml").read_text(encoding="utf-8"))["rules"]
LEVELS = ("ROUTINE", "URGENT", "EMERGENCY")


def triage(facts) -> dict:
    """Fire rules until nothing new follows. Facts are present symptom ids, NEWS2 facts and patient conditions.
    Returns the highest level reached, every fired rule in firing order and the warnings that must be shown."""
    known, proof, fired, changed = set(facts), [], set(), True
    while changed:
        changed = False
        for r in RULES:
            needed, options = set(r.get("all", ())), set(r.get("any", ()))
            if r["id"] in fired or not needed <= known or (options and not options & known):
                continue
            proof.append({"rule": r["id"], "because": sorted(needed | (options & known)), "concludes": r["then"],
                          "level": r.get("level"), "source": r["source"]})
            known.add(r["then"])
            fired.add(r["id"])
            changed = True
    level = max((s["level"] or "ROUTINE" for s in proof), key=LEVELS.index, default="ROUTINE")
    return {"level": level, "proof": proof, "warnings": [r["warning"] for r in RULES if r["id"] in fired and "warning" in r]}
