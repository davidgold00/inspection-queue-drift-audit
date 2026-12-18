"""Build and verify an evidence-only review packet for an offline AI reviewer."""
import argparse
import json
from pathlib import Path

GUARDS = {
    "scope": "Previously inspected sites only; shadow file review, not a scheduling recommendation.",
    "outcomes": "Recorded failures are not unobserved violations or health outcomes.",
    "target": "At fixed review budget, require at least 10% additional recorded failures.",
    "privacy": "No site- or inspector-level outputs. Leave required visits unchanged.",
}
FIELDS = ("baseline_failures","challenger_failures","relative_lift","month_bootstrap_95","review_budget")

def packet(report):
    test=report["holdout_2025"]
    return {**GUARDS, **{f"holdout.{k}":test[k] for k in FIELDS}}

def prompt(facts):
    return {"task":"Find evidence for a manual audit, not a scheduling decision.",
            "instructions":"Return JSON {\"citations\": [ID,...]}. Cite at least target, scope, baseline_failures, challenger_failures and relative_lift. No prose or new facts.",
            "evidence":facts}

def verify(output, facts):
    if not isinstance(output,dict) or set(output)!={"citations"}:
        raise ValueError("Output must contain only citations")
    ids=output["citations"]
    required={"target","scope","holdout.baseline_failures","holdout.challenger_failures","holdout.relative_lift"}
    if not isinstance(ids,list) or any(not isinstance(i,str) or i not in facts for i in ids):
        raise ValueError("Unknown citation")
    if len(ids)!=len(set(ids)) or not required <= set(ids):
        raise ValueError("Missing required or duplicate citation")
    return {i:facts[i] for i in ids}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("result",type=Path)
    p.add_argument("--verify",type=Path,help="Optional JSON response from a local model")
    a=p.parse_args()
    facts=packet(json.loads(a.result.read_text()))
    print(json.dumps(verify(json.loads(a.verify.read_text()),facts) if a.verify else prompt(facts),indent=2))
