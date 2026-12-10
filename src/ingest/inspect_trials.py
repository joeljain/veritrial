import json
from pathlib import Path

path = Path("data/raw/breast_cancer_trials.jsonl")
with path.open() as f:
    first = json.loads(f.readline())

proto = first["protocolSection"]
print("ID:     ", proto["identificationModule"]["nctId"])
print("Title:  ", proto["identificationModule"].get("briefTitle"))
print("Status: ", proto["statusModule"].get("overallStatus"))
elig = proto.get("eligibilityModule", {})
print("Age:    ", elig.get("minimumAge"), "to", elig.get("maximumAge"))
print("Sex:    ", elig.get("sex"))
print("\nCriteria (first 800 chars):\n")
print(elig.get("eligibilityCriteria", "")[:800])
