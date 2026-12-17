#!/usr/bin/env python3
"""List similar ideophone readings that the provisional family rule separated."""

import csv
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/japanese_sensory_modeling.csv"
OUTPUT = ROOT / "data/review/cross_family_similarity_candidates.csv"

with INPUT.open(encoding="utf-8-sig", newline="") as handle:
    words = [
        row for row in csv.DictReader(handle)
        if row["use_in_primary_analysis"] == "1" and row["is_ideophone"] == "1"
    ]

pairs = []
for i, left in enumerate(words):
    for right in words[i + 1:]:
        if left["family_candidate_key"] == right["family_candidate_key"]:
            continue
        similarity = SequenceMatcher(
            None, left["reading_kana"], right["reading_kana"]
        ).ratio()
        if similarity < 0.67:
            continue
        pairs.append({
            "left_word_id": left["word_id"],
            "left_reading": left["reading_kana"],
            "left_family_candidate": left["family_candidate_key"],
            "left_fold": left["outer_fold_provisional"],
            "right_word_id": right["word_id"],
            "right_reading": right["reading_kana"],
            "right_family_candidate": right["family_candidate_key"],
            "right_fold": right["outer_fold_provisional"],
            "reading_similarity": round(similarity, 4),
            "cross_fold": int(
                left["outer_fold_provisional"] != right["outer_fold_provisional"]
            ),
            "same_family_after_review": "",
            "review_note": "",
        })

pairs.sort(
    key=lambda row: (-row["cross_fold"], -row["reading_similarity"],
                     row["left_reading"], row["right_reading"])
)
with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(pairs[0]) if pairs else [])
    writer.writeheader()
    writer.writerows(pairs)
print(f"Wrote {len(pairs)} candidates to {OUTPUT}")
print("Similarity is only a review aid; it does not establish word families.")
