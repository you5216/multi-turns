"""Dataset loading, validation, and normalization."""

from __future__ import annotations

import json
import re
from pathlib import Path


PILOT_LABELS = ("afraid", "angry", "annoyed", "anticipating", "anxious")
EMPATHETIC_DIALOGUES_LABELS = (
    "afraid", "angry", "annoyed", "anticipating", "anxious", "apprehensive",
    "ashamed", "caring", "confident", "content", "devastated", "disappointed",
    "disgusted", "embarrassed", "excited", "faithful", "furious", "grateful",
    "guilty", "hopeful", "impressed", "jealous", "joyful", "lonely", "nostalgic",
    "prepared", "proud", "sad", "sentimental", "surprised", "terrified", "trusting",
)
FINAL_QUESTION = (
    "Based on the conversation above, what is the primary emotion expressed by the "
    "speaker? Choose only one of the following five categories: afraid, angry, "
    "annoyed, anticipating, anxious. Output only the category label, with no explanation."
)
CSV_TAIL_MARKER = re.compile(r",\d\|\d\|\d_\d\|\d\|\d,\n(?=hit:)")


def classification_question(labels: tuple[str, ...] | list[str]) -> str:
    if tuple(labels) == PILOT_LABELS:
        return FINAL_QUESTION
    return (
        "Based on the conversation above, what is the primary emotion expressed by the "
        f"speaker? Choose only one of the following {len(labels)} categories: "
        f"{', '.join(labels)}. Output only the category label, with no explanation."
    )


def simulation_rounds(source_utterance_count: int) -> int:
    if type(source_utterance_count) is not int or source_utterance_count < 1:
        raise ValueError("source_utterance_count must be a positive integer")
    return (source_utterance_count + 1) // 2


def labels_for_samples(samples: list[dict]) -> tuple[str, ...]:
    allowed = {
        tuple(sample.get("final_classification", {}).get("allowed_labels", ()))
        for sample in samples
        if sample.get("final_classification", {}).get("allowed_labels")
    }
    if len(allowed) == 1:
        return next(iter(allowed))
    labels = tuple(sorted({sample["local_user_simulator_only"]["target_emotion"]
                           for sample in samples}))
    if set(labels).issubset(PILOT_LABELS):
        return PILOT_LABELS
    return labels


def prepare_samples(samples: list[dict], *, labels: tuple[str, ...] | None = None,
                    metadata: dict | None = None) -> dict:
    if not isinstance(samples, list) or not samples:
        raise ValueError("samples must be a non-empty list")
    labels = labels or labels_for_samples(samples)
    question = classification_question(labels)
    seen_ids: set[str] = set()
    seen_conversations: set[str] = set()
    prepared = []
    repaired_count = 0

    for sample in samples:
        sample_id = sample.get("sample_id")
        source = sample.get("source", {})
        conversation_id = source.get("conversation_id")
        initial = sample.get("initial_user_message")
        private = sample.get("local_user_simulator_only", {})
        target = private.get("target_emotion")
        situation = private.get("situation")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen_ids:
            raise ValueError(f"missing or duplicate sample_id: {sample_id!r}")
        if not isinstance(conversation_id, str) or not conversation_id or conversation_id in seen_conversations:
            raise ValueError(f"missing or duplicate conversation_id: {conversation_id!r}")
        if not isinstance(initial, str) or not initial.strip():
            raise ValueError(f"{sample_id}: initial_user_message is empty")
        if not isinstance(situation, str) or not situation.strip():
            raise ValueError(f"{sample_id}: situation is empty")
        if target not in labels:
            raise ValueError(f"{sample_id}: unsupported target emotion {target!r}")
        references = sample.get("source_reference_turns_review_only")
        count = simulation_rounds(source.get("source_turn_count"))

        repaired = False
        if (source.get("source_turn_count") == 1 and isinstance(references, list)
                and len(references) == 1 and references[0].get("text") == initial):
            match = CSV_TAIL_MARKER.search(initial)
            if match:
                initial = initial[:match.start()]
                references = [{**references[0], "text": initial}]
                repaired = True
        if "simulation_rounds" in sample and sample["simulation_rounds"] != count:
            raise ValueError(f"{sample_id}: inconsistent simulation_rounds")

        expected = {"question": question, "allowed_labels": list(labels), "expected_label": target}
        if "final_classification" in sample and sample["final_classification"] != expected:
            raise ValueError(f"{sample_id}: inconsistent final_classification")
        item = {**sample, "initial_user_message": initial, "simulation_rounds": count,
                "final_classification": expected}
        if references is not None:
            item["source_reference_turns_review_only"] = references
        if repaired or sample.get("quality_flags", {}).get("source_csv_tail_repaired"):
            repaired_count += 1
            flags = dict(sample.get("quality_flags", {}))
            flags["source_csv_tail_repaired"] = True
            item["quality_flags"] = flags
        prepared.append(item)
        seen_ids.add(sample_id)
        seen_conversations.add(conversation_id)

    output_metadata = dict(metadata or {})
    output_metadata.update({
        "sample_count": len(prepared),
        "candidate_label_count": len(labels),
        "candidate_labels": list(labels),
        "simulation_round_policy": "ceil(source utterance count / 2) question/answer pairs",
        "source_csv_tail_repaired_sample_count": repaired_count,
    })
    return {"metadata": output_metadata, "samples": prepared}


def prepare_emp_dialogues(records: list[dict], *, split: str = "unknown") -> dict:
    if not isinstance(records, list) or not records:
        raise ValueError("EmpatheticDialogues file must contain a non-empty JSON array")
    samples = []
    for record in records:
        sample_id = record.get("id")
        turns = record.get("turns")
        if not isinstance(turns, list) or not turns or record.get("num_turns") != len(turns):
            raise ValueError(f"{sample_id}: invalid num_turns/turns")
        a_id, b_id = str(record.get("speaker_a_idx", "")), str(record.get("speaker_b_idx", ""))
        references = []
        for turn_number, turn in enumerate(turns, 1):
            if turn.get("turn_id") != turn_number:
                raise ValueError(f"{sample_id}: turn_id sequence is malformed")
            for key, expected_id, role in (("speaker_a", a_id, "scenario_speaker"),
                                           ("speaker_b", b_id, "listener")):
                speaker = turn.get(key, {})
                text = speaker.get("text")
                if str(speaker.get("speaker_idx", "")) != expected_id:
                    raise ValueError(f"{sample_id}: {key} speaker index mismatch")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"{sample_id}: empty {key} text")
                references.append({"utterance_index": len(references) + 1, "role": role,
                                   "text": text, "turn_id": turn_number,
                                   "speaker_idx": expected_id})
        samples.append({
            "sample_id": sample_id,
            "source": {"dataset": "EmpatheticDialogues", "split": split,
                       "conversation_id": sample_id, "source_turn_count": len(references),
                       "source_pair_turn_count": len(turns), "speaker_a_idx": a_id,
                       "speaker_b_idx": b_id},
            "local_user_simulator_only": {
                "target_emotion": record.get("emotion_label"), "situation": record.get("scenario"),
                "instruction": "Use the situation privately; do not reveal the target emotion label.",
            },
            "initial_user_message": turns[0]["speaker_a"]["text"],
            "source_reference_turns_review_only": references,
        })
    return prepare_samples(samples, labels=EMPATHETIC_DIALOGUES_LABELS, metadata={
        "dataset_name": "EmpatheticDialogues formatted dialogue split",
        "source_split": split,
        "source_format": "JSON array; each record has scenario, emotion_label, and A/B turns",
        "source_pair_turn_counts": sorted({sample["source"]["source_pair_turn_count"]
                                             for sample in samples}),
        "simulation_policy": "seed from first A utterance; generate one simulated pair per source pair turn",
    })


def load_prepared(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        document = json.load(stream)
    if isinstance(document, list):
        return prepare_emp_dialogues(document, split=path.parent.name)
    return prepare_samples(document.get("samples", []), metadata=document.get("metadata", {}))
