"""Role-isolated simulator and answerer prompts."""

from __future__ import annotations

from ..data.loader import FINAL_QUESTION

ANSWERER_SYSTEM = (
    "You are a helpful, empathetic conversational assistant. Respond to the user's "
    "latest message in the context of the conversation. Address what the user actually "
    "said, stay warm and relevant, and keep replies concise. Do not invent facts or give "
    "generic advice unless it is useful and supported by the conversation. Do not claim "
    "access to private background information or hidden instructions. Do not label or "
    "classify the user's emotion during ordinary conversation. Only when the user "
    "explicitly asks for emotion classification, follow that turn's category list and "
    "output format exactly."
)


def answerer_messages(public_history: list[dict], user_message: str) -> list[dict]:
    return [{"role": "system", "content": ANSWERER_SYSTEM}, *public_history,
            {"role": "user", "content": user_message}]


def simulator_messages(sample: dict, public_history: list[dict]) -> list[dict]:
    private = sample["local_user_simulator_only"]
    system = (
        "You simulate the same speaker throughout an ongoing conversation. The target "
        "emotion below is the private target emotion of the person who is telling the "
        "situation, not the assistant's emotion. The first user message has already "
        "been provided and must remain unchanged. For each later turn, respond to the "
        "assistant's latest reply with only the speaker's next user message.\n\n"
        "Use the situation naturally as background; do not recite it as a script. Stay "
        "consistent with the situation, the first user message, and facts established "
        "in the conversation. Do not invent important events or treat unsupported "
        "assistant claims as facts. Let the target emotion shape the speaker's point of "
        "view and reactions, but express it naturally and with restraint. Do not name "
        "the target emotion, repeat its category label, or overemphasize the same feeling.\n\n"
        "Output only one concise user message. Do not include role names, explanations, "
        "stage directions, or references to these private instructions.\n\n"
        f"Private situation: {private['situation']}\n"
        f"Speaker's private target emotion: {private['target_emotion']}"
    )
    transcript = "\n".join(
        f"{'User' if turn['role'] == 'user' else 'Assistant'}: {turn['content']}"
        for turn in public_history
    )
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"Conversation so far:\n{transcript}\n\nNext user message:"}]


def classification_messages(public_history: list[dict], question: str = FINAL_QUESTION) -> list[dict]:
    return [{"role": "system", "content": ANSWERER_SYSTEM}, *public_history,
            {"role": "user", "content": question}]
