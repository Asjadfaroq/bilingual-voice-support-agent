import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from livekit.agents.llm import ChatContext, ChatMessage
from livekit.agents.voice import SpeechHandle

ARABIC_DIACRITICS = re.compile("[\u064b-\u0652\u0640]")
# Alef forms, taa marbuta and alef maqsura are spelled interchangeably in transcripts.
ARABIC_LETTER_VARIANTS = str.maketrans(
    {
        "\u0623": "\u0627",
        "\u0625": "\u0627",
        "\u0622": "\u0627",
        "\u0629": "\u0647",
        "\u0649": "\u064a",
    }
)

AFFIRMATIVE_WORDS = frozenset(
    {"yes", "yeah", "yep", "yup", "sure", "correct", "right", "ok", "okay", "confirm", "confirmed"}
    | {"نعم", "ايوه", "ايوا", "اي", "ايه", "تمام", "اكيد", "صح", "طيب", "موافق", "اوكي"}
)
AFFIRMATIVE_PHRASES = ("go ahead", "please do", "do it", "that's right", "يا ريت")
# Any of these makes the answer a no or a hesitation, never an explicit yes.
NEGATING_WORDS = frozenset(
    {"no", "nope", "not", "don't", "dont", "wait", "cancel", "but", "actually", "wrong", "stop"}
    | {"لا", "لأ", "مو", "مش", "ليس", "لحظه", "انتظر", "بس", "الغ", "الغي", "غلط", "خطا", "مب"}
)

PerformWrite = Callable[[], Awaitable[str]]
WriteKind = Literal["contact", "ticket", "callback"]
ConfirmationDecision = Literal[
    "saved",
    "declined",
    "waiting_for_answer",
    "nothing_pending",
    "read_back_again",
    "read_back_not_heard",
]

NOTHING_TO_CONFIRM = (
    "There is no request waiting for confirmation. Do not tell the caller anything was saved."
)
WAITING_FOR_ANSWER = (
    "The caller has not answered the read-back yet. Read it back and wait for their answer."
)
NOT_CONFIRMED = (
    "The caller did not give a clear yes, so nothing was saved. Tell them nothing was "
    "created and ask what they would like to change."
)
READ_BACK_NOT_HEARD = (
    "The caller answered before the read-back finished, twice, so nothing was saved. Ask them "
    "to listen to the whole read-back and answer after it ends, then prepare the request again."
)


@dataclass(frozen=True)
class PendingWrite:
    kind: WriteKind
    read_back: str
    perform: PerformWrite
    asked_after_message_id: str | None
    read_back_speech: SpeechHandle
    is_second_read_back: bool = False


def normalize_words(text: str) -> str:
    without_marks = ARABIC_DIACRITICS.sub("", text.lower()).translate(ARABIC_LETTER_VARIANTS)
    return " ".join(re.findall(r"[\w']+", without_marks))


def is_explicit_yes(answer: str) -> bool:
    words = normalize_words(answer)
    tokens = set(words.split())
    if tokens & NEGATING_WORDS:
        return False
    return bool(tokens & AFFIRMATIVE_WORDS) or any(
        phrase in words for phrase in AFFIRMATIVE_PHRASES
    )


def caller_messages(history: ChatContext) -> list[ChatMessage]:
    return [item for item in history.items if isinstance(item, ChatMessage) and item.role == "user"]


def propose_write(
    kind: WriteKind,
    read_back: str,
    perform: PerformWrite,
    history: ChatContext,
    read_back_speech: SpeechHandle,
    is_second_read_back: bool = False,
) -> PendingWrite:
    messages = caller_messages(history)
    asked_after = messages[-1].id if messages else None
    return PendingWrite(
        kind, read_back, perform, asked_after, read_back_speech, is_second_read_back
    )


def answer_to_read_back(history: ChatContext, pending: PendingWrite) -> ChatMessage | None:
    messages = caller_messages(history)
    asked_ids = [message.id for message in messages]
    if pending.asked_after_message_id is None:
        return messages[0] if messages else None
    if pending.asked_after_message_id not in asked_ids:
        return None
    position = asked_ids.index(pending.asked_after_message_id)
    return messages[position + 1] if position + 1 < len(messages) else None


@dataclass(frozen=True)
class ConfirmationResult:
    reply_for_llm: str
    decision: ConfirmationDecision
    caller_answer: str | None = None

    @property
    def pending_resolved(self) -> bool:
        return self.decision not in ("waiting_for_answer", "read_back_again")


async def confirm_before_write(
    pending: PendingWrite | None, history: ChatContext
) -> ConfirmationResult:
    if pending is None:
        return ConfirmationResult(NOTHING_TO_CONFIRM, "nothing_pending")
    answer = answer_to_read_back(history, pending)
    if answer is None:
        return ConfirmationResult(WAITING_FOR_ANSWER, "waiting_for_answer")
    answer_text = answer.text_content or ""
    # Only the caller's very next turn counts, so a later yes can never approve an old read-back.
    if not is_explicit_yes(answer_text):
        return ConfirmationResult(NOT_CONFIRMED, "declined", answer_text)
    # A yes spoken over the read-back approves details the caller never fully heard. It is
    # read again once; a second yes spoken over it drops the request.
    if pending.read_back_speech.interrupted and pending.is_second_read_back:
        return ConfirmationResult(READ_BACK_NOT_HEARD, "read_back_not_heard", answer_text)
    if pending.read_back_speech.interrupted:
        return ConfirmationResult("", "read_back_again", answer_text)
    return ConfirmationResult(await pending.perform(), "saved", answer_text)


def spell_for_read_back(value: str) -> str:
    spoken_symbols = {"@": "at", ".": "dot", "-": "dash", "_": "underscore", "+": "plus"}
    return " ".join(spoken_symbols.get(character, character) for character in value)
