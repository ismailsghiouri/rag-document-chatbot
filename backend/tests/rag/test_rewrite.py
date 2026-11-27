import pytest

from app.db.models import MessageRole
from app.llm.base import LLMError
from app.rag.rewrite import (
    HISTORY_MESSAGE_MAX_LENGTH,
    REWRITE_SYSTEM_PROMPT,
    REWRITTEN_MAX_LENGTH,
    HistoryMessage,
    build_rewrite_prompt,
    clean_rewritten_question,
    format_history,
    rewrite_question,
)
from tests.fakes import FakeLLM

HISTORY = [
    HistoryMessage(MessageRole.USER, "Quel est le prix de l'abonnement Pro ?"),
    HistoryMessage(MessageRole.ASSISTANT, "L'abonnement Pro coûte 20 € par mois [1][2]."),
]


def test_history_is_one_line_per_message_without_citations() -> None:
    assert format_history(HISTORY) == (
        "Utilisateur : Quel est le prix de l'abonnement Pro ?\n"
        "Assistant : L'abonnement Pro coûte 20 € par mois."
    )


def test_long_messages_are_shortened_in_the_history() -> None:
    long_answer = HistoryMessage(MessageRole.ASSISTANT, "mot " * 1000)

    line = format_history([long_answer])

    assert len(line) <= len("Assistant : ") + HISTORY_MESSAGE_MAX_LENGTH
    assert line.endswith("…")


def test_rewrite_prompt_gives_the_history_then_the_last_question() -> None:
    prompt = build_rewrite_prompt("  et son engagement ? ", HISTORY)

    assert prompt == (
        "Historique :\n\n"
        "Utilisateur : Quel est le prix de l'abonnement Pro ?\n"
        "Assistant : L'abonnement Pro coûte 20 € par mois.\n\n"
        "Dernière question : et son engagement ?\n\n"
        "Question autonome :"
    )


@pytest.mark.parametrize(
    "output",
    [
        "Quelle est la durée d'engagement de l'abonnement Pro ?",
        "  Quelle est la durée d'engagement de l'abonnement Pro ?\n",
        "« Quelle est la durée d'engagement de l'abonnement Pro ? »",
        "\"Quelle est la durée d'engagement de l'abonnement Pro ?\"",
        "Question autonome : Quelle est la durée d'engagement de l'abonnement Pro ?",
        "question reformulée: Quelle est la durée d'engagement de l'abonnement Pro ?",
        "Quelle est la durée d'engagement de l'abonnement Pro ?\n\nJ'ai remplacé « son ».",
    ],
)
def test_the_question_is_extracted_from_the_model_output(output: str) -> None:
    assert (
        clean_rewritten_question(output, fallback="et son engagement ?")
        == "Quelle est la durée d'engagement de l'abonnement Pro ?"
    )


@pytest.mark.parametrize("output", ["", "   \n ", "« »", "x" * (REWRITTEN_MAX_LENGTH + 1)])
def test_an_unusable_output_falls_back_to_the_question(output: str) -> None:
    assert clean_rewritten_question(output, fallback="et son prix ?") == "et son prix ?"


def test_a_follow_up_question_is_rewritten_by_the_llm() -> None:
    llm = FakeLLM(generated="Quelle est la durée d'engagement de l'abonnement Pro ?")

    question = rewrite_question("et son engagement ?", HISTORY, llm=llm)

    assert question == "Quelle est la durée d'engagement de l'abonnement Pro ?"
    assert llm.generate_calls == [
        (build_rewrite_prompt("et son engagement ?", HISTORY), REWRITE_SYSTEM_PROMPT)
    ]
    # Rewriting only generates: nothing is streamed.
    assert llm.calls == []


def test_without_history_the_question_is_kept_without_calling_the_llm() -> None:
    llm = FakeLLM()

    assert rewrite_question("  Quel est le prix ? ", [], llm=llm) == "Quel est le prix ?"
    assert llm.generate_calls == []


def test_rewrite_propagates_llm_errors() -> None:
    with pytest.raises(LLMError):
        rewrite_question("et son prix ?", HISTORY, llm=FakeLLM(generate_fails=True))
