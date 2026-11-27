import pytest

from eval.judge import (
    JUDGE_SYSTEM_PROMPT,
    JudgeOutputError,
    build_judge_prompt,
    judge_answer,
    parse_verdict,
)
from tests.fakes import FakeLLM
from tests.retrieval.factories import retrieved


class TestParseVerdict:
    def test_plain_json(self) -> None:
        verdict = parse_verdict('{"faithfulness": 1, "correctness": 0.5, "rationale": "ok"}')
        assert (verdict.faithfulness, verdict.correctness, verdict.rationale) == (1, 0.5, "ok")

    def test_json_in_a_code_fence(self) -> None:
        output = '```json\n{"faithfulness": 0.5, "correctness": 0}\n```'
        verdict = parse_verdict(output)
        assert (verdict.faithfulness, verdict.correctness) == (0.5, 0)

    def test_json_after_a_sentence(self) -> None:
        verdict = parse_verdict('Voici mon évaluation : {"faithfulness": 0, "correctness": 1}')
        assert (verdict.faithfulness, verdict.correctness) == (0, 1)

    @pytest.mark.parametrize(
        "output",
        [
            "La réponse est fidèle.",
            '{"faithfulness": 1}',
            '{"faithfulness": 2, "correctness": 1}',
            '{"faithfulness": "high", "correctness": 1}',
            "{faithfulness: 1, correctness: 1}",
        ],
    )
    def test_invalid_outputs(self, output: str) -> None:
        with pytest.raises(JudgeOutputError):
            parse_verdict(output)


def test_prompt_holds_the_numbered_context_and_both_answers() -> None:
    chunk = retrieved(1, content="Les journaux sont conservés un an.")
    prompt = build_judge_prompt("Durée ?", "Un an.", "Un an [1].", [chunk])
    assert "[1] doc.pdf, p. 1 — Les journaux sont conservés un an." in prompt
    assert "Question : Durée ?" in prompt
    assert "Réponse de référence : Un an." in prompt
    assert "Réponse de l'assistant : Un an [1]." in prompt


def test_judge_answer_calls_the_llm_with_the_judge_prompt() -> None:
    llm = FakeLLM(generated='{"faithfulness": 1, "correctness": 1, "rationale": "Étayée."}')
    verdict = judge_answer("Q ?", "R.", "A [1].", [retrieved(1, content="c")], llm=llm)
    assert verdict.faithfulness == 1
    [(prompt, system)] = llm.generate_calls
    assert system == JUDGE_SYSTEM_PROMPT
    assert "Réponse de l'assistant : A [1]." in prompt
