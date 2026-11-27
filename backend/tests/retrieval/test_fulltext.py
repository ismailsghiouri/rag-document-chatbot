from app.retrieval.fulltext import build_tsquery


def test_words_are_or_ed_and_quoted() -> None:
    assert build_tsquery("durée préavis") == "'durée' | 'préavis'"


def test_question_words_and_elisions_are_dropped() -> None:
    assert build_tsquery("Quelle est la durée du préavis ?") == (
        "'est' | 'la' | 'durée' | 'du' | 'préavis'"
    )
    assert build_tsquery("Qu'est-ce que l'article 5 ?") == (
        "'qu' | 'est' | 'ce' | 'que' | 'article' | '5'"
    )


def test_les_is_dropped_although_postgres_keeps_it() -> None:
    assert build_tsquery("les clauses") == "'clauses'"


def test_english_function_words_are_dropped() -> None:
    assert build_tsquery("What is the notice period?") == "'notice' | 'period'"


def test_stop_words_match_without_accents_and_case() -> None:
    # "Où" and "Été" are compared unaccented with the stop word list.
    assert build_tsquery("Où ÉTÉ signé") == "'signé'"


def test_duplicates_are_removed_ignoring_accents() -> None:
    assert build_tsquery("préavis Preavis PRÉAVIS") == "'préavis'"


def test_tsquery_operators_cannot_be_injected() -> None:
    assert build_tsquery("chat & !chien | (souris) <-> 'x':*") == "'chat' | 'chien' | 'souris'"


def test_numbers_are_kept() -> None:
    assert build_tsquery("article 7 de 2024") == "'article' | '7' | 'de' | '2024'"


def test_question_without_searchable_word_gives_an_empty_query() -> None:
    assert build_tsquery("") == ""
    assert build_tsquery("  ?! ") == ""
    assert build_tsquery("What is it?") == ""
