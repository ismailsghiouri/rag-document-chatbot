from app.ingestion.cleaning import clean_pages, clean_text
from app.ingestion.extraction import PageText, extract_pages


def _pages(*texts: str) -> list[PageText]:
    return [PageText(page_number=i, text=t) for i, t in enumerate(texts, start=1)]


def test_repeated_header_and_numbered_footer_are_removed() -> None:
    pages = _pages(
        "Rapport 2025\n\nIntroduction du rapport.\n\nPage 1 / 3",
        "Rapport 2025\n\nRésultats de l'année.\n\nPage 2 / 3",
        "Rapport 2025\n\nPerspectives.\n\nPage 3 / 3",
    )

    cleaned = clean_pages(pages)

    assert [p.text for p in cleaned] == [
        "Introduction du rapport.",
        "Résultats de l'année.",
        "Perspectives.",
    ]
    assert [p.page_number for p in cleaned] == [1, 2, 3]


def test_bare_page_numbers_are_removed() -> None:
    cleaned = clean_pages(_pages("Texte A.\n\n1", "Texte B.\n\n2", "Texte C.\n\n3"))

    assert [p.text for p in cleaned] == ["Texte A.", "Texte B.", "Texte C."]


def test_lines_below_the_repetition_threshold_are_kept() -> None:
    # "Titre" is at the top of 2 pages out of 5, below the 50 % threshold.
    pages = _pages("Titre\n\nUn.", "Alpha\n\nDeux.", "Beta\n\nTrois.", "Titre\n\nQuatre.", "Cinq.")

    cleaned = clean_pages(pages)

    assert cleaned[0].text == "Titre\n\nUn."
    assert cleaned[3].text == "Titre\n\nQuatre."


def test_single_page_document_keeps_its_first_line() -> None:
    (page,) = clean_pages(_pages("Titre\n\nContenu."))

    assert page.text == "Titre\n\nContenu."


def test_repeated_text_in_the_middle_of_pages_is_kept() -> None:
    bodies = [
        ("Chats", "Chiens", "Oiseaux", "Poissons"),
        ("Pommes", "Poires", "Prunes", "Cerises"),
        ("Rouge", "Vert", "Bleu", "Jaune"),
    ]
    pages = _pages(*(f"{a}\n\n{b}\n\nAvertissement légal.\n\n{c}\n\n{d}" for a, b, c, d in bodies))

    cleaned = clean_pages(pages)

    assert all("Avertissement légal." in p.text for p in cleaned)


def test_cleaning_stops_at_the_first_non_repeated_line() -> None:
    words = ("Un", "Deux", "Trois")
    pages = _pages(*(f"{word}\n\nEn-tête répété\n\nCorps {word}." for word in words))

    cleaned = clean_pages(pages)

    assert cleaned[0].text == "Un\n\nEn-tête répété\n\nCorps Un."


def test_hyphenated_words_are_rejoined() -> None:
    assert clean_text("une infor-\nmation utile") == "une information utile"


def test_hyphen_before_capitalized_word_is_kept() -> None:
    assert clean_text("Jean-\nPierre arrive") == "Jean-Pierre arrive"


def test_lines_are_unwrapped_but_paragraphs_kept() -> None:
    text = "Première ligne\nsuite de la phrase.\n\n\nSecond paragraphe\nsur deux lignes."

    assert clean_text(text) == (
        "Première ligne suite de la phrase.\n\nSecond paragraphe sur deux lignes."
    )


def test_list_items_stay_on_their_own_line() -> None:
    text = "Objectifs :\n- réduire les coûts\n- recruter\n2) ouvrir un bureau"

    assert clean_text(text) == "Objectifs :\n- réduire les coûts\n- recruter\n2) ouvrir un bureau"


def test_whitespace_ligatures_and_soft_hyphens_are_normalized() -> None:
    text = "  Le\tbudget \u00a0 était  e\ufb03cace et effi\u00adcient.  "

    assert clean_text(text) == "Le budget était efficace et efficient."


def test_sample_pdf_is_cleaned(sample_pdf: bytes) -> None:
    cleaned = clean_pages(extract_pages(sample_pdf))
    full_text = "\n".join(p.text for p in cleaned)

    assert "Rapport annuel 2025" not in full_text
    assert "Page 1 / 3" not in full_text
    assert "l'information financière" in full_text
    assert cleaned[0].text.startswith("Introduction")
