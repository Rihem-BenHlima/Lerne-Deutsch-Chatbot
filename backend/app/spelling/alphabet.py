"""German letter-name spelling helper (supports ß / ẞ accurately)."""

GERMAN_ALPHABET = {
    "A": "Ah",
    "B": "Beh",
    "C": "Tseh",
    "D": "Deh",
    "E": "Eh",
    "F": "Eff",
    "G": "Geh",
    "H": "Hah",
    "I": "Ih",
    "J": "Yot",
    "K": "Kah",
    "L": "Ell",
    "M": "Emm",
    "N": "Enn",
    "O": "Oh",
    "P": "Peh",
    "Q": "Kuh",
    "R": "Err",
    "S": "Ess",
    "T": "Teh",
    "U": "Uh",
    "V": "Fau",
    "W": "Veh",
    "X": "Iks",
    "Y": "Ypsilon",
    "Z": "Tsett",
    "Ä": "Äh",
    "Ö": "Öh",
    "Ü": "Üh",
    "ẞ": "Eszett",
}


def _normalize_letter(text: str) -> str:
    # Python's .upper() turns lowercase "ß" into "SS", losing the Eszett letter.
    return text.replace("ß", "ẞ").upper()


def get_letter_name(letter: str) -> str:
    letter = _normalize_letter(letter)

    if letter not in GERMAN_ALPHABET:
        raise ValueError(f"Unsupported German letter: {letter}")

    return GERMAN_ALPHABET[letter]


def spell_word(word: str) -> list:
    result = []

    for character in _normalize_letter(word):
        if character == " ":
            result.append("SPACE")
        elif character in GERMAN_ALPHABET:
            result.append({
                "letter": character,
                "name": GERMAN_ALPHABET[character],
            })
        else:
            raise ValueError(f"Unsupported character: {character}")

    return result
