"""Answer simple factual questions straight from the course data (A1-B2).

No LLM: these return in milliseconds and cannot be hallucinated. Each pattern is
deliberately strict; anything unclear falls through to retrieval + LLM."""

import re

from backend.app.rag import clock, store
from backend.app.rag.corpus import phrase_hash, phrase_key

_Q = r"[\"'“”‘’„]?"
_END = r"\s*[?.!]*$"

PRONOUN_QUESTION = re.compile(r"\b(?:personal\s+pronouns?|pronouns?|personalpronomen|pronomen)\b", re.I)
SPECIFIC_PRONOUN = re.compile(
    r"\b(?:possessive|reflexive|relative|demonstrative|indefinite|interrogative|"
    r"possessivpronomen|reflexivpronomen|relativpronomen|pronounc\w*|"
    r"dative|dativ|accusative|akkusativ|genitive|genitiv|"
    r"for\s+(?:i|you|he|she|it|we|they|ich|du|er|sie|es|wir|ihr))\b",
    re.I,
)

# Dedicated, unambiguous lookup patterns for Dativ / Akkusativ tables.
DATIVE_PRONOUNS_RE = re.compile(
    r"^(?:(?:what are|show|explain|list|give me)\s+)?(?:the\s+)?"
    r"(?:(?:dative|dativ)\s+(?:personal\s+)?(?:pronouns?|pronomen)|"
    r"(?:personal\s+)?(?:pronouns?|pronomen)\s+(?:in\s+(?:the\s+)?|im\s+)(?:dative|dativ)|"
    r"personalpronomen\s+im\s+dativ)(?:\s+in\s+german)?\s*[?.!]*$",
    re.I,
)
ACCUSATIVE_PRONOUNS_RE = re.compile(
    r"^(?:(?:what are|show|explain|list|give me)\s+)?(?:the\s+)?"
    r"(?:(?:accusative|akkusativ)\s+(?:personal\s+)?(?:pronouns?|pronomen)|"
    r"(?:personal\s+)?(?:pronouns?|pronomen)\s+(?:in\s+(?:the\s+)?|im\s+)(?:accusative|akkusativ)|"
    r"personalpronomen\s+im\s+akkusativ)(?:\s+in\s+german)?\s*[?.!]*$",
    re.I,
)
DATIVE_ARTICLES_RE = re.compile(
    r"^(?:(?:what are|show|explain|list|give me|wie bildet man|wie verändert sich|wie verändern sich)\s+)?(?:der|die|den|the)?\s*"
    r"(?:(?:dative|dativ)\s+(?:definite\s+|indefinite\s+)?(?:articles?|artikel)|"
    r"(?:articles?|artikel)\s+(?:in\s+(?:the\s+)?|im\s+)(?:dative|dativ)(?:\s*:\s*der,?\s*die,?\s*das)?|"
    r"(?:bestimmten?|unbestimmten?)\s+artikel\w*\s+im\s+dativ)(?:\s+in\s+german)?\s*[?.!]*$",
    re.I,
)
ACCUSATIVE_ARTICLES_RE = re.compile(
    r"^(?:(?:what are|show|explain|list|give me|wie bildet man|wie verändert sich|wie verändern sich)\s+)?(?:der|die|den|the)?\s*"
    r"(?:(?:accusative|akkusativ)\s+(?:definite\s+|indefinite\s+)?(?:articles?|artikel)|"
    r"(?:articles?|artikel)\s+(?:in\s+(?:the\s+)?|im\s+)(?:accusative|akkusativ)(?:\s*:\s*der,?\s*die,?\s*das)?|"
    r"(?:bestimmten?|unbestimmten?)\s+artikel\w*\s+im\s+akkusativ)(?:\s+in\s+german)?\s*[?.!]*$",
    re.I,
)
DAT_AKK_COMPARE_RE = re.compile(
    r"^(?:what is the difference between|difference between|compare|was ist der unterschied zwischen)\s+"
    r"(?:(?:the\s+|der\s+|den\s+)?(?:dative|dativ)\s+(?:and|und|vs\.?)\s+(?:the\s+|den\s+)?(?:accusative|akkusativ)|"
    r"(?:the\s+|den\s+)?(?:accusative|akkusativ)\s+(?:and|und|vs\.?)\s+(?:the\s+|der\s+|den\s+)?(?:dative|dativ))"
    r"(?:\s+(?:case|cases|pronouns?|pronomen|articles?|artikel))?(?:\s+in\s+german)?\s*[?.!]*$",
    re.I,
)

PRONOUN_TABLE = """German personal pronouns replace a noun. They change form depending on the job they do in the sentence (the case).

| English | Nominative (who does it) | Accusative (whom / what) | Dative (to / for whom) |
|---|---|---|---|
| I | ich | mich | mir |
| you (informal, one person) | du | dich | dir |
| he | er | ihn | ihm |
| she | sie | sie | ihr |
| it | es | es | ihm |
| we | wir | uns | uns |
| you (informal, several people) | ihr | euch | euch |
| they | sie | sie | ihnen |
| you (formal) | Sie | Sie | Ihnen |

Examples:
- Ich lerne Deutsch. = I am learning German. (nominative: ich does the action)
- Ich sehe dich. = I see you. (accusative: dich is what I see)
- Ich gebe ihm das Buch. = I give him the book. (dative: ihm receives it)

Good to know: **sie** can mean she or they. The verb tells you which: sie ist = she is, sie sind = they are. **Sie** with a capital letter is the polite "you". A few verbs and prepositions always take the dative, for example helfen and mit: Ich helfe dir. = I help you. Ich gehe mit ihm. = I go with him."""

DATIVE_PRONOUN_TABLE = """**Dative personal pronouns** (**Personalpronomen im Dativ**) answer **Wem?** (to/for whom?). They are used for the indirect object and after dative verbs or dative prepositions.

| Nominative | Dative | English | Example |
|---|---|---|---|
| ich | **mir** | to/for me | Kannst du **mir** helfen? |
| du | **dir** | to/for you | Ich danke **dir**. |
| er | **ihm** | to/for him | Das Buch gehört **ihm**. |
| sie | **ihr** | to/for her | Ich gebe **ihr** einen Kaffee. |
| es | **ihm** | to/for it | Ich helfe **ihm** (dem Kind). |
| wir | **uns** | to/for us | Das gefällt **uns**. |
| ihr | **euch** | to/for you (pl.) | Ich antworte **euch**. |
| sie | **ihnen** | to/for them | Wir helfen **ihnen**. |
| Sie | **Ihnen** | to/for you (formal) | Ich danke **Ihnen**. |

**Do not confuse:** **ihr** = *to her* (dative of *sie*) vs. **ihr** = *you all* (nominative plural) vs. **Ihr/ihr** = *her/their/your* (possessive). Context and verb ending tell you which."""

ACCUSATIVE_PRONOUN_TABLE = """**Accusative personal pronouns** (**Personalpronomen im Akkusativ**) answer **Wen oder was?** (whom or what?). They are used for the direct object and after accusative prepositions (*durch, für, gegen, ohne, um*).

| Nominative | Accusative | English | Example |
|---|---|---|---|
| ich | **mich** | me | Siehst du **mich**? |
| du | **dich** | you | Ich liebe **dich**. |
| er | **ihn** | him | Ich kenne **ihn**. |
| sie | **sie** | her | Er besucht **sie**. |
| es | **es** | it | Ich kaufe **es** (das Buch). |
| wir | **uns** | us | Sie hört **uns**. |
| ihr | **euch** | you (pl.) | Ich lade **euch** ein. |
| sie | **sie** | them | Wir sehen **sie**. |
| Sie | **Sie** | you (formal) | Ich frage **Sie**. |

In the **accusative**, *ich → mich*, *du → dich*, *er → ihn*, *wir → uns* and *ihr → euch* change. *sie, es, sie, Sie* stay the same."""

DATIVE_ARTICLES_TABLE = """**Dative articles** (**Dativ Artikel**) answer **Wem?** (to/for whom?) and **Wo?** (location with two-way prepositions). **All four genders/plural change.**

| Gender | Nominative | Definite (Dative) | Indefinite / Negative (Dative) | Example |
|---|---|---|---|---|
| Masculine | der / ein / kein | **dem** | **einem / keinem** | Ich helfe **dem** Mann. |
| Feminine | die / eine / keine | **der** | **einer / keiner** | Ich danke **der** Frau. |
| Neuter | das / ein / kein | **dem** | **einem / keinem** | Das Buch gehört **dem** Kind. |
| Plural | die / — / keine | **den** (+ **-n** on noun) | **— / keinen** (+ **-n**) | Ich spiele mit **den** Kinder**n**. |

**Note on plural:** Add **-n** to the noun in dative plural unless it already ends in **-n** or **-s** (e.g., *die Kinder → den Kindern*, *die Autos → den Autos*)."""

ACCUSATIVE_ARTICLES_TABLE = """**Accusative articles** (**Akkusativ Artikel**) answer **Wen oder was?** (whom or what?) and **Wohin?** (direction with two-way prepositions). **Only masculine changes.**

| Gender | Nominative | Definite (Accusative) | Indefinite / Negative (Accusative) | Example |
|---|---|---|---|---|
| Masculine | der / ein / kein | **den** | **einen / keinen** | Ich sehe **den** Mann. / Ich kaufe **einen** Apfel. |
| Feminine | die / eine / keine | **die** | **eine / keine** | Ich suche **die** Tasche. |
| Neuter | das / ein / kein | **das** | **ein / kein** | Wir kaufen **das** Buch. |
| Plural | die / — / keine | **die** | **— / keine** | Ich habe **keine** Geschwister. |

**Remember:** Masc. **der → den**, **ein → einen**, **kein → keinen**. Everything else stays the same as Nominative."""

DAT_AKK_COMPARE_TABLE = """**Akkusativ vs. Dativ** — quick side-by-side comparison:

| Feature | Akkusativ (Direct Object) | Dativ (Indirect Object) |
|---|---|---|
| Question word | **Wen oder was?** (whom/what?) | **Wem?** (to/for whom?) |
| Two-way prep. | **Wohin?** (movement/direction) | **Wo?** (static location) |
| Masc. article | **den / einen / keinen** | **dem / einem / keinem** |
| Fem. article | **die / eine / keine** | **der / einer / keiner** |
| Neuter article | **das / ein / kein** | **dem / einem / keinem** |
| Plural article | **die / — / keine** | **den / — / keinen** (+ **-n**) |
| Pronouns | **mich, dich, ihn, sie, es, uns, euch, sie, Sie** | **mir, dir, ihm, ihr, ihm, uns, euch, ihnen, Ihnen** |
| Always triggers | *durch, für, gegen, ohne, um* | *aus, bei, mit, nach, seit, von, zu, gegenüber* |
| Example verbs | *sehen, kaufen, haben, besuchen, fragen* | *helfen, danken, gefallen, gehören, antworten, zuhören* |

**Examples:**
- Ich sehe **den** Mann. (*Accusative*) vs. Ich helfe **dem** Mann. (*Dative*)
- Ich lege das Buch auf **den** Tisch. (*Wohin? → Accusative*) vs. Das Buch liegt auf **dem** Tisch. (*Wo? → Dative*)
- Er fragt **mich**. (*Accusative*) vs. Er antwortet **mir**. (*Dative*)"""


def _pronoun_overview(question: str) -> bool:
    """Only the general overview question; specific case/pronunciation questions go elsewhere."""
    return (
        bool(PRONOUN_QUESTION.search(question))
        and not SPECIFIC_PRONOUN.search(question)
        and len(question.split()) <= 10
    )


ARTICLE = [
    rf"^(?:what(?: is|'s)|which is) the (?:gender|article) (?:of|for) (?:the word )?{_Q}([\wäöüß-]+){_Q}{_END}",
    rf"^(?:is it |which article(?: does| has)? )(?:der,? die,? (?:or )?das )?(?:for )?{_Q}([A-ZÄÖÜ][\wäöüß-]+){_Q}(?: have| take)?{_END}",
    rf"^(?:der,? die,? oder das|welchen artikel hat)[:,]? {_Q}([\wäöüß-]+){_Q}{_END}",
    rf"^what(?: is|'s) the plural of {_Q}([\wäöüß-]+){_Q}{_END}",
]
CONJUGATE = [
    rf"^(?:please )?(?:how (?:do (?:you|i)|to) )?conjugat\w* (?:the (?:german )?verb )?{_Q}([a-zäöüß]+){_Q}(?: in (?:german|the present(?: tense)?))?{_END}",
    rf"^(?:what is the )?conjugation of (?:the verb )?{_Q}([a-zäöüß]+){_Q}{_END}",
    rf"^wie konjugiert man (?:das verb )?{_Q}([a-zäöüß]+){_Q}(?: im präsens)?{_END}",
]
TO_GERMAN = [
    rf"^how (?:do|can|would) (?:you|i|we) say {_Q}(.+?){_Q} in german{_END}",
    rf"^(?:what is|what's) {_Q}(.+?){_Q} in german{_END}",
    rf"^translate {_Q}(.+?){_Q} (?:in)?to german{_END}",
    rf"^wie sagt man {_Q}(.+?){_Q} auf deutsch{_END}",
]
TO_ENGLISH = [
    rf"^what does {_Q}(.+?){_Q} mean(?: in english)?{_END}",
    rf"^what is the meaning of {_Q}(.+?){_Q}{_END}",
    rf"^translate {_Q}(.+?){_Q} (?:in)?to english{_END}",
    rf"^was (?:bedeutet|heißt) {_Q}(.+?){_Q}(?: auf englisch)?{_END}",
]


def _match(patterns: list[str], question: str) -> str | None:
    for pattern in patterns:
        m = re.match(pattern, question.strip(), re.IGNORECASE)
        if m:
            return m[1].strip()
    return None


def _noun(word: str):
    bare = re.sub(r"^(der|die|das|den|dem|des|ein|eine|the|a|an) ", "", word.strip().lower())
    rows = store.query("SELECT * FROM nouns WHERE key = ?", (bare,))
    return rows[0] if rows else None


def _verb(word: str):
    bare = word.strip().lower()
    rows = store.query("SELECT * FROM verbs WHERE inf = ?", (bare,))
    return rows[0] if rows else None


def _verb_by_english(phrase: str):
    bare = re.sub(r"^to\s+", "", phrase.strip().lower())
    for row in store.query("SELECT * FROM verbs"):
        cleaned = re.sub(r"^to\s+", "", row["english"].lower())
        options = [p.strip() for p in re.split(r"[/,]", cleaned)]
        if bare in options:
            return row
    return None


def _noun_by_english(word: str):
    bare = re.sub(r"^(the|a|an|to) ", "", word.strip().lower())
    for row in store.query("SELECT * FROM nouns"):
        if bare in [p.strip().lower() for p in row["english"].split("/")]:
            return row
    return None


NOUN_EMOJIS = {
    "zug": "🚆", "auto": "🚗", "wagen": "🚗", "bus": "🚌", "fahrrad": "🚲", "rad": "🚲",
    "flugzeug": "✈️", "schiff": "🚢", "bahnhof": "🚉", "straße": "🛣️",
    "haus": "🏠", "wohnung": "🏢", "zimmer": "🛋️", "tür": "🚪", "fenster": "🪟", "bett": "🛏️",
    "tisch": "🪑", "stuhl": "🪑", "küche": "🍳", "stadt": "🏙️", "schule": "🏫", "hotel": "🏨",
    "apfel": "🍎", "banane": "🍌", "brot": "🍞", "käse": "🧀", "ei": "🥚", "fisch": "🐟",
    "fleisch": "🥩", "kuchen": "🍰", "pizza": "🍕", "salat": "🥗", "suppe": "🍲",
    "wasser": "💧", "milch": "🥛", "kaffee": "☕", "tee": "🍵", "bier": "🍺", "wein": "🍷",
    "hund": "🐕", "katze": "🐈", "vogel": "🐦", "eule": "🦉", "pferd": "🐴", "kuh": "🐄",
    "baum": "🌳", "blume": "🌸", "wald": "🌲", "berg": "⛰️", "meer": "🌊", "fluss": "🏞️",
    "sonne": "☀️", "mond": "🌙", "regen": "🌧️", "schnee": "❄️", "feuer": "🔥", "nacht": "🌙",
    "buch": "📖", "zeitung": "📰", "brief": "✉️", "stift": "✏️", "handy": "📱", "telefon": "☎️",
    "computer": "💻", "uhr": "🕒", "geld": "💶", "schlüssel": "🔑", "tasche": "👜", "schuh": "👟",
    "brille": "👓", "kleid": "👗", "hose": "👖", "hemd": "👔", "arzt": "🩺", "krankenhaus": "🏥",
    "musik": "🎵", "film": "🎬", "foto": "📷", "herz": "❤️", "kind": "🧒", "tochter": "👧",
    "sohn": "👦", "mutter": "👩", "vater": "👨", "freund": "🧑", "jahr": "📅", "woche": "📅",
}


def _noun_answer(row) -> str:
    plural = {"kein Plural": "no plural", "Plural": "plural only"}.get(row["plural"], f"plural: {row['plural']}")
    emoji = NOUN_EMOJIS.get(row["noun"].lower(), "")
    prefix = f"{emoji} " if emoji else ""
    return f"{prefix}**{row['article']} {row['noun']}** ({plural}) = {row['english']}"


def _verb_answer(v) -> str:
    text = (
        f"**{v['inf']}** ({v['english']}), present tense:\n\n"
        f"| Pronoun | Form |\n|---|---|\n"
        f"| ich | {v['ich']} |\n"
        f"| du | {v['du']} |\n"
        f"| er / sie / es | {v['er']} |\n"
        f"| wir | {v['wir']} |\n"
        f"| ihr | {v['ihr']} |\n"
        f"| sie / Sie | {v['wir']} |"
    )
    if v["perfect"]:
        text += f"\n\nPerfekt: er {v['perfect']}"
    return text


def _pairs(column: str, other: str, phrase: str) -> list[str]:
    side, wanted = column.removesuffix("_key"), phrase_key(phrase)
    rows = store.query(f"SELECT {side}, {other} FROM pairs WHERE {column} = ? LIMIT 12", (phrase_hash(phrase),))
    return list(dict.fromkeys(r[1] for r in rows if phrase_key(r[0]) == wanted))[:3]


def direct_answer(question: str) -> dict | None:
    """Return {"answer", "source"} or None."""
    q = question.strip()

    if DAT_AKK_COMPARE_RE.match(q):
        return {"answer": DAT_AKK_COMPARE_TABLE, "source": "German case comparison (built in, no model needed)"}
    if DATIVE_PRONOUNS_RE.match(q):
        return {"answer": DATIVE_PRONOUN_TABLE, "source": "Dative personal pronouns (built in, no model needed)"}
    if ACCUSATIVE_PRONOUNS_RE.match(q):
        return {"answer": ACCUSATIVE_PRONOUN_TABLE, "source": "Accusative personal pronouns (built in, no model needed)"}
    if DATIVE_ARTICLES_RE.match(q):
        return {"answer": DATIVE_ARTICLES_TABLE, "source": "Dative articles reference (built in, no model needed)"}
    if ACCUSATIVE_ARTICLES_RE.match(q):
        return {"answer": ACCUSATIVE_ARTICLES_TABLE, "source": "Accusative articles reference (built in, no model needed)"}

    if _pronoun_overview(q):
        return {"answer": PRONOUN_TABLE, "source": "German pronoun reference (built in, no model needed)"}

    if told := clock.answer(q):
        return {"answer": told, "source": "German time reference (built in, no model needed)"}

    if word := _match(ARTICLE, q):
        if row := _noun(word):
            return {"answer": _noun_answer(row), "source": "Course vocabulary (Module 7)"}
        return None

    if verb := _match(CONJUGATE, q):
        if v := _verb(verb):
            return {"answer": _verb_answer(v), "source": "Course verb tables"}
        return None

    if phrase := _match(TO_GERMAN, q):
        if row := _noun_by_english(phrase):
            return {"answer": _noun_answer(row), "source": "Course vocabulary (Module 7)"}
        if v := _verb_by_english(phrase):
            return {"answer": f"**{v['inf']}** = {v['english']}", "source": "Course verb tables"}
        if found := _pairs("english_key", "german", phrase):
            return {"answer": "In German:\n\n" + "\n".join(f"- **{g}**" for g in found),
                    "source": "Example sentences"}
        return None

    if phrase := _match(TO_ENGLISH, q):
        if row := _noun(phrase):
            return {"answer": _noun_answer(row), "source": "Course vocabulary (Module 7)"}
        if v := _verb(phrase):
            return {"answer": f"**{v['inf']}** = {v['english']}", "source": "Course verb tables"}
        if found := _pairs("german_key", "english", phrase):
            return {"answer": f"**{phrase}** means:\n\n" + "\n".join(f"- {e}" for e in found),
                    "source": "Example sentences"}
    return None
