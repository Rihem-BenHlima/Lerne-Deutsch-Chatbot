"""Grammar/topic vocabulary and robust concept detection (CEFR A1-B2)."""

import re
import unicodedata

# name: (aliases as regexes, search terms added to the query)
CONCEPTS: dict[str, tuple[list[str], str]] = {
    "greetings": ([r"greet", r"begrü", r"say hello", r"good ?bye", r"wie geht",
                   r"guten (morgen|tag|abend)", r"\bhallo\b"],
                  "greetings Hallo Guten Morgen Guten Tag Wie geht es dir Mir geht es gut Auf Wiedersehen Tschüss"),

    "introductions": ([r"introduc", r"vorstellen", r"my name", r"your name",
                       r"where (i|you) (am |are )?(come )?from",
                       r"where .*come from", r"ich heiße", r"woher",
                       r"\bwie heißt (du|er|sie|ihr)\b",
                       r"\bwie ist dein name\b",
                       r"\bwie heißen sie\b",
                       r"\bstell(en)? sie sich vor\b",
                       r"\bwie stellt man sich vor\b",
                       r"\bwie stellt man sich auf deutsch vor\b",
                       r"\bwie stelle ich mich vor\b",
                       r"\bwie stellst du dich vor\b",
                       r"\bsich vorstellen\b",
                       r"\bwie ist dein vorname\b",
                       r"\bwie lautet dein name\b",
                       r"\bwer bist du\b",
                       r"\bwoher kommst du\b",
                       r"\bwo wohnst du\b",
                       r"\bich komme aus\b"],
                      "introducing Das ist Ich heiße Ich komme aus Ich wohne in Ich arbeite als Woher kommst du Wie heißt du sich vorstellen"),

    "personal_pronouns": ([r"personal ?pronoun", r"personalpronomen",
                           r"(?<!possessive )(?<!relative )(?<!reflexive )\b(?:pronouns?|pronomen)\b",
                           r"\bich du er sie es wir ihr\b",
                           r"\b(mir|dir|ihm|ihnen)\b.{0,20}\b(dir|ihm|ihr|uns|euch|ihnen|mich|dich|ihn)\b",
                           r"\b(mich|dich|ihn)\b.{0,20}\b(dich|ihn|mir|dir|ihm|uns|euch)\b"],
                          "personal pronouns Personalpronomen ich du er sie es wir ihr mich dich ihn mir dir ihm ihnen"),

    "articles": ([r"\barticles?\b", r"\bartikel\b",
                  r"\bder,? die,? (and |und |or |oder )?das\b",
                  r"\bbestimmte artikel\b", r"\bunbestimmte artikel\b"],
                 "articles Artikel der die das ein eine bestimmte unbestimmte"),

    "gender": ([r"\bgender\b", r"genus", r"masculine", r"feminine",
                r"neuter", r"maskulin", r"feminin", r"neutrum",
                r"männlich", r"weiblich", r"sächlich"],
               "gender masculine feminine neuter der die das"),

    "plural": ([r"\bplurals?\b", r"mehrzahl"], "plural die endings umlaut"),
    "nominative": ([r"nominati?v", r"\bwer oder was\b"],
                   "nominative Nominativ subject"),
    "accusative": ([r"accu?sati?v", r"akk?usativ", r"\beinen\b.*\bein\b", r"\bwem\b.*\bwen\b", r"\bwen oder was\b"],
                   "accusative Akkusativ direct object den einen keine meinen Wen"),
    "accusative_pronouns": ([r"(?:accusative|akkusativ)\s+(?:personal\s+)?(?:pronouns?|pronomen)",
                             r"(?:personal\s+)?(?:pronouns?|pronomen)\s+(?:in\s+(?:the\s+)?|im\s+)(?:accusative|akkusativ)",
                             r"personalpronomen\s+im\s+akkusativ"],
                            "Personalpronomen im Akkusativ accusative pronouns mich dich ihn sie es uns euch"),
    "accusative_articles": ([r"(?:accusative|akkusativ)\s+(?:definite\s+|indefinite\s+)?(?:articles?|artikel)",
                             r"(?:articles?|artikel)\s+(?:in\s+(?:the\s+)?|im\s+)(?:accusative|akkusativ)"],
                            "Akkusativ Artikel accusative articles den einen eine ein"),
    "dative": ([r"dativ", r"\bwem\b"],
               "dative Dativ indirect object Wem dem einem einer Kindern"),
    "dative_pronouns": ([r"(?:dative|dativ)\s+(?:personal\s+)?(?:pronouns?|pronomen)",
                         r"(?:personal\s+)?(?:pronouns?|pronomen)\s+(?:in\s+(?:the\s+)?|im\s+)(?:dative|dativ)",
                         r"personalpronomen\s+im\s+dativ",
                         r"\bmir\b.*\bdir\b|\bdir\b.*\bihm\b|\bmir\b.*\bihm\b"],
                        "Dative Personal Pronouns Personalpronomen im Dativ mir dir ihm ihr uns euch ihnen Ihnen"),
    "dative_articles": ([r"(?:dative|dativ)\s+(?:definite\s+|indefinite\s+)?(?:articles?|artikel)",
                         r"(?:articles?|artikel)\s+(?:in\s+(?:the\s+)?|im\s+)(?:dative|dativ)",
                         r"verändert\s+sich\s+der\s+artikel\s+im\s+dativ"],
                        "Dative Articles Dativ Artikel dem der den Kindern einem einer keinen"),
    "dative_accusative": ([r"(?:dative|dativ)\s+(?:vs\.?|versus|and|und|or|oder|zwischen)\s+(?:accusative|akkusativ)",
                           r"(?:accusative|akkusativ)\s+(?:vs\.?|versus|and|und|or|oder|zwischen)\s+(?:dative|dativ)",
                           r"\bmir\b.*\bmich\b|\bmich\b.*\bmir\b",
                           r"\bdir\b.*\bdich\b|\bdich\b.*\bdir\b",
                           r"\bihm\b.*\bihn\b|\bihn\b.*\bihm\b",
                           r"wechselpräposition|two-way preposition|\bwo\b.*\bwohin\b"],
                          "Dative Accusative Dativ Akkusativ Compare Wo Wohin location direction dem den mir mich ihm ihn"),
    "genitive": ([r"geniti?v", r"\bwessen\b"],
                 "genitive Genitiv des der eines einer wegen während trotz statt"),
    "n_deklination": ([r"n-?deklination", r"weak nouns?", r"n-declension"],
                      "n-declension n-Deklination schwache Nomen der Junge den Jungen der Kollege der Herr"),

    "possessives": ([r"possessi", r"\bmein\b.*\bdein\b",
                     r"possessivpronomen"],
                    "possessive Possessivpronomen mein dein sein ihr unser"),

    "reflexive_verbs": ([r"reflexiv", r"\bsich\s+(freuen|interessieren|erinnern|treffen|beeilen|waschen)\b"],
                        "reflexive verbs reflexive Verben sich mich dich uns euch"),

    "conjugation": ([r"conjug\w*", r"konjug", r"verb endings",
                     r"regular verbs?", r"\bverbs?\b",
                     r"\bverbformen\b"],
                    "verb conjugation endings ich -e du -st er -t wir -en"),

    "sein_haben": ([r"\bsein\b.{0,12}\bhaben\b",
                    r"\bhaben\b.{0,12}\bsein\b",
                    r"conjug\w* (of )?(the verb )?(sein|haben)",
                    r"\bto be\b", r"\bverb (sein|haben)\b",
                    r"\bsein und haben\b"],
                   "sein haben bin bist ist sind habe hast hat haben"),

    "modal_verbs": ([r"modal", r"möchte", r"\bkönnen\b",
                     r"\bmüssen\b", r"\bwollen\b", r"\bdürfen\b",
                     r"\bsollen\b", r"\bmögen\b", r"subjektive modalverben"],
                    "modal verbs Modalverben können müssen wollen dürfen sollen möchten mag"),

    "separable_verbs": ([r"(?<!in)(?<!un)separable", r"(?<!un)trennbar"],
                        "separable verbs trennbare Verben prefix aufstehen einkaufen anrufen"),

    "inseparable_verbs": ([r"inseparable", r"untrennbar"],
                          "inseparable untrennbare Verben be ver er emp ent"),

    "perfect": ([r"perfe[ck]t", r"past (tense|participle)",
                 r"partizip", r"in the past"],
                "Perfekt past participle Partizip habe gemacht bin gegangen"),

    "plusquamperfekt": ([r"plusquamperfekt", r"pluperfect", r"past perfect"],
                        "Plusquamperfekt hatte gewesen war gegangen nachdem"),

    "war_hatte": ([r"\bwar\b.*\bhatte\b", r"\bpräteritum\b",
                   r"simple past"],
                  "Präteritum war hatte simple past"),

    "futur": ([r"\bfutur\b", r"future tense", r"\bwerden\b.*\binfinitiv"],
              "Futur I future tense werden"),

    "passive": ([r"\bpassiv", r"passive voice", r"vorgangspassiv", r"zustandspassiv"],
                "Passiv passive Vorgangspassiv Zustandspassiv werden Partizip II von durch"),

    "konjunktiv_2": ([r"konjunktiv\s*(ii|2)", r"subjunctive\s*(ii|2)?", r"\bwürde\b", r"irreale bedingung", r"conditional"],
                     "Konjunktiv II würde wäre hätte könnte sollte möchte"),

    "konjunktiv_1": ([r"konjunktiv\s*(i|1)\b", r"indirekte rede", r"indirect speech", r"reported speech"],
                     "Konjunktiv I indirekte Rede indirect speech sei habe werde"),

    "partizip_adjective": ([r"partizip\s*(i|ii|1|2).*adjektiv", r"participle.*adjective", r"partizipialattribut"],
                           "Partizip I Partizip II Adjektiv Attribut"),

    "relative_clauses": ([r"relativsatz", r"relativsätze", r"relativpronomen", r"relative clause", r"relative pronoun"],
                         "Relativsatz Relativsätze Relativpronomen relative clause der die das dem den dessen deren"),

    "connectors": ([r"konnektor", r"connectors?", r"conjunction", r"konjunktion",
                    r"\bobwohl\b", r"\btrotzdem\b", r"\bdeshalb\b", r"\bwährend\b",
                    r"\bbevor\b", r"\bnachdem\b", r"\bdamit\b", r"\bsodass\b",
                    r"\bweil\b.*\bdenn\b", r"\bdenn\b.*\bweil\b", r"\bweil\b.*\bda\b",
                    r"sowohl.*als auch", r"weder.*noch", r"zwar.*aber", r"entweder.*oder",
                    r"zweiteilig", r"two-part", r"infinitiv.*zu", r"um zu", r"ohne zu", r"anstatt zu"],
                   "Konnektoren connectors obwohl trotzdem deshalb weil denn da während bevor nachdem damit sodass sowohl als auch weder noch"),

    "nominalisierung": ([r"nominalisier", r"nominaliz", r"verbalstil", r"nominalstil"],
                        "Nominalisierung Verbalstil Nominalstil Nomen Verb"),

    "verben_praepositionen": ([r"verbs? with prepositions?", r"verben mit präposition",
                               r"da-?\s*compounds?", r"wo-?\s*compounds?", r"pronominaladverb"],
                              "Verben mit Präposition da-compound wo-compound darauf worauf darüber worüber"),

    "adjektivdeklination": ([r"adjective endings?", r"adjektivdeklination", r"adjektivendung"],
                            "Adjektivdeklination adjective endings der-words ein-words"),

    "writing_b2": ([r"beschwerdebrief", r"complaint letter", r"erörterung", r"stellungnahme",
                    r"essay structure", r"formal letter", r"geschäftsbrief", r"leserbrief"],
                   "Beschwerdebrief formal letter sehr geehrte Damen und Herren mit freundlichen Grüßen Stellungnahme Erörterung"),

    "imperative": ([r"imperati", r"commands?\b"],
                   "Imperativ Komm Kommen Sie bitte"),

    "questions": ([r"question words?", r"fragew", r"w-?fragen", r"indirect questions?", r"indirekte frage",
                   r"ask(ing)? (a )?questions?", r"fragepronomen",
                   r"\bfragewörter\b"],
                  "question words Fragewörter wer was wo wann warum wie indirekte Frage ob"),

    "negation": ([r"negat", r"\bkein\b", r"\bnicht\b", r"verneinung"],
                 "negation nicht kein keine"),

    "prepositions": ([r"preposition", r"präposition", r"wechselpräposition", r"two-way preposition"],
                     "prepositions Präpositionen mit nach bei in an auf unter über vor hinter zwischen neben"),

    "sentence_structure": ([r"sentence structure", r"word order",
                            r"satzbau", r"wortstellung", r"verb position",
                            r"\bsatzstellung\b", r"\bhauptsatz\b",
                            r"\bnebensatz\b", r"\bstellung des verbs\b",
                            r"\bverbposition\b", r"\btekamolo\b",
                            r"\bverb an zweiter stelle\b",
                            r"\bverbzweit\b",
                            r"\bwortstellung im deutschen\b",
                            r"\bsatzstruktur\b"],
                           "sentence structure word order verb second position Satzbau Hauptsatz Nebensatz Subjekt Verb TeKaMoLo"),

    "adjectives": ([r"adjecti", r"adjekti", r"opposites", r"komparativ", r"superlativ", r"comparative", r"superlative"],
                   "adjectives opposites Adjektive groß klein Komparativ Superlativ"),

    "colours": ([r"\bcolou?rs?\b", r"\bfarben\b"],
                "Farben colors colours rot blau grün gelb schwarz weiß braun"),

    "numbers": ([r"\bnumbe?rs?\b", r"\bzahlen\b", r"\bcount(ing)?\b", r"\b100\b", r"\b1000\b",
                 r"ordinal"],
                "numbers Zahlen eins zwei drei zwanzig hundert tausend"),

    "time": ([r"\btime\b", r"uhrzeit", r"wie spät", r"o'?clock",
              r"wie viel uhr", r"half past"],
             "time Uhrzeit Wie spät ist es Uhr halb Viertel"),

    "calendar": ([r"days? of the week", r"\bmonths?\b",
                  r"wochentag", r"\bmonate\b", r"\bdates?\b",
                  r"seasons?"],
                 "Montag Dienstag Januar Februar Datum"),

    "daily_routine": ([r"daily routine", r"tagesablauf", r"my day"],
                      "daily routine Tagesablauf aufstehen frühstücken"),

    "family": ([r"\bfamily\b", r"familie"],
               "family Familie Mutter Vater Bruder Schwester"),

    "food": ([r"\bfood\b", r"restaurant", r"\beat", r"\bdrink",
              r"\bessen\b", r"trinken", r"café|cafe", r"breakfast|lunch|dinner|frühstück|mittagessen|abendessen",
              r"coffee|kaffee", r"\bbill\b|rechnung", r"bakery|bäckerei"],
             "food Essen Restaurant Kaffee ich möchte bestellen die Rechnung bitte Frühstück Mittagessen Abendessen"),

    "shopping": ([r"shopping", r"supermar", r"supermarkt",
                  r"kaufhaus", r"\bbuy", r"kaufen", r"\bprice",
                  r"how much", r"\bcosts?\b"],
                 "shopping kaufen Supermarkt Was kostet Euro"),

    "directions": ([r"directions?", r"wegbeschreibung", r"\btaxi\b",
                    r"\btrain\b", r"ticket", r"fahrkarte", r"station|bahnhof",
                    r"the way to"],
                   "directions Weg links rechts geradeaus Bahnhof Fahrkarte Wie komme ich"),

    "health": ([r"doctor", r"\barzt\b", r"\bsick\b", r"krank",
                r"health", r"hurts?\b", r"headache|kopfschmerzen"],
               "Arzt krank Kopfschmerzen Termin weh tun"),

    "weather": ([r"weather", r"wetter", r"\brain"],
                "weather Wetter Sonne Regen regnet warm kalt"),

    "appointments": ([r"appointment", r"invitation", r"einladung",
                      r"verabred", r"telephone|phone call|phone number|telefon"],
                     "Termin Einladung Verabredung Telefon Telefonnummer Handynummer Hast du Zeit"),

    "housing": ([r"apartment", r"\bflat\b", r"wohnung", r"hotel",
                 r"reservier", r"\broom\b"],
                "Wohnung Zimmer Miete Hotel reservieren"),

    "services": ([r"\bbank\b", r"post office", r"\bpost\b",
                  r"fill (in|out) (a|the) form", r"formular"],
                 "Bank Post Formular ausfüllen Konto Brief"),

    "likes": ([r"likes?\b.*dislikes?", r"gefallen", r"\bgern\b"],
              "gefallen gern mögen Gefällt mir"),

    "alphabet": ([r"alphabet", r"pronunc", r"pronounc", r"umlaut",
                  r"spell", r"buchstab"],
                 "Alphabet Buchstaben Aussprache Umlaut"),

    # Avoid matching generic "Welche <noun> ..." questions (e.g. "Welche Farben...").
    "comparison": ([r"\bwelch(?:er|es|en|em)\b", r"\bdies(?:e|er|es|en|em)?\b",
                    r"demonstrativ"],
                   "welcher dieser Demonstrativartikel"),
}


def _normalize(text: str) -> str:
    """Normalize text while preserving German ß and umlauts."""
    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Compile once when the module is imported.
_COMPILED = {
    name: [re.compile(alias, re.IGNORECASE) for alias in aliases]
    for name, (aliases, _) in CONCEPTS.items()
}


def detect(text: str) -> list[str]:
    """Return concepts detected in a question or lesson title."""
    normalized = _normalize(text)

    if not normalized:
        return []

    detected = []

    for name, patterns in _COMPILED.items():
        if any(pattern.search(normalized) for pattern in patterns):
            detected.append(name)

    return detected


def expansion(names: list[str]) -> str:
    """Return additional search terms for detected concepts."""
    unique_names = dict.fromkeys(names)

    return " ".join(
        CONCEPTS[name][1]
        for name in unique_names
        if name in CONCEPTS
    )
