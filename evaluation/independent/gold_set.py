"""Independent gold set. Each item: (id, category, question, facts)
`facts` = list of regexes; ALL must appear somewhere in the retrieved context for full
context-recall. A passage is 'relevant' if it matches >=1 fact. Unanswerable items have
facts=None and an `absent` regex that must NOT be supportable from the corpus."""
G = []
def add(cat, q, facts): G.append((f"{cat[:3]}{len(G)+1:02d}", cat, q, facts))

# --- concept questions, English paraphrases (author's set used near-title wording; these do not)
C="concept"
add(C,"When do I use einen instead of ein?",[r"\beinen\b", r"akkusativ|accusative"])
add(C,"Which prepositions always take the dative case?",[r"aus,\s*bei,\s*mit,\s*nach,\s*seit,\s*von,\s*zu"])
add(C,"Which verbs use sein as the auxiliary in the Perfekt?",[r"\b(ist|bin) (gefahren|geflogen|gegangen|gekommen)"])
add(C,"What is the difference between kein and nicht?",[r"\bkein\b", r"\bnicht\b"])
add(C,"How do I say half past three in German?",[r"\bhalb\b"])
add(C,"What is the difference between du and Sie?",[r"\bdu\b", r"\bSie\b", r"formal|formell|polite|höflich"])
add(C,"Where does the verb go in a normal German sentence?",[r"position 2|second position|zweiten stelle|second place|verb.{0,40}second"])
add(C,"How do I form the plural of nouns?",[r"plural"])
add(C,"What are the endings of regular verbs in the present tense?",[r"ich -e,\s*du -st"])
add(C,"How do I count above twenty in German?",[r"einundzwanzig", r"dreißig"])
add(C,"How do I say the date and the months?",[r"\bJanuar\b", r"\bFebruar\b"])
add(C,"How do I give someone a command, the imperative?",[r"imperativ"])
add(C,"What are the days of the week?",[r"\bMontag\b", r"\bDienstag\b"])
add(C,"How do I ask where someone comes from?",[r"\bWoher\b"])
add(C,"How do I answer Wie geht's?",[r"Wie geht"])
add(C,"What are separable verbs and where does the prefix go?",[r"trennbar|separable", r"aufstehen|anrufen|einkaufen"])
add(C,"What is the dative case used for?",[r"dativ"])
add(C,"What are the personal pronouns in the accusative?",[r"\bmich\b", r"\bdich\b"])
add(C,"What is the difference between möchten and mögen?",[r"möchte", r"\bmag\b"])
add(C,"How do I use welcher and dieser?",[r"welch", r"dies"])
add(C,"How do I use possessive pronouns in the accusative, like meinen?",[r"\bmeinen\b", r"akkusativ|accusative"])
add(C,"What is the difference between definite and indefinite articles?",[r"bestimmte|definite", r"unbestimmte|indefinite"])

# --- real-life function questions
F="function"
add(F,"How do I order a coffee politely?",[r"\bKaffee\b", r"möchte"])
add(F,"How do I say I have a headache at the doctor?",[r"Kopfschmerzen"])
add(F,"How do I book a hotel room for two nights?",[r"\bZimmer\b", r"reserv"])
add(F,"How do I buy a train ticket?",[r"Fahrkarte"])
add(F,"How do I ask the way to the station?",[r"Bahnhof", r"Wie komme ich"])
add(F,"How do I introduce a friend to someone?",[r"Das ist"])
add(F,"What are the colours in German?",[r"\brot\b", r"\bblau\b"])
add(F,"How do I talk about my family members?",[r"\bMutter\b", r"\bVater\b"])
add(F,"How do I ask for the bill in a restaurant?",[r"Rechnung|bezahlen|zahlen"])
add(F,"How do I say what I did on holiday?",[r"\bUrlaub\b"])
add(F,"How do I say that it is raining?",[r"regnet"])
add(F,"How do I give my phone number?",[r"Telefonnummer|Handynummer"])
add(F,"How do I say where I live and what my job is?",[r"\bwohne\b", r"\barbeite\b"])
add(F,"How do I ask how much something costs?",[r"Was kostet|Wie viel kostet|wie viel kostet"])
add(F,"What are the words for breakfast, lunch and dinner?",[r"Frühstück", r"Mittagessen", r"Abendessen"])
add(F,"How do I say 100 and 1000?",[r"\bhundert\b", r"\btausend\b"])

# --- German-language questions
D="german"
add(D,"Wie bilde ich das Perfekt?",[r"Partizip|gemacht|gegessen"])
add(D,"Was ist der Unterschied zwischen bestimmten und unbestimmten Artikeln?",[r"bestimmte", r"unbestimmte"])
add(D,"Wie sage ich die Uhrzeit auf Deutsch?",[r"\bUhr\b"])
add(D,"Wann benutze ich den Akkusativ?",[r"akkusativ"])
add(D,"Wie funktionieren trennbare Verben?",[r"trennbar"])
add(D,"Wie bestelle ich im Restaurant etwas zu essen?",[r"Speisekarte|Rechnung|bestellen|Ich möchte"])

# --- noisy: typos / telegraphic / lowercase
N="noisy"
add(N,"acusative case explanaton",[r"akkusativ|accusative"])
add(N,"german numbrs 1 to 20",[r"\beins\b", r"\bzwanzig\b"])
add(N,"hw do i conjugte sein",[r"\bbin\b", r"\bbist\b"])
add(N,"perfekt aufgestanden eingekauft",[r"aufgestanden|eingekauft|angerufen"])
add(N,"modal verbs können müssen wollen",[r"\bkann\b", r"\bmuss\b", r"\bwill\b"])
add(N,"plural der nomen endung -en -er -e",[r"plural"])

# --- unanswerable from this corpus (beyond A1 / absent): retrieval has no way to abstain
U="unanswerable"
G_U=[("How do I form the passive voice in German?",r"\bpassiv|passive voice"),
     ("How do relative clauses work in German?",r"relativsatz|relativpronomen|relative clause"),
     ("What is the Plusquamperfekt and how do I form it?",r"plusquamperfekt|pluperfect")]
for q,absent in G_U: G.append((f"una{len(G)+1:02d}",U,q,("ABSENT",absent)))
