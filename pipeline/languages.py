"""Language profiles: everything the pipeline needs to know about one spoken language.

The active language comes from the SUBGEN_LANGUAGE environment variable (default "fr"); the runner sets it from
--language, so the model subprocesses it spawns inherit it. Whisper and parakeet-ultra are multilingual; what is
language-specific is the text handling around them: stop-words, phonetic sound-alike key, junk phrases Whisper
invents over silence, the neutral prompt and the spellcheck locale.

Support level: fr is benchmarked; en and es use the same pipeline with simpler profiles (not benchmarked yet).
Add a language: one entry in PROFILES (parakeet-ultra covers 25 European languages, Whisper 99).
"""
import os

DEFAULT = "fr"

_FR_STOP = """
a à ah ai allez alors au aussi aux avec bah ben bien bon bonjour bonsoir c ça ce ces cette ceci cela comme comment
d dans de des dieu donc du eh elle elles en encore enfin est et eux hé hein hep hum il ils j je jamais l la le les leur
lui m ma mais me merci mes moi mon monsieur madame n ne ni non nos notre nous o oh ok on ou où oui par pas peut plus
pour pourquoi qu quand que quel quelle qui quoi s sa sans se ses si son sur t ta te tes toi ton tous tout toute tu un
une vite voici voilà vos votre vous y bravo attention regardez écoutez allons venez vraiment parce puis non-non
"""
_EN_STOP = """
a about after again all also am an and any are as at be because been before being but by can could did do does doing
don down for from had has have he her here hers him his how i if in into is it its just like me more most my no nor not
now of off oh ok okay on once only or other our out over own same she so some such than that the their them then there
these they this those through to too under until up very was we were what when where which while who why will with would
yeah yes you your hello hi thanks thank please well right
"""
_ES_STOP = """
a al algo ante antes aquí así aun aunque bien casi como con contra cual cuando de del desde donde dos el ella ellas ellos
en entre era eres es esa ese eso esta este esto estoy fue ha hay he la las le les lo los más me mi mis mucho muy ni no
nos nosotros o os otra otro para pero poco por porque que quien se sea según ser si sí sin sobre su sus también tan te
tengo ti todo tu tus un una uno unos usted ustedes vamos vez voy vosotros ya yo hola gracias vale bueno
"""

PROFILES = {
    "fr": {
        "code": "fr", "name": "French", "native": "Français", "whisper": "fr", "spell": "fr",
        "prompt": "Transcription fidèle d'une vidéo en français.",
        "stop": frozenset(_FR_STOP.split()),
        "halluc": frozenset({
            "merci d'avoir regardé cette vidéo", "merci d'avoir regardé", "n'oubliez pas de vous abonner",
            "sous-titres réalisés par", "sous-titres par", "merci", "musique", "[musique]", "[applaudissements]"}),
        "credit": r"sous-titr",
        "key_rules": (("^(?:sch|sh)|^ch(?=t)", "s"), ("sch", "ch"), ("ph", "f"), ("mpf", "mf"), ("qu", "k"),
                      ("gn", "ni"), ("ck", "k"), ("th", "t"), ("c(?=[eiy])", "s"), ("g(?=[eiy])", "j"),
                      ("gu(?=[eiy])", "g"), ("c", "k"), ("x", "ks"), ("z", "s"), ("y", "i"), ("w", "v"),
                      ("ou", "u"), ("eau", "o"), ("au", "o"), ("ai|ei", "e"), ("h", "")),
        "silent": (r"s$", r"e$", r"[tdxs]$"),
    },
    "en": {
        "code": "en", "name": "English", "native": "English", "whisper": "en", "spell": "en",
        "prompt": "A faithful transcription of an English-language video.",
        "stop": frozenset(_EN_STOP.split()),
        "halluc": frozenset({
            "thanks for watching", "thank you for watching", "thanks for watching!", "please subscribe",
            "don't forget to subscribe", "subtitles by the amara.org community", "[music]", "music", "[applause]"}),
        "credit": r"\b(?:subtitles?|captions?) (?:by|from|provided)\b|amara\.org",
        "key_rules": (("^kn", "n"), ("^wr", "r"), ("^ps", "s"), ("ph", "f"), ("ck", "k"), ("qu", "kw"),
                      ("c(?=[eiy])", "s"), ("c", "k"), ("x", "ks"), ("wh", "w"), ("gh", ""), ("tch", "ch"),
                      ("dge", "j"), ("z", "s"), ("y", "i"), ("ee|ea", "i"), ("oo", "u")),
        "silent": (r"s$", r"e$"),
    },
    "es": {
        "code": "es", "name": "Spanish", "native": "Español", "whisper": "es", "spell": "es",
        "prompt": "Transcripción fiel de un video en español.",
        "stop": frozenset(_ES_STOP.split()),
        "halluc": frozenset({
            "gracias por ver el video", "gracias por ver", "suscríbete", "subtítulos realizados por la comunidad de amara.org",
            "[música]", "música", "[aplausos]"}),
        "credit": r"subt[ií]tulos (?:realizados|por|de la)\b|amara\.org",
        "key_rules": (("h", ""), ("ll", "y"), ("qu", "k"), ("gu(?=[eiy])", "g"), ("c(?=[eiy])", "s"), ("z", "s"),
                      ("g(?=[eiy])", "j"), ("c", "k"), ("v", "b"), ("w", "b"), ("x", "ks"), ("y", "i")),
        "silent": (r"s$",),
    },
}


def codes():
    return list(PROFILES)


def get(code):
    if code not in PROFILES:
        raise ValueError(f"unsupported language {code!r} (supported: {', '.join(PROFILES)})")
    return PROFILES[code]


def current():
    """Profile of the active language (SUBGEN_LANGUAGE, default fr; unknown values fall back to fr)."""
    return PROFILES.get(os.environ.get("SUBGEN_LANGUAGE") or DEFAULT) or PROFILES[DEFAULT]


def use(code):
    """Make `code` the active language for this process and its children."""
    os.environ["SUBGEN_LANGUAGE"] = get(code)["code"]
