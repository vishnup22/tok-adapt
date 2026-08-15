"""Single source of truth for the 10-language cluster run's language codes.

Every dataset involved uses a *different* code scheme for the same
language, verified live against the Hugging Face Hub on 2026-08-15 (see
cluster_run/README.md "Where these codes came from"):

  - langdetect (tok-adapt's own `dedup --languages` filter): 2-letter,
    with a `zh-cn`/`zh-tw` split for Chinese instead of a bare `zh`.
  - wikimedia/wikipedia dataset configs: `<dump-date>.<code>`, 2-letter.
  - CohereLabs/aya_dataset's `language_code` column: 3-letter (mostly
    ISO 639-3), no script suffix.
  - facebook/belebele configs and openlanguagedata/flores_plus (both
    FLORES-200-derived): `<iso639-3>_<script>`, e.g. `hin_Deva`.

Mixing these up silently produces an empty filter (dedup drops
everything) rather than an error, so every script in cluster_run/ imports
this table instead of hardcoding codes inline.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    name: str
    langdetect: str  # tok-adapt `dedup --languages` / langdetect.detect() output
    wiki: str  # wikimedia/wikipedia config suffix (after the dump date)
    aya: str  # CohereLabs/aya_dataset `language_code` value
    flores: str  # facebook/belebele config name; openlanguagedata/flores_plus code


# Top 10 languages by total speakers (Ethnologue-style ranking), as
# confirmed with the user.
LANGUAGES: list[Language] = [
    Language("English", "en", "en", "eng", "eng_Latn"),
    Language("Mandarin Chinese", "zh-cn", "zh", "zho", "zho_Hans"),
    Language("Hindi", "hi", "hi", "hin", "hin_Deva"),
    Language("Spanish", "es", "es", "spa", "spa_Latn"),
    Language("French", "fr", "fr", "fra", "fra_Latn"),
    Language("Standard Arabic", "ar", "ar", "arb", "arb_Arab"),
    Language("Bengali", "bn", "bn", "ben", "ben_Beng"),
    Language("Portuguese", "pt", "pt", "por", "por_Latn"),
    Language("Russian", "ru", "ru", "rus", "rus_Cyrl"),
    Language("Urdu", "ur", "ur", "urd", "urd_Arab"),
]

LANGDETECT_CODES = [lang.langdetect for lang in LANGUAGES]


def by_wiki(code: str) -> Language:
    for lang in LANGUAGES:
        if lang.wiki == code:
            return lang
    raise KeyError(f"No language with wiki code {code!r}")


def by_aya(code: str) -> Language:
    for lang in LANGUAGES:
        if lang.aya == code:
            return lang
    raise KeyError(f"No language with aya code {code!r}")


def by_flores(code: str) -> Language:
    for lang in LANGUAGES:
        if lang.flores == code:
            return lang
    raise KeyError(f"No language with flores code {code!r}")


if __name__ == "__main__":
    # `python lang_map.py` prints the table for a quick manual sanity check.
    print(f"{'Name':<20} {'langdetect':<12} {'wiki':<8} {'aya':<6} {'flores':<10}")
    for lang in LANGUAGES:
        print(f"{lang.name:<20} {lang.langdetect:<12} {lang.wiki:<8} {lang.aya:<6} {lang.flores:<10}")
