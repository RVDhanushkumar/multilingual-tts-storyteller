import os
import google.generativeai as genai

genai.configure(api_key=os.getenv("GEMINI_KEY"))
_llm = genai.GenerativeModel("gemini-2.0-flash")

LANG_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "de": "German",
    "es": "Spanish",
}


def adapt_story(text: str, lang_code: str) -> str:
    """
    Localise `text` for a `lang_code`-speaking audience.

    Does NOT literally translate — instructs the LLM to adapt idioms,
    names, and cultural references so the output feels native while
    preserving the plot and emotional tone.

    English is returned unchanged (no API call).

    Args:
        text:      Source story in English.
        lang_code: Target language code, e.g. "hi", "de", "es".

    Returns:
        Localised story string in the target language.
    """
    if lang_code == "en":
        return text

    lang_name = LANG_NAMES.get(lang_code, lang_code)
    prompt = (
        f"Adapt this story for a {lang_name}-speaking audience. "
        f"Do NOT translate literally — localize idioms, names, and cultural references "
        f"so it feels native, while keeping the plot and emotional tone identical. "
        f"Return ONLY the adapted story, no preamble.\n\nStory:\n{text}"
    )
    return _llm.generate_content(prompt).text.strip()