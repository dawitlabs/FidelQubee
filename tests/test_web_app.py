"""The browser translator: what it refuses, what it reports, and who can reach it."""

from __future__ import annotations

import gc
import importlib.util
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest

from fidelqubee.inference.session import (
    AMH_TO_GAZ,
    CONSERVATIVE,
    GAZ_TO_AMH,
    LENGTH_RATIO,
    MAX_INPUT_TOKENS,
    NO_REPEAT_NGRAM,
    RAW,
    Direction,
    GenerationSettings,
    Translation,
)

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "07_app" / "translate_web.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("translate_web", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["translate_web"] = module
    spec.loader.exec_module(module)
    return module


web = _load()

INPUT_CODE, OUTPUT_CODE, END, MARKUP = 256047, 256026, 2, 4242


class FakeSession:
    def __init__(self, tokens_per_line: int = 5, generated: int = 3) -> None:
        self.settings = GenerationSettings(num_beams=2, max_new_tokens=10)
        self.preparation = CONSERVATIVE
        self.vocabulary_size = 256204
        self.tokens_per_line = tokens_per_line
        self.generated = generated
        self.base_calls = 0
        self.base_text = "base"
        self.calls: list[tuple[list[str], Direction]] = []
        self.quantization_note: str | None = None
        self.warmed = False

    def warm(self) -> None:
        self.warmed = True

    def count_tokens(self, text: str, language: str) -> int:
        assert text and language
        return self.tokens_per_line

    def translate(self, texts: Sequence[str], target: Direction) -> tuple[Translation, ...]:
        self.calls.append((list(texts), target))
        return tuple(
            Translation(
                example_id=str(i),
                source=text,
                prepared_source=self.preparation.prepare(text, target.source),
                direction_name=target.name,
                text=f"<{text}>",
                input_ids=(INPUT_CODE, MARKUP, END),
                generated_ids=(END, OUTPUT_CODE) + (7,) * (self.generated - 2),
                source_language_id=INPUT_CODE,
                forced_bos_token_id=OUTPUT_CODE,
                truncated=False,
                seconds=1.5,
            )
            for i, text in enumerate(texts)
        )

    def translate_with_base(
        self, texts: Sequence[str], target: Direction
    ) -> tuple[Translation, ...]:
        self.base_calls += 1
        return tuple(replace(t, text=self.base_text) for t in self.translate(texts, target))

    def tokens(self, ids: Sequence[int]) -> tuple[str, ...]:
        names = {INPUT_CODE: "gaz_Latn", OUTPUT_CODE: "amh_Ethi", END: "</s>", MARKUP: "\u2581<i>"}
        return tuple(names.get(token, f"\u2581t{token}") for token in ids)


def test_the_original_model_runs_only_when_asked_and_is_labelled() -> None:
    session = FakeSession()
    assert "Original NLLB" not in web.translate_text(session, "a", AMH_TO_GAZ)[2]
    assert session.base_calls == 0
    steps = web.translate_text(session, "a", AMH_TO_GAZ, compare=True)[2]
    assert session.base_calls == 1
    assert "Original NLLB</dt><dd>base</dd>" in steps
    session.base_text = "<a>"
    assert "(same as ours)" in web.translate_text(session, "a", AMH_TO_GAZ, compare=True)[2]


def test_the_steps_escape_everything_the_user_or_model_wrote() -> None:
    steps = web.translate_text(FakeSession(), "<script>x</script>", AMH_TO_GAZ, compare=True)[2]
    assert "<script>" not in steps
    assert "<i>" not in steps


def test_each_line_is_translated_on_its_own_in_the_chosen_direction() -> None:
    session = FakeSession()
    text, status, _ = web.translate_text(session, " Akkam \n\nNagaa\n", GAZ_TO_AMH)
    assert session.calls == [(["Akkam", "Nagaa"], GAZ_TO_AMH)]
    assert text == "<Akkam>\n<Nagaa>"
    assert status == "Translated in 3.0 seconds."


@pytest.mark.parametrize("blank", ["", "  \n\t\n"])
def test_blank_text_is_refused_before_the_model_runs(blank: str) -> None:
    session = FakeSession()
    with pytest.raises(ValueError, match="Type some Amharic"):
        web.translate_text(session, blank, AMH_TO_GAZ)
    assert session.calls == []


def test_the_token_limit_covers_all_lines_together() -> None:
    half = MAX_INPUT_TOKENS // 2
    session = FakeSession(tokens_per_line=half)
    web.translate_text(session, "a", AMH_TO_GAZ)
    session.calls.clear()
    with pytest.raises(ValueError, match=f"{MAX_INPUT_TOKENS} tokens long"):
        web.translate_text(session, "a\nb", AMH_TO_GAZ)
    assert session.calls == []


def test_output_that_hit_the_length_limit_is_reported() -> None:
    _, status, _ = web.translate_text(FakeSession(generated=10), "a", AMH_TO_GAZ)
    assert "may stop early" in status


def test_a_reason_is_shown_as_text_and_never_as_markup() -> None:
    assert "<b>" not in web._status("bad <b>input</b>")


# Gradio leaves its own event loop unclosed, which this suite would turn into an error.
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_the_page_stays_on_this_machine_and_keeps_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gradio = pytest.importorskip("gradio")
    gc.collect()
    launched: dict[str, object] = {}
    loaded: dict[str, object] = {}
    fake = FakeSession()

    def load(**options: object) -> FakeSession:
        loaded.update(options)
        return fake

    monkeypatch.setattr(web.TranslationSession, "load", load)
    monkeypatch.setattr(FakeSession, "adapter", None, raising=False)
    monkeypatch.setattr(web, "model_summary", lambda _: "Model: fake")
    monkeypatch.setattr(web, "Speaker", FakeSpeaker)
    monkeypatch.setattr(web, "Transcriber", FakeListener)
    monkeypatch.setattr(gradio.Blocks, "launch", lambda _, **options: launched.update(options))
    assert web.main(["--port", "7861"]) == 0
    # Fast by default: 8-bit weights, a length limit that follows the input, and
    # the slow first translation done before the page opens.
    assert loaded.pop("quantize") is True
    settings = loaded["settings"]
    assert isinstance(settings, GenerationSettings)
    assert settings.length_ratio == LENGTH_RATIO
    assert settings.no_repeat_ngram_size == NO_REPEAT_NGRAM
    assert fake.warmed
    assert web.main(["--port", "7861", "--full-precision"]) == 0
    assert loaded.pop("quantize") is False
    assert launched["server_name"] == "127.0.0.1"
    assert launched["share"] is False
    assert launched["run_history"] is False
    page = web.build_page(FakeSession(), "Model: fake")
    assert page.analytics_enabled is False
    assert page.delete_cache == (300, 300)
    gc.collect()


def test_a_missing_model_is_reported_and_not_raised(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def absent(**_: object) -> None:
        raise web.ArtifactError("weights absent")

    monkeypatch.setattr(web.TranslationSession, "load", absent)
    assert web.main([]) == 1
    assert "blocked: weights absent" in capsys.readouterr().err


def test_the_four_steps_show_the_values_the_model_used() -> None:
    steps = web.translate_text(FakeSession(), "Akkam jirtu?", GAZ_TO_AMH)[2]
    for number, title in enumerate(("Input", "Normalize", "Tokenize", "Translate"), start=1):
        assert f'<span class="badge">{number}</span><div><h3>{title}</h3>' in steps
    assert f"<small>{MARKUP}</small>" in steps
    assert f'<li class="special">gaz_Latn<small>{INPUT_CODE}</small></li>' in steps
    assert f'<li class="special">amh_Ethi<small>{OUTPUT_CODE}</small></li>' in steps
    assert "3 tokens in all" in steps
    assert "12 characters, 2 words of Afaan Oromoo" in steps


def test_every_step_explains_itself_in_a_dropdown_with_real_numbers() -> None:
    steps = web.translate_text(FakeSession(), "Akkam jirtu?", GAZ_TO_AMH)[2]
    assert steps.count("<details><summary>How this step works</summary>") == 4
    assert "vocabulary of 256,204 pieces" in steps
    assert "keeps the 2 most likely" in steps
    assert "forced to be <b>amh_Ethi</b>" in steps


def test_pieces_are_grouped_back_into_the_words_they_spell() -> None:
    pieces = ("gaz_Latn", "\u2581Waa", "'", "ee", "\u2581kee", "</s>")
    assert web._words(pieces) == [("Waa'ee", ["\u2581Waa", "'", "ee"]), ("kee", ["\u2581kee"])]
    assert "<b>Waa&#x27;ee</b> = \u2581Waa + &#x27; + ee" in web._split(pieces, joining=False)
    assert "\u2581Waa + &#x27; + ee → <b>Waa&#x27;ee</b>" in web._split(pieces, joining=True)


def test_normalization_names_each_rule_that_changed_the_line() -> None:
    steps = web.translate_text(FakeSession(), "Qu\u2019aana  laafaa", GAZ_TO_AMH)[2]
    assert "Qu&#x27;aana laafaa" in steps
    assert '<p class="before">Before: Qu\u2019aana  laafaa</p>' in steps
    assert "2 of 5 rules changed the text" in steps
    assert '<li class="hit">✓ Map apostrophe variants' in steps
    assert "(hudhaa): 1 change</li>" in steps
    assert "<li>– Unicode NFC composition: nothing to change</li>" in steps
    assert "lafa and laafaa" in steps


def test_a_clean_line_says_no_rule_changed_it() -> None:
    steps = web.translate_text(FakeSession(), "ሰላም ለሁላችሁ", AMH_TO_GAZ)[2]
    assert "Already clean" in steps
    assert "ሠ and ሰ" in steps


def test_a_session_without_normalization_says_so() -> None:
    session = FakeSession()
    session.preparation = RAW
    steps = web.translate_text(session, "Qu\u2019aana", GAZ_TO_AMH)[2]
    assert "Switched off for this model" in steps
    assert "✓" not in steps


def test_a_line_of_several_sentences_is_translated_one_sentence_at_a_time() -> None:
    session = FakeSession()
    text, _, steps = web.translate_text(session, "Akkam jirta? Nagaa dha.\nDr. Abbaa", GAZ_TO_AMH)
    assert session.calls == [(["Akkam jirta?", "Nagaa dha.", "Dr. Abbaa"], GAZ_TO_AMH)]
    assert text == "<Akkam jirta?> <Nagaa dha.>\n<Dr. Abbaa>"
    assert "<h3>Line 1, sentence 2</h3>" in steps
    assert "<h3>Line 2</h3>" in steps


def test_amharic_splits_at_the_full_stop_however_it_is_typed() -> None:
    session = FakeSession()
    web.translate_text(session, "ሰላም ነው። ደህና ነህ፡፡ እሺ", AMH_TO_GAZ)
    assert session.calls == [(["ሰላም ነው።", "ደህና ነህ፡፡", "እሺ"], AMH_TO_GAZ)]


def test_each_of_several_lines_gets_its_own_steps() -> None:
    steps = web.translate_text(FakeSession(), "Akkam\nNagaa", GAZ_TO_AMH)[2]
    assert "<h3>Line 1</h3>" in steps
    assert "<h3>Line 2</h3>" in steps


class FakeSpeaker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def speak(self, text: str, language: str) -> tuple[int, object]:
        self.calls.append((text, language))
        if text == "fail":
            raise web.VoiceUnavailableError("voice absent")
        return 16_000, b"audio"

    def warm(self) -> None:
        pass


def test_listening_reads_the_output_in_the_target_language() -> None:
    speaker = FakeSpeaker()
    audio, status = web.listen(speaker, "ሰላም", GAZ_TO_AMH.name)
    assert audio == (16_000, b"audio")
    assert speaker.calls == [("ሰላም", "amh_Ethi")]
    assert "romanized with uroman" in status
    _, status = web.listen(speaker, "Nagaa", AMH_TO_GAZ.name)
    assert speaker.calls[-1] == ("Nagaa", "gaz_Latn")
    assert "Oromo voice" in status


def test_a_voice_that_cannot_speak_gives_a_reason_and_no_audio() -> None:
    audio, status = web.listen(FakeSpeaker(), "fail", AMH_TO_GAZ.name)
    assert audio is None
    assert "Not read aloud. voice absent" in status


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_the_listen_button_appears_only_with_a_voice() -> None:
    pytest.importorskip("gradio")
    gc.collect()
    with_voice = web.build_page(FakeSession(), "Model: fake", speaker=FakeSpeaker())
    without = web.build_page(FakeSession(), "Model: fake")
    assert "listen" in {block.elem_id for block in with_voice.blocks.values()}
    assert "listen" not in {block.elem_id for block in without.blocks.values()}
    del with_voice, without
    gc.collect()


class FakeListener:
    def __init__(self, heard: str = "Akkam jirtu?") -> None:
        self.heard = heard
        self.calls: list[str] = []

    def transcribe(self, rate: int, samples: object, language: str) -> str:
        assert rate > 0
        assert samples
        self.calls.append(language)
        if self.heard == "fail":
            raise web.RecognizerUnavailableError("recognizer absent")
        if self.heard.startswith("unsure:"):
            raise web.UnsureError(self.heard.removeprefix("unsure:"))
        if not self.heard:
            raise ValueError("Nothing was heard.")
        return self.heard

    def warm(self) -> None:
        pass


RECORDING = (16_000, b"samples")


def test_speech_is_heard_in_the_source_language_and_then_translated() -> None:
    listener = FakeListener("Akkam jirtu?")
    session = FakeSession()
    source, result, status, steps = web.translate_speech(
        session, listener, RECORDING, GAZ_TO_AMH.name
    )
    assert listener.calls == ["gaz_Latn"]
    assert source == "Akkam jirtu?"
    assert result == "<Akkam jirtu?>"
    assert "Heard: Akkam jirtu?. Translated in" in status
    assert "<h3>Input</h3>" in steps


def test_speech_that_is_not_heard_is_not_translated() -> None:
    session = FakeSession()
    for heard, reason in (("", "Not heard. Nothing was heard."), ("fail", "recognizer absent")):
        source, result, status, steps = web.translate_speech(
            session, FakeListener(heard), RECORDING, AMH_TO_GAZ.name
        )
        assert (source, result, steps) == ("", "", "")
        assert reason in status
    assert session.calls == []


def test_no_recording_asks_for_one_in_the_source_language() -> None:
    _, status, sure = web.hear(FakeListener(), None, AMH_TO_GAZ.name)
    assert "Record a sentence in Amharic, then press Stop" in status
    assert not sure


def test_words_heard_unsurely_are_shown_to_check_and_not_translated() -> None:
    session = FakeSession()
    source, result, status, steps = web.translate_speech(
        session, FakeListener("unsure:ቊርስ"), RECORDING, AMH_TO_GAZ.name
    )
    assert (source, result, steps) == ("ቊርስ", "", "")
    assert "Not sure this was heard right: ቊርስ" in status
    assert "press Translate" in status
    assert session.calls == []


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_the_translate_button_uses_the_open_tab() -> None:
    pytest.importorskip("gradio")
    gc.collect()
    listener = FakeListener("Akkam jirtu?")
    page = web.build_page(FakeSession(), "Model: fake", listener=listener)
    (submit,) = [f.fn for f in page.fns.values() if f.name == "submit"]
    spoken = submit("typed", RECORDING, web.SPEAK, GAZ_TO_AMH.name, False)
    assert spoken[:2] == ("Akkam jirtu?", "<Akkam jirtu?>")
    typed = submit("typed", RECORDING, web.TYPE, GAZ_TO_AMH.name, False)
    assert typed[:2] == ("typed", "<typed>")
    assert listener.calls == ["gaz_Latn"]
    listener.heard = "unsure:Akkam"
    with pytest.warns(UserWarning, match="Not sure this was heard right: Akkam"):  # the pop-up
        unsure = submit("", RECORDING, web.SPEAK, GAZ_TO_AMH.name, False)
    assert unsure[:2] == ("Akkam", "")
    assert unsure[4].selected == web.TYPE  # the Type tab opens, to check the words
    assert unsure[5] == web.TYPE
    del page
    gc.collect()


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_the_speak_tab_is_offered_only_with_a_listener() -> None:
    pytest.importorskip("gradio")
    gc.collect()
    with_listener = web.build_page(FakeSession(), "Model: fake", listener=FakeListener())
    without = web.build_page(FakeSession(), "Model: fake")

    def speak_tab_visible(page: object) -> bool:
        blocks = page.blocks.values()  # type: ignore[attr-defined]
        return any(block.elem_id == "speak-tab" and block.visible for block in blocks)

    assert speak_tab_visible(with_listener)
    assert not speak_tab_visible(without)
    del with_listener, without
    gc.collect()
