from __future__ import annotations

import json
import time

import httpx
import pytest

from subtitledock.errors import JobCancelled
from subtitledock.translate import LLMTranslator, ResponseFormatError, TranslationError, parse_translation_payload
from subtitledock.types import Cue


def _content(payload: dict, usage: dict | None = None) -> httpx.Response:
    body: dict = {
        "choices": [
            {"message": {"content": json.dumps(payload, ensure_ascii=False)}}
        ]
    }
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


def _user_text(request: httpx.Request) -> str:
    body = json.loads(request.content)
    for message in reversed(body["messages"]):
        if message.get("role") == "user" and "Subtitles to translate (JSON" in message.get("content", ""):
            return message["content"]
    return "\n".join(message.get("content", "") for message in body["messages"])


def _subtitle_texts(text: str) -> list[str]:
    marker = "Subtitles to translate (JSON array, one string per item):"
    return json.loads(text[text.rfind(marker) + len(marker) :].strip())


def test_parse_translation_payload_accepts_object_fence_and_array():
    assert parse_translation_payload(
        '{"translations":["你好","世界"]}',
        2,
    ) == ["你好", "世界"]
    fenced = '```json\n{"translations": ["Hello"]}\n```'
    assert parse_translation_payload(fenced, 1) == ["Hello"]
    assert parse_translation_payload('["Hi"]', 1) == ["Hi"]


def test_parse_translation_payload_tolerates_fences_prose_and_raw_newlines():
    assert parse_translation_payload(
        'Here is the result:\n```json\n{"translations": ["你好", "世界",],}\n```\nDone.',
        2,
    ) == ["你好", "世界"]
    # Trailing prose with braces must not break extraction.
    assert parse_translation_payload(
        'Sure:\n{"translations": ["Hi"]}\nNote: {not json}', 1
    ) == ["Hi"]
    # Raw newlines inside a JSON string are accepted and normalized.
    assert parse_translation_payload('{"translations": ["你好\n世界"]}', 1) == [
        "你好 世界"
    ]


def test_parse_translation_payload_rejects_wrong_count_and_empty():
    with pytest.raises(ResponseFormatError):
        parse_translation_payload('{"translations":["a"]}', 2)
    with pytest.raises(ResponseFormatError):
        parse_translation_payload('{"translations":["a", 2]}', 2)
    with pytest.raises(ResponseFormatError):
        parse_translation_payload('{"translations":[""]}', 1)
    with pytest.raises(ResponseFormatError):
        parse_translation_payload("not json", 1)


def test_translate_batches_and_preserves_cues(settings):
    settings = settings.model_copy(
        update={
            "llm_batch_cues": 2,
            "llm_batch_chars": 1000,
            "llm_fit_overlong": False,
            "llm_json_mode": False,
            "llm_max_retries": 2,
        }
    )
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        user_text = _user_text(request)
        items = _subtitle_texts(user_text)
        calls.append(user_text)
        assert request.headers["authorization"] == "Bearer test-key"
        return _content({"translations": ["T" + text for text in items]})

    translator = LLMTranslator(settings, transport=httpx.MockTransport(handler))
    cues = [Cue(float(i), float(i) + 0.9, f"line {i}") for i in range(1, 6)]
    progress: list[float] = []
    live_events: list[tuple[str, str, float, float, float]] = []
    result = translator.translate(
        cues,
        source_lang="en",
        target_lang="zh",
        glossary="",
        max_chars=40,
        progress_cb=progress.append,
        cancel_check=lambda: None,
        live_cb=lambda source, translation, fraction, start, end: live_events.append(
            (source, translation, fraction, start, end)
        ),
    )

    assert len(calls) == 3  # 2 + 2 + 1 cues
    assert [cue.text for cue in result] == [f"Tline {i}" for i in range(1, 6)]
    assert [cue.source_text for cue in result] == [f"line {i}" for i in range(1, 6)]
    assert [cue.start for cue in result] == [float(i) for i in range(1, 6)]
    assert progress[-1] == 1.0
    assert live_events[-1] == ("line 5", "Tline 5", 1.0, 5.0, 5.9)
    # Every cue in a batch must be reported (not only the last cue of each batch).
    reported: list[tuple[str, str]] = []
    for source, translation, *_ in live_events:
        if not reported or reported[-1] != (source, translation):
            reported.append((source, translation))
    assert reported == [(f"line {i}", f"Tline {i}") for i in range(1, 6)]
    fractions = [fraction for _, _, fraction, *_ in live_events]
    assert fractions == sorted(fractions)
    # A later batch should include a translation from the previous batch as context.
    assert "Tline 2" in calls[1]


def test_translate_retries_invalid_json(settings):
    settings = settings.model_copy(
        update={"llm_fit_overlong": False, "llm_json_mode": False, "llm_max_retries": 2}
    )
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "not json"}}]}
            )
        body = json.loads(request.content)
        assert any("previous response was invalid" in m.get("content", "") for m in body["messages"])
        return _content({"translations": ["好"]})

    translator = LLMTranslator(settings, transport=httpx.MockTransport(handler))
    result = translator.translate(
        [Cue(0.0, 1.0, "Good")],
        source_lang="en",
        target_lang="zh",
        glossary="",
        max_chars=20,
        progress_cb=lambda _: None,
        cancel_check=lambda: None,
    )
    assert calls == 2
    assert result[0].text == "好"


def test_translate_splits_batch_when_json_stays_invalid(settings):
    settings = settings.model_copy(
        update={
            "llm_batch_cues": 2,
            "llm_batch_chars": 1000,
            "llm_fit_overlong": False,
            "llm_json_mode": False,
            "llm_max_retries": 1,
        }
    )
    calls: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        items = _subtitle_texts(_user_text(request))
        calls.append(items)
        if len(items) > 1:
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "not json"}}]}
            )
        return _content({"translations": ["T" + items[0]]})

    translator = LLMTranslator(settings, transport=httpx.MockTransport(handler))
    result = translator.translate(
        [Cue(0.0, 1.0, "one"), Cue(1.0, 2.0, "two")],
        source_lang="en",
        target_lang="zh",
        glossary="",
        max_chars=20,
        progress_cb=lambda _: None,
        cancel_check=lambda: None,
    )
    assert [cue.text for cue in result] == ["Tone", "Ttwo"]
    assert calls == [["one", "two"], ["one"], ["two"]]


def test_translate_retries_http_5xx_then_succeeds(settings):
    settings = settings.model_copy(
        update={"llm_fit_overlong": False, "llm_json_mode": False, "llm_max_retries": 3}
    )
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(500, json={"error": {"message": "temporary"}})
        return _content({"translations": ["好"]})

    translator = LLMTranslator(settings, transport=httpx.MockTransport(handler))
    result = translator.translate(
        [Cue(0.0, 1.0, "Good")],
        source_lang="en",
        target_lang="zh",
        glossary="",
        max_chars=20,
        progress_cb=lambda _: None,
        cancel_check=lambda: None,
    )
    assert calls == 2
    assert result[0].text == "好"


def test_translate_auth_failure_is_not_retried(settings):
    settings = settings.model_copy(
        update={"llm_fit_overlong": False, "llm_json_mode": False, "llm_max_retries": 3}
    )
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    translator = LLMTranslator(settings, transport=httpx.MockTransport(handler))
    with pytest.raises(TranslationError, match="鉴权失败"):
        translator.translate(
            [Cue(0.0, 1.0, "Good")],
            source_lang="en",
            target_lang="zh",
            glossary="",
            max_chars=20,
            progress_cb=lambda _: None,
            cancel_check=lambda: None,
        )
    assert calls == 1


def test_translate_json_mode_falls_back_on_400(settings):
    settings = settings.model_copy(
        update={"llm_fit_overlong": False, "llm_json_mode": True, "llm_max_retries": 3}
    )
    seen_json_mode: list[bool] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_json_mode.append("response_format" in body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "response_format unsupported"}})
        return _content({"translations": ["好"]})

    translator = LLMTranslator(settings, transport=httpx.MockTransport(handler))
    result = translator.translate(
        [Cue(0.0, 1.0, "Good")],
        source_lang="en",
        target_lang="zh",
        glossary="",
        max_chars=20,
        progress_cb=lambda _: None,
        cancel_check=lambda: None,
    )
    assert seen_json_mode == [True, False]
    assert result[0].text == "好"


def test_shorten_pass_shortens_overlong_translation(settings):
    settings = settings.model_copy(
        update={"llm_fit_overlong": True, "llm_json_mode": False, "llm_max_retries": 2}
    )
    phases: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        user_text = "\n".join(
            m.get("content", "") for m in body["messages"] if m.get("role") == "user"
        )
        if "Translations to shorten (JSON array, one string per item):" in user_text:
            phases.append("shorten")
            marker = "Translations to shorten (JSON array, one string per item):"
            payload = json.loads(user_text[user_text.rfind(marker) + len(marker) :].strip())
            assert payload == ["This is too long"]
            return _content({"translations": ["短"]})
        phases.append("translate")
        return _content({"translations": ["This is too long"]})

    translator = LLMTranslator(settings, transport=httpx.MockTransport(handler))
    result = translator.translate(
        [Cue(0.0, 1.0, "长句")],
        source_lang="zh",
        target_lang="en",
        glossary="",
        max_chars=5,
        progress_cb=lambda _: None,
        cancel_check=lambda: None,
    )
    assert phases == ["translate", "shorten"]
    assert result[0].text == "短"


def test_translate_accumulates_token_usage(settings):
    settings = settings.model_copy(
        update={
            "llm_batch_cues": 2,
            "llm_batch_chars": 1000,
            "llm_fit_overlong": False,
            "llm_json_mode": False,
            "llm_max_retries": 2,
        }
    )
    usages = [
        {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_cache_hit_tokens": 60,
        },
        {
            "prompt_tokens": 80,
            "completion_tokens": 20,
            "total_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 10},
        },
    ]
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        items = _subtitle_texts(_user_text(request))
        response = _content(
            {"translations": ["T" + text for text in items]},
            usage=usages[min(calls, len(usages) - 1)],
        )
        calls += 1
        return response

    translator = LLMTranslator(settings, transport=httpx.MockTransport(handler))
    translator.translate(
        [Cue(float(i), float(i) + 0.9, f"line {i}") for i in range(1, 4)],
        source_lang="en",
        target_lang="zh",
        glossary="",
        max_chars=40,
        progress_cb=lambda _: None,
        cancel_check=lambda: None,
    )

    assert calls == 2
    assert translator.usage == {
        "prompt_tokens": 180,
        "completion_tokens": 40,
        "total_tokens": 220,
        "cached_tokens": 70,
        "requests": 2,
    }


def test_translate_resumes_from_checkpoint(settings, tmp_path):
    settings = settings.model_copy(
        update={
            "llm_batch_cues": 2,
            "llm_batch_chars": 1000,
            "llm_fit_overlong": False,
            "llm_json_mode": False,
            "llm_max_retries": 2,
        }
    )
    cues = [Cue(float(i), float(i) + 0.9, f"line {i}") for i in range(1, 6)]
    checkpoint = tmp_path / "translate_checkpoint.json"
    calls: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        items = _subtitle_texts(_user_text(request))
        calls.append(list(items))
        return _content(
            {"translations": ["T" + text for text in items]},
            usage={
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "prompt_cache_hit_tokens": 4,
            },
        )

    class StopAfterFirstBatch(Exception):
        pass

    def stop_after_first(fraction: float) -> None:
        if fraction >= 0.35:
            raise StopAfterFirstBatch()

    translator = LLMTranslator(settings, transport=httpx.MockTransport(handler))
    with pytest.raises(StopAfterFirstBatch):
        translator.translate(
            cues,
            source_lang="en",
            target_lang="zh",
            glossary="",
            max_chars=40,
            progress_cb=stop_after_first,
            cancel_check=lambda: None,
            checkpoint_path=checkpoint,
        )
    assert calls == [["line 1", "line 2"]]
    assert checkpoint.is_file()
    assert translator.usage == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "cached_tokens": 4,
        "requests": 1,
    }

    resumed_calls_before = len(calls)
    resumed = LLMTranslator(settings, transport=httpx.MockTransport(handler))
    result = resumed.translate(
        cues,
        source_lang="en",
        target_lang="zh",
        glossary="",
        max_chars=40,
        progress_cb=lambda _: None,
        cancel_check=lambda: None,
        checkpoint_path=checkpoint,
    )
    assert calls[resumed_calls_before:] == [["line 3", "line 4"], ["line 5"]]
    assert [cue.text for cue in result] == [f"Tline {i}" for i in range(1, 6)]
    assert resumed.usage == {
        "prompt_tokens": 30,
        "completion_tokens": 15,
        "total_tokens": 45,
        "cached_tokens": 12,
        "requests": 3,
    }


def test_translate_disables_thinking_by_default_and_falls_back_on_400(settings):
    settings = settings.model_copy(
        update={"llm_fit_overlong": False, "llm_json_mode": False, "llm_max_retries": 3}
    )
    seen: list[bool] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body.get("thinking") == {"type": "disabled"})
        if "thinking" in body:
            return httpx.Response(400, json={"error": {"message": "unknown field thinking"}})
        return _content({"translations": ["好"]})

    translator = LLMTranslator(settings, transport=httpx.MockTransport(handler))
    result = translator.translate(
        [Cue(0.0, 1.0, "Good")],
        source_lang="en",
        target_lang="zh",
        glossary="",
        max_chars=20,
        progress_cb=lambda _: None,
        cancel_check=lambda: None,
    )
    assert seen == [True, False]
    assert result[0].text == "好"
    assert result[0].source_text == "Good"


def test_translate_can_enable_thinking(settings):
    settings = settings.model_copy(
        update={
            "llm_fit_overlong": False,
            "llm_json_mode": False,
            "llm_max_retries": 2,
            "llm_thinking": True,
        }
    )
    seen: list[bool] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append("thinking" in body)
        return _content({"translations": ["好"]})

    translator = LLMTranslator(settings, transport=httpx.MockTransport(handler))
    translator.translate(
        [Cue(0.0, 1.0, "Good")],
        source_lang="en",
        target_lang="zh",
        glossary="",
        max_chars=20,
        progress_cb=lambda _: None,
        cancel_check=lambda: None,
    )
    assert seen == [False]


def test_preview_translation_cancels_promptly_during_inflight_request(settings):
    settings = settings.model_copy(
        update={"llm_timeout_s": 5.0, "llm_max_retries": 1, "llm_retry_backoff_s": 0.01}
    )

    def slow_handler(request: httpx.Request) -> httpx.Response:
        time.sleep(1.5)
        return _content({"translations": ["你好"]})

    translator = LLMTranslator(settings, transport=httpx.MockTransport(slow_handler))
    deadline = time.monotonic() + 0.15

    def cancel_check() -> None:
        if time.monotonic() >= deadline:
            raise JobCancelled()

    started = time.monotonic()
    with pytest.raises(JobCancelled):
        translator.translate_block(
            "Hello",
            source_lang="en",
            target_lang="zh",
            cancel_check=cancel_check,
        )
    assert time.monotonic() - started < 1.0


def test_retry_backoff_stops_immediately_on_cancel(settings):
    settings = settings.model_copy(
        update={"llm_max_retries": 3, "llm_retry_backoff_s": 10.0}
    )
    attempts = 0

    def failing_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, json={"error": {"message": "busy"}})

    translator = LLMTranslator(settings, transport=httpx.MockTransport(failing_handler))
    deadline = time.monotonic() + 0.2

    def cancel_check() -> None:
        if time.monotonic() >= deadline:
            raise JobCancelled()

    started = time.monotonic()
    with pytest.raises(JobCancelled):
        translator.translate_block(
            "Hello",
            source_lang="en",
            target_lang="zh",
            cancel_check=cancel_check,
        )
    assert attempts == 1
    assert time.monotonic() - started < 1.0


def test_loopback_proxy_env_is_ignored_unless_explicit(settings, monkeypatch):
    captured: list[dict] = []

    class FakeClient:
        def __init__(self, **kwargs):
            captured.append(kwargs)

    monkeypatch.setattr("subtitledock.translate.httpx.Client", FakeClient)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7890")
    translator = LLMTranslator(settings)
    translator._make_client()
    assert captured[-1].get("trust_env") is False
    assert "proxy" not in captured[-1]

    explicit = LLMTranslator(
        settings.model_copy(update={"llm_proxy": "http://host.docker.internal:7890"})
    )
    explicit._make_client()
    assert captured[-1]["proxy"] == "http://host.docker.internal:7890"
    assert captured[-1]["trust_env"] is False

    monkeypatch.setenv("HTTPS_PROXY", "http://host.docker.internal:8888")
    LLMTranslator(settings)._make_client()
    assert "trust_env" not in captured[-1]
    assert "proxy" not in captured[-1]


def test_review_pass_is_enabled_by_default():
    from subtitledock.config import Settings

    assert Settings.model_fields["llm_review_pass"].default is True


def test_prompts_mention_asr_uncertainty(settings):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "你好"}}]},
        )

    translator = LLMTranslator(settings, transport=httpx.MockTransport(handler))
    assert (
        translator.translate_block("こんにちは", source_lang="ja", target_lang="zh")
        == "你好"
    )
    system = captured["body"]["messages"][0]["content"]
    assert "automatic speech recognition" in system
    assert "homophones" in system


def test_translate_review_pass_revises_every_batch_with_context(settings, tmp_path):
    settings = settings.model_copy(
        update={
            "llm_review_pass": True,
            "llm_batch_cues": 2,
            "llm_batch_chars": 1000,
            "llm_fit_overlong": False,
            "llm_json_mode": False,
            "llm_max_retries": 2,
            "llm_context_lines": 2,
        }
    )
    review_marker = "Subtitle pairs to review (JSON array of [source, draft translation]):"
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        user_text = _user_text(request)
        if review_marker in user_text:
            pairs = json.loads(user_text[user_text.rfind(review_marker) + len(review_marker) :].strip())
            calls.append(("review", user_text))
            return _content({"translations": ["R" + draft for _, draft in pairs]})
        system = body["messages"][0]["content"]
        assert "automatic speech recognition" in system
        assert "misheard" in system
        items = _subtitle_texts(user_text)
        calls.append(("translate", user_text))
        return _content({"translations": ["T" + text for text in items]})

    cues = [Cue(float(i), float(i) + 0.9, f"line {i}") for i in range(1, 6)]
    checkpoint = tmp_path / "translate_checkpoint.json"
    translator = LLMTranslator(settings, transport=httpx.MockTransport(handler))
    result = translator.translate(
        cues,
        source_lang="en",
        target_lang="zh",
        glossary="",
        max_chars=40,
        progress_cb=lambda _: None,
        cancel_check=lambda: None,
        checkpoint_path=checkpoint,
    )
    assert [cue.text for cue in result] == [f"RTline {i}" for i in range(1, 6)]
    phases = [phase for phase, _ in calls]
    assert phases == ["translate", "translate", "translate", "review", "review", "review"]
    # The second review batch receives already-reviewed lines as context.
    assert "- line 2 -> RTline 2" in calls[4][1]
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert saved["reviewed"] == [1, 2, 3, 4, 5]
    assert saved["translated"]["1"] == "RTline 1"


def test_translate_review_pass_resumes_from_reviewed_checkpoint(settings, tmp_path):
    settings = settings.model_copy(
        update={
            "llm_review_pass": True,
            "llm_batch_cues": 2,
            "llm_batch_chars": 1000,
            "llm_fit_overlong": False,
            "llm_json_mode": False,
            "llm_max_retries": 2,
        }
    )
    review_marker = "Subtitle pairs to review (JSON array of [source, draft translation]):"
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        user_text = _user_text(request)
        if review_marker in user_text:
            pairs = json.loads(user_text[user_text.rfind(review_marker) + len(review_marker) :].strip())
            calls.append("review")
            return _content({"translations": ["R" + draft for _, draft in pairs]})
        items = _subtitle_texts(user_text)
        calls.append("translate")
        return _content({"translations": ["T" + text for text in items]})

    cues = [Cue(float(i), float(i) + 0.9, f"line {i}") for i in range(1, 6)]
    checkpoint = tmp_path / "translate_checkpoint.json"

    class StopAfterReviewBatch(Exception):
        pass

    def stop_after_first_review(fraction: float) -> None:
        if fraction > 0.8:
            raise StopAfterReviewBatch()

    first = LLMTranslator(settings, transport=httpx.MockTransport(handler))
    with pytest.raises(StopAfterReviewBatch):
        first.translate(
            cues,
            source_lang="en",
            target_lang="zh",
            glossary="",
            max_chars=40,
            progress_cb=stop_after_first_review,
            cancel_check=lambda: None,
            checkpoint_path=checkpoint,
        )
    assert calls == ["translate", "translate", "translate", "review"]
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert saved["reviewed"] == [1, 2]
    assert saved["translated"]["1"] == "RTline 1"
    assert saved["translated"]["3"] == "Tline 3"

    resumed_calls_before = len(calls)
    resumed = LLMTranslator(settings, transport=httpx.MockTransport(handler))
    result = resumed.translate(
        cues,
        source_lang="en",
        target_lang="zh",
        glossary="",
        max_chars=40,
        progress_cb=lambda _: None,
        cancel_check=lambda: None,
        checkpoint_path=checkpoint,
    )
    # All translation batches and the first review batch are restored.
    assert calls[resumed_calls_before:] == ["review", "review"]
    assert [cue.text for cue in result] == [f"RTline {i}" for i in range(1, 6)]


def test_review_pass_failure_keeps_drafts_and_warns(settings):
    settings = settings.model_copy(
        update={
            "llm_review_pass": True,
            "llm_batch_cues": 10,
            "llm_batch_chars": 1000,
            "llm_fit_overlong": False,
            "llm_json_mode": False,
            "llm_max_retries": 1,
        }
    )
    review_marker = "Subtitle pairs to review (JSON array of [source, draft translation]):"

    def handler(request: httpx.Request) -> httpx.Response:
        user_text = _user_text(request)
        if review_marker in user_text:
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "not json"}}]}
            )
        items = _subtitle_texts(user_text)
        return _content({"translations": ["T" + text for text in items]})

    progress: list[float] = []
    translator = LLMTranslator(settings, transport=httpx.MockTransport(handler))
    result = translator.translate(
        [Cue(0.0, 1.0, "line 1")],
        source_lang="en",
        target_lang="zh",
        glossary="",
        max_chars=40,
        progress_cb=progress.append,
        cancel_check=lambda: None,
    )
    assert [cue.text for cue in result] == ["Tline 1"]
    assert progress[-1] == 1.0
    assert translator.warnings
    assert "复核失败" in translator.warnings[0]
