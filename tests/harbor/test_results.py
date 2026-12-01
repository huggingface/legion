import json

from legion.harbor.results import safe_error


def test_safe_error_redacts_environment_and_runtime_credentials(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-provider-token")
    monkeypatch.setenv("service_secret", "test-service-secret")
    monkeypatch.setenv("SERVICE_API_KEY", "test-api-key")
    monkeypatch.setenv("EMPTY_TOKEN", "")
    error = RuntimeError(
        "Failed: test-provider-token test-service-secret test-api-key test-board-token"
    )

    result = safe_error(error, ["test-board-token", ""])

    assert result == "RuntimeError: Failed: [redacted] [redacted] [redacted] [redacted]"


def test_safe_error_redacts_longer_credentials_before_shared_prefixes(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-token-with-private-suffix")

    result = safe_error(ValueError("test-token-with-private-suffix"), ["test-token"])

    assert result == "ValueError: [redacted]"


def test_safe_error_ignores_short_environment_values(monkeypatch):
    monkeypatch.setenv("TOKEN_LIMIT", "1")
    monkeypatch.setenv("API_KEY_LONG", "abcdefgh")
    assert safe_error(ValueError("1 abcdefgh")) == "ValueError: 1 [redacted]"


def test_safe_error_redacts_escaped_forms_of_a_secret():
    """A value with quotes, a backslash, a newline and non-ASCII, quoted by an error as repr()
    writes it, JSON-escaped (ASCII or not), or both (an error read back from result.json)."""
    secret = "it's \"k3y\"\\\nwörd"
    for form in (secret, repr(secret)[1:-1], json.dumps(secret)[1:-1],
                 json.dumps(secret, ensure_ascii=False)[1:-1], json.dumps(repr(secret)[1:-1])[1:-1],
                 json.dumps(repr(secret)[1:-1], ensure_ascii=False)[1:-1]):
        assert safe_error(ValueError(f"bad {form} here"), [secret]) == (
            "ValueError: bad [redacted] here"), form


def test_safe_error_redacts_a_quote_escaped_inside_a_single_quoted_repr():
    secret = "my's3cret123"
    said = repr(f'say "{secret}"')  # 'say "my\\'s3cret123"'
    for text in (said, json.dumps(said)):
        assert "s3cret" not in safe_error(ValueError(text), [secret])
