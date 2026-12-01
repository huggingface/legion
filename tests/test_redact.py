"""legion.redact: every form of a secret is replaced, also across the pieces a file is read in
and when one secret is a prefix or substring of another; a file too large to scrub is never
kept unscrubbed; nothing is read through a symlink."""

import json
import os
import urllib.parse

import pytest

from legion import redact
from legion.redact import TooLarge, copy_scrubbed, safe_files, scrub, scrub_file, write_scrubbed

SHORT = "sk-proj-12345678"
LONG = "sk-proj-12345678-REAL-TAIL-9999"  # SHORT is its prefix
INNER = "proj-12345678-REAL"  # a substring of LONG


@pytest.mark.parametrize("pad", range(0, 70, 3))
def test_a_secret_across_a_piece_boundary_is_replaced_whole(tmp_path, monkeypatch, pad):
    monkeypatch.setattr(redact, "CHUNK", 64)
    src = tmp_path / "in.txt"
    src.write_bytes(b"x" * pad + LONG.encode() + b" and " + SHORT.encode() + b" " + INNER.encode())
    out = tmp_path / "out.txt"
    write_scrubbed(out, src, {SHORT, LONG, INNER})
    assert out.read_bytes() == b"x" * pad + b"[redacted] and [redacted] [redacted]"


def test_every_escaped_form_is_replaced():
    """Backslashes, quotes, newlines and non-ASCII, as written, JSON-escaped (ASCII or not,
    and twice), as repr() and ascii() write them, URL-encoded, and as Harbor masks them."""
    secret = 'pa"ss\\wörd\n-0123456789'
    once = json.dumps(secret)[1:-1]
    forms = [secret, once, json.dumps(secret, ensure_ascii=False)[1:-1], json.dumps(once)[1:-1],
             json.dumps(json.dumps(secret, ensure_ascii=False)[1:-1], ensure_ascii=False)[1:-1],
             repr(secret)[1:-1], ascii(secret)[1:-1], urllib.parse.quote(secret, safe=""),
             secret[:4] + "****" + secret[-3:]]
    for form in forms:
        data = f"before {form} after".encode()
        assert scrub(data, {secret}) == b"before [redacted] after", form
    assert scrub(b'{"MSGBOARD_TOKEN": "abcd****xyz"}', set()) == (
        b'{"MSGBOARD_TOKEN": "[redacted]"}')  # any Harbor mask, its value unknown
    assert scrub(b"a short one: abc", {"abc"}) == b"a short one: abc"  # under MIN_SECRET


def test_an_errors_repr_inside_json_is_replaced():
    """An exception's `{value!r}` written into a JSON string (Harbor's result.json): repr()'s
    escapes, then JSON's, of a value with quotes, a backslash, a newline and non-ASCII."""
    secret = "it's \"a\" k3y\\\nwörd-0123"
    for quoted in (repr(secret)[1:-1], ascii(secret)[1:-1]):
        for form in (json.dumps(quoted)[1:-1], json.dumps(quoted, ensure_ascii=False)[1:-1]):
            assert scrub(f'{{"exception_message": "bad {form}"}}'.encode(), {secret}) == (
                b'{"exception_message": "bad [redacted]"}'), form
    message = json.dumps({"exception_message": f"Non-numeric reward {secret!r}"})
    assert secret not in json.loads(scrub(message.encode(), {secret}))["exception_message"]


def test_a_name_too_long_for_its_temporary_file_is_still_scrubbed(tmp_path):
    path = tmp_path / ("n" * 250)  # NAME_MAX is 255: plus TMP_SUFFIX it would not fit
    path.write_text(f"key {LONG}")
    scrub_file(path, {LONG})
    assert path.read_text() == "key [redacted]"
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_a_file_too_large_to_scrub_is_never_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGION_REDACT_MAX_BYTES", "100")
    big = tmp_path / "src" / "big.log"
    big.parent.mkdir()
    big.write_bytes(LONG.encode() * 10)
    (tmp_path / "src" / "small.txt").write_text(f"key {LONG}")
    dropped = copy_scrubbed(tmp_path / "src", tmp_path / "dest", ["."], {LONG})
    assert dropped == [big]
    assert sorted(p.name for p in (tmp_path / "dest").iterdir()) == ["small.txt"]
    assert (tmp_path / "dest" / "small.txt").read_text() == "key [redacted]"
    with pytest.raises(TooLarge):
        scrub_file(big, {LONG})
    assert not big.exists() and not list(tmp_path.rglob("*.legion-tmp"))


def test_found_never_scans_a_file_too_large_to_scrub(tmp_path, monkeypatch):
    """Scrubber.found(bounded=True) raises TooLarge past max_bytes(), as stream() does, before
    reading on: such a file is dropped, never scanned to its end. Unbounded (export's check of
    the files it wrote itself) it scans as before."""
    monkeypatch.setenv("LEGION_REDACT_MAX_BYTES", "100")
    big, small = tmp_path / "big.log", tmp_path / "small.log"
    big.write_bytes(b"x" * 200)
    small.write_bytes(b"x" * 50 + LONG.encode())
    scrubber = redact.Scrubber.of({LONG})
    with pytest.raises(TooLarge):
        scrubber.found(big, bounded=True)
    assert scrubber.found(small, bounded=True)
    assert not scrubber.found(big)


def test_a_quote_escaped_inside_a_single_quoted_repr_is_replaced():
    """A value with a `'` and no `"`, inside a repr that chose single quotes (`\\'`), also
    JSON-escaped."""
    secret = "my's3cret123"
    said = repr(f'say "{secret}"')
    for text in (said, json.dumps(said)):
        assert b"s3cret" not in scrub(text.encode(), {secret}), text


def test_scrub_file_rewrites_in_place(tmp_path):
    path = tmp_path / "result.json"
    path.write_text(json.dumps({"stdout": f"token={LONG}"}))
    scrub_file(path, {LONG})
    assert json.loads(path.read_text()) == {"stdout": "token=[redacted]"}


def test_no_file_is_read_through_a_symlink(tmp_path):
    trial, outside = tmp_path / "trial", tmp_path / "outside"
    (outside / "verifier").mkdir(parents=True)
    (outside / "verifier" / "host.txt").write_text("not the Trial's")
    (trial / "verifier").mkdir(parents=True)
    (trial / "verifier" / "reward.txt").write_text("1")
    (trial / "verifier" / "link.txt").symlink_to(outside / "verifier" / "host.txt")
    (trial / "steps").mkdir()
    (trial / "steps" / "evil").symlink_to(outside)
    found = safe_files(trial, ["verifier", "steps/*/verifier"])
    assert found == [trial / "verifier" / "reward.txt"]
    assert redact.safe_file(trial, "steps/evil/verifier/host.txt") is None
    assert redact.safe_file(trial, "../outside/verifier/host.txt") is None


def test_a_fifo_swapped_in_never_blocks_the_scrub(tmp_path):
    fifo = tmp_path / "artifact.log"
    os.mkfifo(fifo)  # no writer: a blocking open would hang here
    with pytest.raises(OSError, match="not a regular file"):
        write_scrubbed(tmp_path / "out.log", fifo, {LONG})
    assert not list(tmp_path.glob("out.log*"))


@pytest.mark.parametrize("pad", range(0, 300, 7))
def test_an_unbounded_pattern_across_a_boundary_is_replaced_whole(tmp_path, monkeypatch, pad):
    """An extra pattern with no fixed length (a token shape) that reaches the end of a piece
    waits for the next one: never half replaced."""
    monkeypatch.setattr(redact, "CHUNK", 64)
    token = b"tok_" + b"A" * 300
    src = tmp_path / "in.txt"
    src.write_bytes(b"x" * pad + token + b" end" + b"y" * 600)
    out = tmp_path / "out.txt"
    write_scrubbed(out, src, redact.Scrubber([], extra=[rb"tok_[A-Za-z]{20,}"]))
    assert out.read_bytes() == b"x" * pad + b"[redacted] end" + b"y" * 600


@pytest.mark.parametrize("pad", range(250, 400))
def test_a_lookbehind_across_a_boundary_still_sees_its_context(tmp_path, monkeypatch, pad):
    """A pattern that looks back (a token right after a JSON `\\n`) matches whatever piece the
    escape and the token fall in."""
    monkeypatch.setattr(redact, "CHUNK", 64)
    src = tmp_path / "in.txt"
    src.write_bytes(b"x" * pad + b"\\ntok_" + b"A" * 40 + b" end" + b"y" * 600)
    out = tmp_path / "out.txt"
    write_scrubbed(out, src, redact.Scrubber([], extra=[rb"(?<=\\n)tok_[A-Za-z]{20,}"]))
    assert out.read_bytes() == b"x" * pad + b"\\n[redacted] end" + b"y" * 600


@pytest.mark.parametrize("pad", range(200, 330, 3))
def test_a_long_lookbehind_token_across_a_boundary_is_replaced_whole(tmp_path, monkeypatch, pad):
    """A token longer than `keep` (256), found by a positive lookbehind, reaching the end of a
    piece; and a negative lookbehind judged with the bytes before a piece: never cut, never
    matched inside a word."""
    monkeypatch.setattr(redact, "CHUNK", 64)
    extra = [rb"(?<=\\n)tok_[A-Za-z]{20,}", rb"(?<![A-Za-z])key_[0-9]{20,}"]
    src = tmp_path / "in.txt"
    src.write_bytes(b"x" * pad + b"\\ntok_" + b"A" * 400 + b" wordkey_" + b"1" * 30
                    + b" key_" + b"2" * 30 + b" " + b"y" * 600)
    out = tmp_path / "out.txt"
    write_scrubbed(out, src, redact.Scrubber([], extra=extra))
    assert out.read_bytes() == (b"x" * pad + b"\\n[redacted] wordkey_" + b"1" * 30
                                + b" [redacted] " + b"y" * 600)
    assert redact.Scrubber([], extra=extra).found(src)
    clean = tmp_path / "clean.txt"
    clean.write_bytes(b"x" * pad + b" wordkey_" + b"1" * 30 + b" " + b"y" * 600)
    assert not redact.Scrubber([], extra=extra).found(clean)


def test_paths_out_of_the_source_or_destination_are_never_used(tmp_path):
    src, dest, outside = tmp_path / "src", tmp_path / "dest", tmp_path / "outside"
    (src / "verifier").mkdir(parents=True)
    (src / "verifier" / "reward.txt").write_text("1")
    outside.mkdir()
    (outside / "host.txt").write_text("host")
    assert safe_files(src, ["../outside", str(outside), "verifier"]) == [
        src / "verifier" / "reward.txt"]
    dest.mkdir()
    (dest / "verifier").symlink_to(outside)  # a link already in the destination
    copy_scrubbed(src, dest, ["verifier"], {LONG})
    assert sorted(p.name for p in outside.iterdir()) == ["host.txt"]


def test_short_values_are_skipped_and_masks_are_escaped_too():
    assert redact.secret_forms({'a"b\\c'}) == []  # under MIN_SECRET, however it escapes
    secret = "tokén-0123456789"
    masked = secret[:4] + "****" + secret[-3:]
    forms = set(redact.secret_forms({secret}))
    assert {masked.encode(), json.dumps(masked)[1:-1].encode()} <= forms
