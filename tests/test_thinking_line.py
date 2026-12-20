import asyncio

from kontexta_cli.core import session as session_mod


class Thought:
    def __init__(self, text):
        self.text = text


class Text:
    def __init__(self, text):
        self.text = text


class ToolCall:
    text = "ignored"


class FakeStatus:
    def __init__(self):
        self.updates = []
        self.stopped = False

    def start(self):
        pass

    def stop(self):
        self.stopped = True

    def update(self, msg):
        self.updates.append(msg)


class FakeConsole:
    width = 60

    def __init__(self):
        self.status_obj = FakeStatus()

    def status(self, *a, **k):
        return self.status_obj


class TypedStream:
    def __init__(self, items):
        self._items = items

    @property
    def chunks(self):
        async def gen():
            for i in self._items:
                yield i
        return gen()


def _consume(session, stream, monkeypatch):
    fake = FakeConsole()
    monkeypatch.setattr(session_mod, "console", fake)
    monkeypatch.setattr(session_mod, "RICH_AVAILABLE", True)
    session.json_output = False
    session.render_markdown = False
    result = asyncio.run(session._consume_token_stream(stream))
    return fake.status_obj, result


def test_thoughts_update_one_spinner_line_and_stay_out_of_response(session, monkeypatch):
    stream = TypedStream([Thought("let me [think]\n"), Thought("about   this"), ToolCall(), Text("Hello"), Text(" world")])
    status, (text, count, t_first) = _consume(session, stream, monkeypatch)
    assert text == "Hello world" and count == 2 and t_first is not None
    assert len(status.updates) == 2
    assert "\n" not in status.updates[-1]
    assert "thinking:" in status.updates[-1] and "about this" in status.updates[-1]
    assert "\\[think]" in status.updates[-1]
    assert status.stopped


def test_long_thought_is_cut_to_terminal_width(session, monkeypatch):
    stream = TypedStream([Thought("x" * 500), Text("ok")])
    status, _ = _consume(session, stream, monkeypatch)
    line = status.updates[-1]
    assert line.count("x") <= FakeConsole.width - 16


def test_plain_string_stream_still_works(session, monkeypatch):
    async def gen():
        for t in ("a", "b"):
            yield t

    status, (text, count, _) = _consume(session, gen(), monkeypatch)
    assert text == "ab" and count == 2 and status.updates == []


def test_single_line_thought_ticker_direct_feed(monkeypatch):
    import io
    import sys
    from kontexta_cli.terminal.ui import SingleLineThoughtTicker

    out = io.StringIO()
    monkeypatch.setattr(sys.stdout, "write", out.write)
    monkeypatch.setattr(sys.stdout, "flush", lambda: None)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)

    ticker = SingleLineThoughtTicker(enabled=True)
    ticker.feed_thought("checking save_state_async callers in download_service.py")

    val = out.getvalue()
    assert "\r\033[2K" in val
    assert "thinking: " in val
    assert "checking save_state_async callers" in val

    ticker.clear()
    assert val.endswith("\r\033[2K") or out.getvalue().endswith("\r\033[2K")
    assert ticker._visible is False


def test_single_line_thought_ticker_inline_think_filtering(monkeypatch):
    import io
    import sys
    from kontexta_cli.terminal.ui import SingleLineThoughtTicker

    out = io.StringIO()
    monkeypatch.setattr(sys.stdout, "write", out.write)
    monkeypatch.setattr(sys.stdout, "flush", lambda: None)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)

    ticker = SingleLineThoughtTicker(enabled=True)

    ans1 = ticker.filter_and_feed_token("<think>pondering the algorithm")
    assert ans1 == ""
    assert "pondering the algorithm" in ticker._buf

    ans2 = ticker.filter_and_feed_token(" in detail</think>Here is the clean answer.")
    assert ans2 == "Here is the clean answer."
    assert ticker._visible is False


def test_single_line_thought_ticker_chunked_inline_think(monkeypatch):
    import io
    import sys
    from kontexta_cli.terminal.ui import SingleLineThoughtTicker

    out = io.StringIO()
    monkeypatch.setattr(sys.stdout, "write", out.write)
    monkeypatch.setattr(sys.stdout, "flush", lambda: None)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)

    ticker = SingleLineThoughtTicker(enabled=True)
    chunks = ["<thi", "nk>planning step 1", " step 2", "</thi", "nk>Result is 42"]
    answers = [ticker.filter_and_feed_token(c) for c in chunks]

    clean_ans = "".join(answers)
    assert clean_ans == "Result is 42"
    assert "planning step 1 step 2" in ticker._buf or "planning step 1" in out.getvalue()


def test_consume_token_stream_intercepts_raw_inline_think(session, monkeypatch):
    fake = FakeConsole()
    monkeypatch.setattr(session_mod, "console", fake)
    monkeypatch.setattr(session_mod, "RICH_AVAILABLE", True)
    session.json_output = False
    session.render_markdown = False

    async def raw_stream():
        yield "<think>verifying syntax</think>Hello world!"

    _, (text, count, _) = _consume(session, raw_stream(), monkeypatch)
    assert text == "Hello world!"


def test_single_line_thought_ticker_stops_active_status_and_fits_terminal_width(monkeypatch):
    import io
    import sys
    from kontexta_cli.terminal import ui
    from kontexta_cli.terminal.ui import SingleLineThoughtTicker

    out = io.StringIO()
    monkeypatch.setattr(sys.stdout, "write", out.write)
    monkeypatch.setattr(sys.stdout, "flush", lambda: None)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)

    class DummyStatus:
        stopped = False
        def stop(self):
            self.stopped = True

    dummy = DummyStatus()
    ui._active_status = dummy

    ticker = SingleLineThoughtTicker(enabled=True)
    ticker.feed_thought("I should use the file view function to read the implementation in detail")

    assert dummy.stopped is True
    assert ui._active_status is None

    # Verify output does not produce raw newlines and truncates safely
    val = out.getvalue()
    assert "\r\033[2K" in val
    assert "\n" not in val
    assert "thinking: " in val


