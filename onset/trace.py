"""Tracing for the on-call app (step 15, D-023): OpenTelemetry spans to a file, then to any OTLP/HTTP address.

One app thread is one trace: its id comes from the thread name, so a resumed thread adds to the same tree.
Spans go to <thread>/trace.jsonl as they end, one OTLP/JSON request per line; `send` posts the lines not sent yet.
A cluster run therefore needs no keys: pull its folder, then `onset trace-send`. Model and tool calls are wrapped
from outside, so the loop and what the model sees do not change. Nothing here may stop a note from coming out.

Where to send: OTEL_EXPORTER_OTLP_ENDPOINT and OTEL_EXPORTER_OTLP_HEADERS, from the environment or .env.tracing.
"""

import getpass
import hashlib
import json
import os
import time
import urllib.request
from base64 import b64decode
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import unquote

from dotenv import dotenv_values
from google.protobuf.json_format import MessageToDict
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.id_generator import RandomIdGenerator
from opentelemetry.trace import Status, StatusCode

from onset import config

FILE, SENT = "trace.jsonl", "trace.sent"
ENV_FILE = config.ROOT / ".env.tracing"   # git-ignored; not ".env", which litellm loads into every subprocess
BATCH = 50   # spans per request


def clean(value):
    """A span value as text, without this machine's folders or user name."""
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    for private in (str(config.ROOT), str(Path.home()), getpass.getuser()):
        text = text.replace(private, "~")
    return text


class _Ids(RandomIdGenerator):
    def __init__(self, thread):
        self.trace_id = int.from_bytes(hashlib.sha256(thread.encode()).digest()[:16], "big")

    def generate_trace_id(self):
        return self.trace_id


class _File(SpanExporter):
    def __init__(self, path):
        self.path = path

    def export(self, spans):
        body = MessageToDict(encode_spans(spans), use_integers_for_enums=True)
        for rs in body["resourceSpans"]:
            for ss in rs["scopeSpans"]:
                for s in ss["spans"]:   # OTLP/JSON wants ids in hex, protobuf's JSON gives base64
                    s.update({k: b64decode(s[k]).hex() for k in ("traceId", "spanId", "parentSpanId") if k in s})
        with open(self.path, "a") as f:
            f.write(json.dumps(body) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass


class Tracer:
    """Spans of one app thread. The current span is the parent, also across LangGraph's parallel branches."""

    def __init__(self, folder, thread, model):
        provider = TracerProvider(resource=Resource({"service.name": "onset"}), id_generator=_Ids(thread))
        provider.add_span_processor(SimpleSpanProcessor(_File(folder / FILE)))
        self.otel = provider.get_tracer("onset")
        self.common = {"langfuse.trace.name": "onset app", "session.id": clean(thread), "langfuse.trace.tags": [model]}

    @contextmanager
    def span(self, name, kind="span", input=None, start_time=None, **attrs):
        """kind: a Langfuse observation type. An error marks the span with its type only: messages can hold paths."""
        with self.otel.start_as_current_span(name, start_time=start_time, record_exception=False,
                                             set_status_on_exception=False) as s:
            put(s, **{**self.common, "langfuse.observation.type": kind, **attrs})
            if input is not None:
                put(s, **{"langfuse.observation.input": clean(input)})
            try:
                yield s
            except BaseException as e:
                s.set_status(Status(StatusCode.ERROR, type(e).__name__))
                raise

    def node(self, name, fn):
        """A graph node inside a span whose output is what the node returned."""
        def run(state):
            with self.span(name, "chain") as s:
                result = fn(state)
                output(s, result)
                return result
        return run

    def completion(self, fn, model, usd_per_s):
        """The model call inside a span: the messages new since the last call, the reply, tokens, estimated GPU cost."""
        seen = 0

        def call(**kwargs):
            nonlocal seen
            new, seen = kwargs["messages"][seen:], len(kwargs["messages"])
            with self.span("model call", "generation", new, **{"gen_ai.operation.name": "chat",
                                                               "gen_ai.request.model": model}) as s:
                started = time.time()
                r = fn(**kwargs)
                m, u = r.choices[0].message, getattr(r, "usage", None)
                output(s, {"content": m.content, "tool_calls": [
                    {"name": t.function.name, "arguments": t.function.arguments} for t in getattr(m, "tool_calls", None) or []]})
                usage(s, getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0),
                      (time.time() - started) * usd_per_s)
                return r
        return call

    def toolkit(self, cls):
        """The toolkit class with each tool call inside a span."""
        tracer = self

        class Traced(cls):
            def call(self, name, args=None):
                with tracer.span(name, "tool", args or {}, **{"gen_ai.operation.name": "execute_tool",
                                                              "gen_ai.tool.name": name}) as s:
                    result = super().call(name, args)
                    output(s, result)
                    if "error" in result:
                        s.set_status(Status(StatusCode.ERROR, "tool error"))
                    return result
        return Traced


def put(span, **attrs):
    for k, v in attrs.items():
        if v is not None:
            span.set_attribute(k, v)


def output(span, value):
    put(span, **{"langfuse.observation.output": clean(value)})


def usage(span, tokens_in, tokens_out, usd):
    put(span, **{"gen_ai.usage.input_tokens": int(tokens_in or 0), "gen_ai.usage.output_tokens": int(tokens_out or 0),
                 "gen_ai.usage.cost": usd})


def target():
    """(traces address, headers), or None when no address is set."""
    env = {**dotenv_values(ENV_FILE), **os.environ}
    base = env.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not base:
        return None
    pairs = (p.split("=", 1) for p in (env.get("OTEL_EXPORTER_OTLP_HEADERS") or "").split(",") if "=" in p)
    return base.rstrip("/") + "/v1/traces", {k.strip(): unquote(v.strip()) for k, v in pairs}


def send(folder, to, timeout=15):
    """Post the thread's spans that were not sent yet. Returns a line that says what happened; never raises."""
    if to is None:
        return f"trace saved, not sent (no address in {ENV_FILE.name}): {folder / FILE}"
    try:
        lines, sent = (folder / FILE).read_text().splitlines(), folder / SENT
        done = int(sent.read_text()) if sent.exists() else 0
        start = done
        while done < len(lines):
            batch = lines[done:done + BATCH]
            body = {"resourceSpans": [rs for x in batch for rs in json.loads(x)["resourceSpans"]]}
            req = urllib.request.Request(to[0], json.dumps(body).encode(), {"Content-Type": "application/json", **to[1]})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                rejected = (json.loads(r.read() or b"{}").get("partialSuccess") or {}).get("rejectedSpans")
            if rejected and int(rejected):
                return f"trace not fully sent: the server rejected {rejected} spans; saved in {folder / FILE}"
            done += len(batch)
            sent.write_text(str(done))
        return f"trace sent: {done - start} spans"
    except Exception as e:
        why = type(e).__name__ if isinstance(e, ValueError) else f"{type(e).__name__}: {e}"   # a bad header's ValueError quotes the key
        return f"trace not sent ({why}); `onset trace-send {folder.name}` tries again"
