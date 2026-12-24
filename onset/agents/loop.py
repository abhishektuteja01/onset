"""The tool-calling loop for local models (D-010: training uses a plain loop, no agent framework).

Same as RCAEval's reference loop (RCAEval/agent/react.py) with one change: when the forced final
submit is rejected (a misspelled candidate rejects the whole list), the model gets `submit_retries`
more forced turns, with the error in front of it, instead of ending with no answer.

A second change: when the history outgrows the server's context window, the latest reply's text and
the latest tool results are cut and the model is forced to submit (stop "submit_context_full"). A run
that never overflows sends exactly the same requests. A second overflow ends the run ("context_overflow").

A third change: a reply's reasoning goes back to the server on its assistant message (key "reasoning",
which vLLM's harmony parser reads for gpt-oss); replies without reasoning are sent as before.
"""

import json
import time

import litellm

from onset.agents import prompts


FORCE_SUBMIT = "Limit reached: call submit now with your best ranking."   # the CI gate watches both (onset/eval/gate.py)
USE_TOOLS = "Use the tools, and finish by calling submit."


def run_case(case_dir, model, toolkit_cls, tool_specs, completion, max_steps, temperature, submit_retries):
    """Investigate one case; returns (prediction dict, trajectory records)."""
    toolkit = toolkit_cls(case_dir)
    messages = [{"role": "system", "content": prompts.SYSTEM},
                {"role": "user", "content": prompts.case_prompt(toolkit.task)}]
    records = [{"type": "meta", "case_id": toolkit.task["case_id"], "model": model}]
    usage = {"input_tokens": 0, "output_tokens": 0, "steps": 0, "submit_retries": 0}
    stop_reason, retries_left = None, submit_retries
    context_full, noted, dropped, last_results = False, False, [], []  # last_results: (tool message, seq)
    started = time.time()

    while stop_reason is None:
        forced = usage["steps"] >= max_steps or context_full
        kwargs = {"model": model, "messages": messages, "tools": tool_specs, "temperature": temperature}
        if forced:
            if not noted:  # first forced turn
                messages.append({"role": "user", "content": FORCE_SUBMIT})
                noted = True
            kwargs["tool_choice"] = {"type": "function", "function": {"name": "submit"}}

        try:
            response = completion(**kwargs)
        except litellm.ContextWindowExceededError:
            if context_full:
                stop_reason = "context_overflow"
                break
            context_full = True
            last = next((m for m in reversed(messages) if m["role"] == "assistant"), None)
            if last is not None:  # keeps its tool_calls, so every tool result still pairs with its call
                last["content"] = "(cut: context full)"
            for m, seq in last_results:  # keeps tool_call_id and order
                m["content"] = json.dumps({"error": "result dropped: context full"})
                if seq is not None:
                    dropped.append(seq)
            records.append({"type": "context_full", "dropped_seqs": list(dropped)})
            continue
        usage["steps"] += 1
        u = getattr(response, "usage", None)
        usage["input_tokens"] += int(getattr(u, "prompt_tokens", 0) or 0)
        usage["output_tokens"] += int(getattr(u, "completion_tokens", 0) or 0)

        message = response.choices[0].message
        tool_calls = getattr(message, "tool_calls", None) or []
        assistant = {"role": "assistant", "content": message.content or ""}
        reasoning = getattr(message, "reasoning_content", None)
        if reasoning:  # thinking-off models have none, so their requests are unchanged
            assistant["reasoning"] = reasoning
        if tool_calls:
            assistant["tool_calls"] = [{"id": tc.id, "type": "function",
                                        "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                                       for tc in tool_calls]
        messages.append(assistant)
        records.append({"type": "message", **assistant})
        last_results = []

        if not tool_calls and not forced:
            messages.append({"role": "user", "content": USE_TOOLS})
            continue
        for tc in tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be a JSON object")
            except ValueError as e:
                result, seq = {"error": f"could not parse arguments: {e}"}, None
                records.append({"type": "tool_call", "seq": None, "tool": tc.function.name, "args": None,
                                "ok": False, "error": result["error"]})
            else:
                result = toolkit.call(tc.function.name, args)
                records.append({"type": "tool_call", **toolkit.calls[-1]})
                seq = toolkit.calls[-1]["seq"]
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result, default=str)})
            last_results.append((messages[-1], seq))
            if toolkit.submission is not None:
                stop_reason = "submit_context_full" if context_full else "submit"
                break
        if stop_reason is None and forced:
            if retries_left > 0:  # the forced submit was rejected or missing: try again, error in view
                retries_left -= 1
                usage["submit_retries"] += 1
            else:
                stop_reason = "no_submit"

    usage["wall_time_s"] = round(time.time() - started, 2)
    usage["tool_calls"] = len(toolkit.calls)
    submission = toolkit.submission or {"ranks": [], "reasoning": None}
    prediction = {"case_id": toolkit.task["case_id"], "ranks": submission["ranks"],
                  "reasoning": submission["reasoning"], "model": model, "stop_reason": stop_reason, "usage": usage,
                  "dropped_seqs": dropped}
    records.append({"type": "result", **prediction})
    return prediction, records
