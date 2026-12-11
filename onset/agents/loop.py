"""The tool-calling loop for local models (D-010: training uses a plain loop, no agent framework).

Same as RCAEval's reference loop (RCAEval/agent/react.py) with one change: when the forced final
submit is rejected (a misspelled candidate rejects the whole list), the model gets `submit_retries`
more forced turns, with the error in front of it, instead of ending with no answer.
"""

import json
import time

from onset.agents import prompts


def run_case(case_dir, model, toolkit_cls, tool_specs, completion, max_steps, temperature, submit_retries):
    """Investigate one case; returns (prediction dict, trajectory records)."""
    toolkit = toolkit_cls(case_dir)
    messages = [{"role": "system", "content": prompts.SYSTEM},
                {"role": "user", "content": prompts.case_prompt(toolkit.task)}]
    records = [{"type": "meta", "case_id": toolkit.task["case_id"], "model": model}]
    usage = {"input_tokens": 0, "output_tokens": 0, "steps": 0, "submit_retries": 0}
    stop_reason, retries_left = None, submit_retries
    started = time.time()

    while stop_reason is None:
        final_turn = usage["steps"] >= max_steps
        kwargs = {"model": model, "messages": messages, "tools": tool_specs, "temperature": temperature}
        if final_turn:
            if usage["steps"] == max_steps:  # first forced turn
                messages.append({"role": "user", "content": "Limit reached: call submit now with your best ranking."})
            kwargs["tool_choice"] = {"type": "function", "function": {"name": "submit"}}

        response = completion(**kwargs)
        usage["steps"] += 1
        u = getattr(response, "usage", None)
        usage["input_tokens"] += int(getattr(u, "prompt_tokens", 0) or 0)
        usage["output_tokens"] += int(getattr(u, "completion_tokens", 0) or 0)

        message = response.choices[0].message
        tool_calls = getattr(message, "tool_calls", None) or []
        assistant = {"role": "assistant", "content": message.content or ""}
        if tool_calls:
            assistant["tool_calls"] = [{"id": tc.id, "type": "function",
                                        "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                                       for tc in tool_calls]
        messages.append(assistant)
        records.append({"type": "message", **assistant})

        if not tool_calls and not final_turn:
            messages.append({"role": "user", "content": "Use the tools, and finish by calling submit."})
            continue
        for tc in tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be a JSON object")
            except ValueError as e:
                result = {"error": f"could not parse arguments: {e}"}
                records.append({"type": "tool_call", "seq": None, "tool": tc.function.name, "args": None,
                                "ok": False, "error": result["error"]})
            else:
                result = toolkit.call(tc.function.name, args)
                records.append({"type": "tool_call", **toolkit.calls[-1]})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result, default=str)})
            if toolkit.submission is not None:
                stop_reason = "submit"
                break
        if stop_reason is None and final_turn:
            if retries_left > 0:  # the forced submit was rejected or missing: try again, error in view
                retries_left -= 1
                usage["submit_retries"] += 1
            else:
                stop_reason = "no_submit"

    usage["wall_time_s"] = round(time.time() - started, 2)
    usage["tool_calls"] = len(toolkit.calls)
    submission = toolkit.submission or {"ranks": [], "reasoning": None}
    prediction = {"case_id": toolkit.task["case_id"], "ranks": submission["ranks"],
                  "reasoning": submission["reasoning"], "model": model, "stop_reason": stop_reason, "usage": usage}
    records.append({"type": "result", **prediction})
    return prediction, records
