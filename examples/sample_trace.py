"""Synthetic but realistic agent trace.

Simulates a 14-turn research agent that:
- queries the same web search twice (turns 2 and 9)
- reads the same long documentation page three times (turns 3, 6, 11)
- lists the same project directory three times (turns 1, 7, 13)
- inlines a long retrieved snippet twice (turns 4, 12)
- otherwise adds smaller, unique reasoning blocks

Each "turn" is a list of content blocks. The blocks are what would otherwise
be sent to an LLM as tool_result content alongside short assistant messages.

The repetition pattern reflects what real agents do when they re-execute
deterministic tools (file reads, repeated searches, doc fetches) without
remembering they already saw the result.
"""

from __future__ import annotations

from typing import List


DIR_LISTING = """\
project/
  README.md            (4.2 KB)
  pyproject.toml       (1.1 KB)
  src/
    runner/
      __init__.py
      cli.py           (3.8 KB)
      config.py        (2.1 KB)
      planner.py       (5.7 KB)
      executor.py      (8.3 KB)
      memory.py        (4.4 KB)
    schemas/
      __init__.py
      task.py          (1.9 KB)
      plan.py          (2.3 KB)
      result.py        (1.6 KB)
  tests/
    test_planner.py    (3.4 KB)
    test_executor.py   (5.1 KB)
    test_cli.py        (2.8 KB)
  docs/
    architecture.md    (12.4 KB)
    api.md             (8.7 KB)
    deployment.md      (5.6 KB)
"""


SEARCH_RESULT = """\
1. Speculative Decoding for Large Language Models (arxiv.org/abs/2302.01318)
   Leviathan, Kalman, Matias, 2023. Introduces a draft-then-verify scheme that
   reduces decoding latency by sampling several tokens from a smaller draft
   model in parallel and validating them with the target model.

2. Fast Inference from Transformers via Speculative Decoding (Google Research)
   Detailed write up of the same family of techniques with throughput
   benchmarks on PaLM and Chinchilla.

3. SpecInfer: Accelerating Generative LLM Serving with Tree-based Speculative
   Inference (arxiv.org/abs/2305.09781). Generalizes speculative decoding to
   tree-structured drafts, which improves accept rate at higher batch sizes.

4. Online Speculative Decoding (arxiv.org/abs/2310.07177). Adapts the draft
   model online to the target distribution observed in production traffic.

5. Medusa: Simple LLM Inference Acceleration with Multiple Decoding Heads.
   Replaces the small draft model with extra prediction heads attached to the
   target model itself. No separate draft model required.
"""


DOC_PAGE = """\
ContextManager API
==================

Overview
--------
The ContextManager owns the live conversation state for an agent run. It
exposes append_message, snapshot, rollback, and compact. Internally it tracks
two parallel views: the verbatim transcript used for replay and audit, and a
condensed working set that is forwarded to the model on each step.

Method: append_message(role, content)
-------------------------------------
Adds a message to both views. role must be one of system, user, assistant,
tool. content can be a string or a list of content parts (text, tool_use,
tool_result). The verbatim transcript stores the message as-is. The working
set may rewrite the content if a registered hook chooses to do so.

Method: snapshot() -> SnapshotHandle
------------------------------------
Returns an opaque handle that can be passed to rollback. The handle is small
and copy-safe. Snapshots are cheap because the manager retains messages by
reference, not by value.

Method: rollback(handle)
------------------------
Restores both views to the state captured by handle. Any messages appended
between snapshot and rollback are discarded. This is the primitive used by
the planner when a tool call fails its post-condition and the agent decides
to back out and try a different approach.

Method: compact(strategy)
-------------------------
Runs a registered compaction strategy over the working set. Built-in
strategies include drop-old, summarize-tools, and dedupe-blocks. Custom
strategies are registered with register_strategy(name, fn). compact never
touches the verbatim transcript.

Hooks
-----
on_append, on_compact, on_rollback. Each hook receives the manager instance
and the relevant payload. Hooks run in registration order. A hook can return
a replacement payload to alter the manager's behavior; returning None leaves
the payload unchanged.

Threading
---------
ContextManager is not thread safe. Wrap it in a per-agent lock if you fan
out tool calls across threads. The verbatim transcript can be read
concurrently as long as no append is in flight.

Errors
------
- StateError on rollback to an invalidated handle.
- StrategyNotFoundError on compact() with an unregistered name.
- ContentTypeError on append_message with an unsupported content shape.
"""


RETRIEVED_SNIPPET = """\
def run_step(self, plan: Plan) -> StepResult:
    span = self.tracer.start_span("run_step", plan_id=plan.id)
    try:
        ctx = self.context.snapshot()
        for action in plan.actions:
            if action.kind == "tool_call":
                tool_result = self.executor.invoke(action)
                self.context.append_message("tool", tool_result.payload)
                if tool_result.failed:
                    self.context.rollback(ctx)
                    return StepResult.failure(action, tool_result.error)
            elif action.kind == "assistant_message":
                self.context.append_message("assistant", action.content)
            else:
                raise ValueError(f"unknown action kind: {action.kind}")
        return StepResult.success(plan)
    finally:
        span.end()
"""


def build_trace() -> List[List[str]]:
    """Return a list of turns. Each turn is a list of content blocks."""
    turns: List[List[str]] = []

    # Turn 1: list project
    turns.append([
        "I will start by listing the project to find the planner module.",
        DIR_LISTING,
    ])

    # Turn 2: web search
    turns.append([
        "Now I will search for recent speculative decoding papers.",
        SEARCH_RESULT,
    ])

    # Turn 3: read doc page
    turns.append([
        "I need the ContextManager API to understand append_message semantics.",
        DOC_PAGE,
    ])

    # Turn 4: retrieved code snippet
    turns.append([
        "Looking at the executor's run_step to see how rollback is used.",
        RETRIEVED_SNIPPET,
    ])

    # Turn 5: small reasoning step (unique)
    turns.append([
        "The rollback path discards tool_call appends since the snapshot. "
        "That means a failed tool call is reversible at the message-log level.",
    ])

    # Turn 6: re-read doc page (repeat of turn 3)
    turns.append([
        "Let me re-read the ContextManager API to confirm hook ordering.",
        DOC_PAGE,
    ])

    # Turn 7: re-list project (repeat of turn 1)
    turns.append([
        "Listing the project again to locate the hooks module.",
        DIR_LISTING,
    ])

    # Turn 8: small reasoning step (unique)
    turns.append([
        "Hooks live in the same package as the manager. Registration order "
        "is documented as the execution order.",
    ])

    # Turn 9: re-search (repeat of turn 2)
    turns.append([
        "Re-running the search to look for online speculative decoding work.",
        SEARCH_RESULT,
    ])

    # Turn 10: small reasoning step (unique)
    turns.append([
        "Online speculative decoding adapts the draft model to live traffic. "
        "That is closer to what the planner needs.",
    ])

    # Turn 11: re-read doc page (third time)
    turns.append([
        "Re-reading the API one more time to verify the compact strategy list.",
        DOC_PAGE,
    ])

    # Turn 12: re-show code snippet (repeat of turn 4)
    turns.append([
        "Looking again at run_step to confirm the snapshot is taken before "
        "the action loop.",
        RETRIEVED_SNIPPET,
    ])

    # Turn 13: re-list project (third time)
    turns.append([
        "Final listing to confirm test file paths.",
        DIR_LISTING,
    ])

    # Turn 14: closing reasoning (unique)
    turns.append([
        "Plan: add a dedupe-blocks compaction strategy that hashes tool "
        "outputs across turns and replaces repeats with reference markers.",
    ])

    return turns
