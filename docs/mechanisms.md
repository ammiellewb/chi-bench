# Harness mechanisms (`claude-code-mechanisms`)

`claude-code-mechanisms` is the stock Harbor `claude-code` harness plus four opt-in,
independently toggleable components. Each component is a **system-prompt fragment**, a set of
**Claude Code tool hooks** (stdlib Python scripts uploaded into the agent container), and
optionally a **skill**. With no mechanisms selected the harness is byte-for-byte the baseline
command, so A/B arms share one harness class and differ only by the listed component.
The same mechanisms also run on `openai-agents` for any OpenAI-compatible model; see
[Running on `openai-agents`](#running-on-openai-agents).

| Mechanism | Plan idea | What it enforces | Hooks |
|---|---|---|---|
| `preflight` | 1 — executable preflight | Terminal actions (submit, finalize, appeal, respond-to-pend, deliver, complete assessment, finalize care plan, disenroll, P2P summary) are blocked until `preflight.json` names the tool, has `ready: true`, and every check is `pass` with evidence or `na`. After success the preflight is archived and the agent is told to confirm state with a read-only call; after an error it is told to repair input first. | PreToolUse + PostToolUse on chi-bench tools |
| `policy_trace` | 2 — traceable policy use | Final decision calls (scope note below) require `policy_trace.jsonl` entries whose `source_file` resolves inside the handbook and whose `quote` appears verbatim in that file. Ships the `policy-locator` skill and `policy_locate.py` (keyword search over `references/**/*.md`). Logs handbook reads to `policy_reads.jsonl`. | PreToolUse on chi-bench tools; PostToolUse on `Read`/`Bash` |
| `criteria_ledger` | 3 — reasoning before execution | Final decision calls (scope note below) require `criteria_ledger.json`: every criterion has text, a policy source, `met` ∈ {yes, no, unknown}, chart evidence for yes/no, and a next action for unknown; a ledger for another case is rejected. | PreToolUse on chi-bench tools |
| `completion` | — finish before stopping | A Stop hook blocks ending the session (at most twice) while a finalized determination lacks a generated and delivered outcome letter. Details below. | Stop |
| `consent_gate` | 4 — patient autonomy | Not a stop rule (the rubric still requires affirmative enrollment). Ending an outreach call with `consent_obtained: true` or `engagement_status: engaged` requires `consent_record.json` with a verbatim patient quote that appears in the captured outreach turns. Refusal language in a patient reply triggers coaching: acknowledge, do not probe, one low-commitment option. A care-manager turn with three or more questions, or an overloaded patient reply, triggers pacing coaching: one narrow topic per turn with fresh permission. | PreToolUse + PostToolUse on `cm_outreach.*` |

**Scope of the decision gates.** `policy_trace` and `criteria_ledger` fire only on final
decision calls: `review.submit_nurse_case_recommendation`, `review.submit_md_case_decision`,
`determination.finalize`, `auth.submit_authorization`, `auth.finalize_provider_determination`,
`auth.respond_to_pend`, `auth.file_appeal`, `auth.file_external_appeal`, `cm_care_plan.finalize`
and (policy_trace only) `cm_intake.disenroll_case`. Intermediate saves such as
`review.save_md_review`, `review.save_criteria_evaluation`, `triage.set_disposition` and
`cm_care_plan.save_care_plan` are not gated, so the agent can draft and revise freely. In the
`pa_t019` mechanisms run both gates fired on an unnecessary re-save of the physician review and
the trial never recovered; the gates now wait for the call that actually commits the decision.

`completion` adds a Claude Code **Stop** hook. When the agent tries to end the session it
reads the observer's successful tool calls and checks follow-on rules: once
`determination.finalize` has succeeded, an outcome letter (`payer_letter_center.generate_approval`,
`generate_denial` or `generate_pend`) and `payer_letter_center.deliver` must also have succeeded.
If not, the stop is blocked with a templated reason naming the missing actions. At most
`CHI_BENCH_MECH_COMPLETION_MAX_BLOCKS` (default 2) stops are blocked, so it cannot loop; sub-agent
stops are never blocked. Evidence: in the November Sonnet 5.5 UM runs every failing P2P trial
(t016, t019, t036) finalized the determination and stopped without a letter, failing only
`outcome.letter_types`; every passing one went on to generate and deliver it.

The `preflight` success message now says to confirm the state *and then continue* with the
remaining steps. Its earlier wording ("verify … before continuing") was followed in all 6
mechanisms-arm P2P trials by a `determination.get_summary` call and an immediate stop.

## `procedure_rules` (private rule bundle)

`procedure_rules` is the general form of `completion`: the same Claude Code **Stop** hook slot,
but the obligations come from procedure rules compiled from the handbook instead of a fixed
tool-name table. chi-bench ships only the generic shell; **no rules, rule text or evaluator code
are in this repository** (the rules quote the gated handbook). The mechanism is opt-in and is
not part of `all`: select it with `mechanisms: completion,procedure_rules` (or
`all,procedure_rules`).

The harness uploads a private bundle from the host path in `CHI_BENCH_MECH_PROCEDURE_BUNDLE` to
`<state_dir>/procedure/`. The bundle holds three files:

| File | Contract |
|---|---|
| `evaluate.py` | Stdlib only, Python ≥ 3.10: `python3 -I evaluate.py --state <state.json> --rules rules.json` prints `{"violations": [{"rule_id", "explanation", "source_file", "source_quote"}]}` and exits 0 |
| `rules.json` | The compiled rules the evaluator reads |
| `manifest.json` | `policy_id`, `version`, `ir_sha256`, `status`; the hook gates only when `status` is `reviewed` |

At a stop, the hook:

1. takes the target case from the agent's own tool calls (the most frequent `CASE-…` id);
2. reads that case through the **agent's** MCP endpoint (`CHI_BENCH_MECH_MCP_URL`, set by the
   harness): `determination.get_summary`, `review.get_md_review_data`,
   `payer_letter_center.list`, `p2p.list`;
3. writes an export-shaped partial state (`procedure_state.json`, same table names as the
   verifier's `exported_state.json`) and adds the case's authorization number from the case
   records the agent was shown, which the observer keeps in `observed_cases.json`;
4. runs the evaluator and, if it reports violations, blocks the stop with each rule id,
   explanation and quoted handbook source.

It blocks at most `CHI_BENCH_MECH_PROCEDURE_MAX_BLOCKS` (default 2) times. It **fails open**:
without a bundle, with an unreviewed bundle, without an MCP URL or target case, or if a read or
the evaluator fails, it allows the stop and logs the reason in `events.jsonl`. Each completed
check logs a `procedure_check` event with the rule version and violation ids.

What it cannot see: the agent cannot read audit logs, state transitions or review decisions, so
rules over those tables evaluate against empty tables. The hook never reads the task
expectations. Its reads go through the normal services, which record read audit entries for
the case, as the agent's own reads do.

Replay (2026-11-17, rules v4 unreviewed, no agent spend): on 140 recorded PA-UM trials, the
evaluator on the hook's own view (simulated reads plus the observer's case records) matched the
evaluator on the full export in 139, with no extra flags; the one difference was a missed
violation of a rule that needs review decisions. On the recorded Sonnet 5.5 runs it flagged
every trial that finalized a determination without a letter (9 of 9 baseline, 8 of 8
mechanisms) and no passing trial.

An always-on observer (`observe_hook.py`) is added whenever any mechanism is active. It
writes one `tool_call` event per call and captures outreach turns; it never blocks.

## Running an arm

```yaml
# flat ExperimentConfig or a matrix row
agent: claude-code-mechanisms
model: anthropic/claude-sonnet-5-5
agent_kwargs:
  mechanisms: preflight,policy_trace     # or a single name, or `all`; omit for baseline
```

`configs/experiments/mechanisms_ab_matrix.yaml` holds the six-arm matrix (baseline, one row per
mechanism, all four). Decompose it with `./scripts/run_table.sh mechanisms_ab_matrix`.

Optional kwargs (also settable as `--ae` env on the agent):

| kwarg | env | default |
|---|---|---|
| `mechanisms_state_dir` | `CHI_BENCH_MECH_STATE_DIR` | `/logs/agent/mechanisms` |
| `handbook_root` | `CHI_BENCH_MECH_HANDBOOK_ROOT` | `/workspace/skills/managed-care-operations-handbook` |
| `preflight_tools` | `CHI_BENCH_MECH_PREFLIGHT_TOOLS` | see `preflight_hook.DEFAULT_TERMINAL_TOOLS` |
| `policy_tools` | `CHI_BENCH_MECH_POLICY_TOOLS` | see `policy_trace_hook.DECISION_TOOLS` |
| `ledger_tools` | `CHI_BENCH_MECH_LEDGER_TOOLS` | see `criteria_ledger_hook.DECISION_TOOLS` |

Stock `claude-code` kwargs (`max_turns`, `reasoning_effort`, `append_system_prompt`, `skills_dir`,
…) keep working; a user `append_system_prompt` is placed before the mechanism prompt.

## What lands in the trial

Everything lives under `trials/<name>/agent/mechanisms/`:

- `manifest.json`, `settings.json`, `bin/`, `skills/` — exactly what was installed.
- `events.jsonl` — every `allow`/`deny`/`post_feedback`/`tool_call`/`refusal_detected` event.
- Agent-written records: `preflight.json` → `preflight_history.jsonl`, `postcheck.jsonl`,
  `policy_trace.jsonl`, `policy_reads.jsonl`, `criteria_ledger.json`, `consent_record.json`,
  `outreach_capture.jsonl`.

Summarize arms with:

```bash
uv run python scripts/mechanisms_report.py logs/experiments/mechanisms_ab_matrix
```

Pair it with `scripts/aggregate.py` for pass@k and cost. Denies per trial and tool errors per
trial are the first things to read: a gate that fires often but does not move the reward is
costing turns, and the paper's timeout share (7.6 %) is the budget it eats into.

## Running on `openai-agents`

The same four mechanisms run on the `openai-agents` harness for any OpenAI-compatible model
(vLLM, a LiteLLM proxy, OpenRouter, OpenAI direct), so Qwen and Gemma arms can be compared with
the Claude Code arms on identical gates:

```yaml
agent: openai-agents
model: litellm/qwen3-35b            # any id served by LITELLM_BASE_URL; see routing below
agent_kwargs:
  mechanisms: all                   # same names and semantics as claude-code-mechanisms
  progress_nudge_turn: 8            # optional: nudge if no state-changing call by turn 8
  turn_budget_warning: 8            # optional: warn once when 8 turns remain
```

How it maps onto the OpenAI Agents SDK:

- The harness uploads the identical bundle (`bin/`, `skills/`, `settings.json`, `manifest.json`)
  plus a `prompt.md` (mechanism prompt with the skills inlined, since the SDK has no skill
  loader). The runner appends `prompt.md` to the Toolathlon system prompt.
- The runner reads `settings.json` and runs each hook script with `python -I` around every tool
  call, exactly as Claude Code would. A PreToolUse exit 2 returns
  `[blocked by <mechanism>] <reason>` as the tool result without executing the call; PostToolUse
  `decision: block` reasons and `additionalContext` are appended to the tool result.
- Hooks see MCP tools as `mcp__chi_bench__<ns.method>` and the local tools under their Claude
  Code names (`local-fs-read` → `Read` with `file_path`, `local-bash` → `Bash`, …), so the
  policy-read observer and the `policy_locate.py` flow work unchanged.
- When several gates block the same call, the agent gets one message:
  `[blocked by policy_trace, criteria_ledger] \`<tool>\` needs 2 records before it runs …`
  followed by a numbered section per mechanism with its JSON template, and one instruction to
  retry the same call once every file is written.
- Everything lands in the same `trials/<name>/agent/mechanisms/` layout, so
  `scripts/mechanisms_report.py` summarizes both harnesses side by side.

The opt-in nudges target the harness failures seen in the Qwen/Gemma runs (36 PA trials that never
created a case; 3 trials at the 50-turn cap): `progress_nudge_turn` injects one user-role
`[harness notice]` when no tool in `OPENAI_AGENTS_PROGRESS_TOOLS` (default: the case/intake/outreach
entry points and decision calls) has been called by turn N, and `turn_budget_warning` injects one
when N turns remain. Both are off unless set, so an unset row is the exact baseline.

## Harness resilience in `openai-agents` (always on)

`src/chi_bench/experiment/agents/openai_agents_resilience.py` wraps the SDK model and every tool
regardless of mechanisms. It changes nothing the model sees (same prompt, same tool list) unless
the model misbehaves:

| Failure in earlier runs | Behaviour now |
|---|---|
| Model calls `local_fs_read` / `chart.get_patient` for `local-fs-read` / `chart__get_patient`; SDK raises `ModelBehaviorError` and the trial aborts (33 of 100 Qwen/Gemma trials) | Separator variants resolve to the registered tool; the call executes. The trace records `requested_name`. |
| Model invents a tool that does not exist | The call is routed to a hidden sink and the model receives `ERROR: tool '<name>' does not exist … Did you mean …` as the tool result; the run continues. The trace shows the invented name with `unresolved_tool: true`. |
| Invalid JSON arguments or an exception inside a tool (`UserError`, MCP transport error) ends the run | The tool returns `ERROR: tool '<name>' failed: …` to the model. |
| Model returns neither text nor a tool call (reasoning only); the SDK treats it as the final answer and the run ends with empty output (`pa_t019`, turn 14 of 80) | The wrapper does not return that reply to the SDK. It appends one `[harness notice]` asking the model to continue and calls the model again (`empty_reply_retries`, default 1). |
| Model ends with a text reply without `claim_done` while the terminal action has not happened | A completion check (`completion_checks`, default 2) replies with the terminal actions observed so far, or the usual terminal actions for the domain when none, and asks for the remaining steps or `claim_done`. Both checks are templated on tool names only; override the terminal set with `terminal_tools`. Set either count to 0 to disable. |
| Model keeps calling `claim_done` instead of writing a final message (one Qwen trial: 49 calls, turn cap hit) | `claim_done` ends the run. A premature first call (no terminal workflow action observed yet) gets one templated pushback naming the usual terminal actions; a second call always ends the run. Accepted `claim_done` becomes the run's final output. |
| 900 s `AgentTimeoutError` leaves no per-stage data | `agent/stages.jsonl` is appended per model call and per tool call as they happen (latency, tokens, errors, blocks, nudges). `run_result.json` gains `stages` (totals and the five slowest tools) and, on an exception, `partial_usage` for the model calls that completed. |

Read `stages.jsonl` before raising limits: a long `model_sec` with few `tool_calls` is a slow model;
many short model calls with repeated `tool_errors` is a stuck loop.

## LiteLLM and vLLM routing

Both harnesses accept a `litellm/<model-id>` model (or `agent_kwargs: {provider_route: litellm}`
with any id) and read two host variables:

```bash
LITELLM_BASE_URL=http://gpubox:8000/v1   # openai-agents: any OpenAI-compatible root (vLLM works directly)
LITELLM_API_KEY=sk-...                   # optional; "litellm" is sent when unset
```

- `openai-agents` forwards them as `OPENAI_BASE_URL` / `OPENAI_API_KEY`, strips the `litellm/`
  prefix, and defaults to Chat Completions (`api_mode: responses` overrides when the server
  supports it). `cb experiment run` forwards only the LiteLLM pair for this route, not
  `OPENROUTER_API_KEY`.
- `claude-code-mechanisms` sets `ANTHROPIC_BASE_URL` to `LITELLM_BASE_URL`, which must be a
  LiteLLM proxy root exposing the Anthropic-format `/v1/messages` endpoint, and sends
  `LITELLM_API_KEY` as the agent's `ANTHROPIC_API_KEY`. Harbor keeps the model id verbatim and
  pins every Claude Code model alias to it. The native `ANTHROPIC_API_KEY` is untouched for the
  judge.

The routing is unit-tested; neither harness has yet been run live against a LiteLLM proxy.

## How it is wired

- `src/chi_bench/experiment/agents/mechanisms/components.py` — the registry
  (`MECHANISMS`), prompt composition, `settings.json` builder, bundle writer.
- `src/chi_bench/experiment/agents/mechanisms/hooks/` — stdlib-only scripts; each runs as
  `python3 -I <script>` reading the Claude Code hook JSON on stdin. Exit 2 blocks a
  PreToolUse call; PostToolUse feedback uses `decision: block` (prompt) or
  `hookSpecificOutput.additionalContext` (no prompt).
- `src/chi_bench/experiment/agents/claude_code_mechanisms_harness.py` — uploads the bundle,
  writes `$CLAUDE_CONFIG_DIR/settings.json`, copies skills, appends the composed prompt.
- `src/chi_bench/experiment/agents/openai_agents_harness.py` — same upload for `openai-agents`;
  forwards `OPENAI_AGENTS_MECHANISMS` and the nudge settings to the runner.
- `src/chi_bench/experiment/agents/openai_agents_resilience.py` — runner-side model wrapper,
  tool guard, stage log, nudges, and the in-process `MechanismGate`. It is baked into
  `chi-bench:agent` next to the runner and imports no other chi-bench module, so the agent
  image's closed source set stays closed.

Claude Code sanitizes dotted MCP tool names, so hooks see `mcp__healthverse__cm_intake_open_case`; the matcher accepts `.`, `_`, `__` and `-` between namespace and method. Hooks match native MCP names and the mcporter CLI form
(`Bash` running `npx mcporter call <alias> ns.method`), so the scripts also work if the
harness is later combined with `tool_mode: cli`.

## Smoke result (2026-11-08)

One CM task (`cm_asthma_low_coop_001`), Sonnet 5.5, `mechanisms: all`, local Docker: hooks fired
from `$CLAUDE_CONFIG_DIR/settings.json` under Claude Code 2.1.219 in print mode; every gate was
satisfied first time (0 denies, all five record files written); 47 turns, $2.58 agent cost, 5.5 min
agent wall clock; deterministic checks 14/14 and judge rubrics 4/5. The miss was
`judge.cm.outreach.quality`: after consent the agent bundled a screening batch into one turn
(the patient replied "that's a lot at once"), which the rubric treats as a hard fail. That gap
motivated the pacing coaching in `consent_gate`.

## Competition note

The gates are domain-generic (named tools and JSON schemas, no task IDs, no task-specific
content), and every record the agent writes stays under `/logs/agent`, outside the judged
workspace. Keep it that way: a mechanism keyed to a specific task would violate the Cup's
circumvention rule.
