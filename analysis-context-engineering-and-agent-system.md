# OpenCode: Context Engineering & Agent System Design Analysis

## Executive Summary

OpenCode is an open-source, provider-agnostic AI coding agent framework built with TypeScript/Bun. This analysis examines its two core architectural pillars: **context engineering** (how information is assembled, managed, and fed to LLMs) and **agent system design** (how agents are defined, orchestrated, and executed). The analysis is based on a thorough reading of the source code in `packages/opencode/src/`.

---

## Part I: Context Engineering

### Architecture Overview

Context in OpenCode flows through a layered pipeline:

```
Instruction Files (AGENTS.md, CLAUDE.md)
  → System Prompt (provider-specific)
    → Environment Context (cwd, git, platform)
      → Message History (with compaction filtering)
        → Tool Results (with truncation)
          → Synthetic Reminders (mid-loop injections)
            → Final LLM Input
```

### Highlights

#### 1. Provider-Specific System Prompts (system.ts:19-27)

The system maintains **separate prompt templates per LLM family** — Anthropic, OpenAI/GPT, Gemini, Trinity, and a Qwen fallback. This is not just cosmetic re-labeling: each prompt is tuned to the model's strengths and instruction-following conventions.

**Why this matters**: Different model families respond differently to the same prompt format. A prompt optimized for Claude may underperform on Gemini due to differences in tool-calling conventions, XML tag handling, or system prompt semantics. Recognizing this is a sign of production maturity.

#### 2. Two-Part System Prompt Cache Optimization (llm.ts:82-97)

```typescript
// rejoin to maintain 2-part structure for caching if header unchanged
if (system.length > 2 && system[0] === header) {
  const rest = system.slice(1)
  system.length = 0
  system.push(header, rest.join("\n"))
}
```

The code deliberately maintains a **2-part system prompt structure** where the first part (stable header) can be cache-hit across requests, and the second part (dynamic per-session) changes more frequently. This directly exploits Anthropic's prompt caching API, where the first N characters of a prompt can be cached.

**Why this matters**: At scale, prompt caching can reduce costs by 90% on cache hits. Structuring prompts to maximize cache-stable prefixes is a non-obvious optimization that shows awareness of provider economics.

#### 3. Hierarchical Instruction Resolution (instruction.ts)

Instructions are loaded from a **layered priority chain**:

1. **Project-local**: `AGENTS.md`, `CLAUDE.md`, `CONTEXT.md` (searched upward from CWD to worktree root)
2. **Global**: `~/.claude/CLAUDE.md`, config directory
3. **URL-based**: HTTP(S) instructions with 5-second timeout
4. **Per-directory**: When reading a file, any `AGENTS.md` found in ancestor directories is auto-injected

The `claims` system (line 47-65) prevents the same instruction file from being injected multiple times in the same message.

**Why this matters**: This mirrors how human developers carry context — project-specific conventions override personal defaults, and directory-level instructions provide localized guidance. The deduplication via `claims` is a subtle but important optimization that prevents context bloat.

#### 4. Intelligent Tool Output Pruning (compaction.ts:49-90)

```typescript
export const PRUNE_PROTECT = 40_000  // tokens to always keep recent
export const PRUNE_MINIMUM = 20_000  // minimum tokens before pruning triggers
```

The pruning algorithm walks backward through message history, protecting the most recent 40K tokens of tool output. Older tool results have their output replaced with `[Old tool result content cleared]` (message-v2.ts:568). The `skill` tool is explicitly protected from pruning.

**Why this matters**: Tool outputs are often the largest consumers of context (a single file read can be 10K+ tokens). The backward-walk with a protection window is an effective heuristic that preserves the most relevant context while freeing space for new work.

#### 5. Truncation with Spillover to Disk (truncation.ts)

```
MAX_LINES = 2000
MAX_BYTES = 50 * 1024 (50KB)
Retention: 7 days with hourly cleanup
```

When a tool output exceeds limits, the full output is saved to disk, and the truncated version includes a hint: "Use the Task tool to have explore agent process this file with Grep and Read." This creates a **self-referential context loop** where the agent can retrieve more detail on demand rather than consuming all context upfront.

**Why this matters**: This is a key pattern in context engineering — **lazy loading of context**. Rather than stuffing everything into the prompt, provide a summary and a mechanism for the agent to drill down. This effectively turns fixed context into an arbitrarily large virtual context.

#### 6. Compaction via Summary Agent (compaction.ts:92-194)

When context overflow is detected, a dedicated **compaction agent** generates a detailed summary prompt:

> "Provide a detailed prompt for continuing our conversation. Focus on what we did, what we're doing, which files we're working on, and what we're going to do next."

The summary replaces the conversation history, and a synthetic "Continue if you have next steps" message is injected to maintain continuity.

**Why this matters**: Using an LLM to summarize its own conversation is the industry-standard approach to infinite context. The prompt is well-crafted — it asks for **actionable continuation context** rather than a passive summary.

### Shortcomings

#### 1. Crude Token Estimation (token.ts)

```typescript
const CHARS_PER_TOKEN = 4
export function estimate(input: string) {
  return Math.max(0, Math.round((input || "").length / 4))
}
```

The entire token counting system is a single division by 4. This is a well-known rough heuristic for English text, but it has significant problems:

- **CJK text**: Chinese/Japanese/Korean characters typically produce 1-3 tokens per character, not 0.25. A Chinese prompt will be estimated at ~3x fewer tokens than actual.
- **Code**: Code with many short identifiers and special characters tends to tokenize less efficiently than natural language.
- **Impact**: The pruning thresholds (`PRUNE_PROTECT = 40_000` tokens) are calibrated against this estimate. If the estimate is off by 2-3x for certain languages or content types, either too much or too little context will be pruned.

**Recommendation**: Use `tiktoken` (or provider-specific tokenizers) for accurate counting, at least for the overflow detection path. The pruning path can tolerate rougher estimates since it's a heuristic anyway.

#### 2. Dead Code in Environment Prompt (system.ts:42-49)

```typescript
`  ${
  project.vcs === "git" && false  // <-- always false
    ? await Ripgrep.tree({ cwd: Instance.directory, limit: 50 })
    : ""
}`
```

The `<directories>` section in the environment prompt is hardcoded to always be empty (`&& false`). This suggests a planned feature — injecting a directory tree into the system prompt — was disabled and never cleaned up. The empty `<directories></directories>` tags still waste tokens on every request.

**Recommendation**: Either complete the feature (directory tree injection is genuinely useful for orienting the model) or remove the dead code entirely.

#### 3. No Context Budget Planner

The system detects context overflow reactively (after a response), but there is **no proactive context budget allocation**. When assembling a prompt, the system does not:

- Calculate how much context is available
- Decide which instruction files to include based on available budget
- Prioritize recent messages over older ones within a single turn
- Truncate system prompts when user content is large

This means a single large file attachment could push the system into immediate compaction, discarding valuable conversation history.

**Recommendation**: Implement a context budget planner that runs before the LLM call. Estimate token costs of each component (system prompt, instructions, messages, tools), and make trade-offs (e.g., drop older instruction files, truncate system prompt) to stay within budget.

#### 4. `filterCompacted` Ordering Inefficiency (message-v2.ts:697-712)

```typescript
export async function filterCompacted(stream: AsyncIterable<MessageV2.WithParts>) {
  const result = [] as MessageV2.WithParts[]
  for await (const msg of stream) {
    result.push(msg)
    // ... check for compaction boundary
  }
  result.reverse()  // <-- reverses the entire array
  return result
}
```

Messages are streamed in reverse chronological order (newest first), accumulated into an array, then reversed. For long conversations with many messages before a compaction boundary, this results in unnecessary memory allocation and O(n) reversal. This is a minor performance concern but indicative of a design where the message storage order doesn't match the consumption order.

#### 5. Plugin System Can Silently Empty System Prompts (llm.ts:84-91)

```typescript
await Plugin.trigger("experimental.chat.system.transform", ..., { system })
if (system.length === 0) {
  system.push(...original)
}
```

A misbehaving plugin can clear the system prompt array. The fallback restores the original, but the check only triggers if the array is **completely empty**. A plugin that replaces prompts with garbage strings will not be caught.

**Recommendation**: Add validation/sanity checking on plugin-modified system prompts.

#### 6. No Semantic Deduplication in Instructions

If `AGENTS.md` and `CLAUDE.md` contain overlapping instructions (which is common when teams migrate between systems), both will be included in the context verbatim. The `claims` system only deduplicates at the file level, not at the content level.

---

## Part II: Agent System Design

### Architecture Overview

```
Agent Configuration (agent.ts)
  → Session Loop (prompt.ts:loop)
    → Message Assembly + Reminders
      → Tool Resolution + Permission Check
        → Processor (processor.ts) → LLM Stream
          → Event Processing (tool calls, text, reasoning)
            → Compaction / Continuation / Stop
```

### Highlights

#### 1. Clean Agent Taxonomy (agent.ts)

Agents are categorized into three modes:
- **primary**: User-facing agents (`build`, `plan`)
- **subagent**: Delegated specialists (`general`, `explore`)
- **all**: Custom agents available everywhere

Each agent carries its own **permission ruleset**, **temperature**, **model override**, and **step limit**. The hidden agents (`compaction`, `title`, `summary`) are system-internal and invisible to users.

**Why this matters**: This taxonomy cleanly separates concerns. The `plan` agent has edit tools denied except for plan files. The `explore` agent has only read-only tools. This is defense-in-depth — even if the LLM hallucinates a tool call, the permission system blocks it.

#### 2. Streaming Event-Driven Processor (processor.ts)

The processor handles 15+ event types in a streaming loop:

```
reasoning-start/delta/end → tool-input-start/delta/end →
tool-call → tool-result/error → text-start/delta/end →
start-step/finish-step → start/finish/error
```

Each event incrementally updates persisted message parts. The processor is **fully resumable** — if interrupted, the message state reflects exactly how far execution got.

**Why this matters**: Streaming with incremental persistence is critical for user experience and reliability. Users see real-time tool execution and text generation. If the process crashes, incomplete tool calls are marked as errors rather than left dangling.

#### 3. Doom Loop Detection (processor.ts:144-168)

```typescript
const DOOM_LOOP_THRESHOLD = 3
// checks last 3 tool calls for identical tool + identical input
if (lastThree.every(p =>
  p.type === "tool" &&
  p.tool === value.toolName &&
  JSON.stringify(p.state.input) === JSON.stringify(value.input)
)) {
  await PermissionNext.ask({ permission: "doom_loop", ... })
}
```

If the agent calls the same tool with the same input 3 times in a row, execution pauses for user confirmation. This catches a common failure mode where the LLM gets stuck in a retry loop.

**Why this matters**: Without this, a model could burn through an entire context window (and significant API costs) making the same failing tool call repeatedly. The threshold of 3 is conservative enough to avoid false positives while catching genuine loops.

#### 4. Tool Call Repair (llm.ts:189-209)

```typescript
async experimental_repairToolCall(failed) {
  const lower = failed.toolCall.toolName.toLowerCase()
  if (lower !== failed.toolCall.toolName && tools[lower]) {
    return { ...failed.toolCall, toolName: lower }
  }
  return {
    ...failed.toolCall,
    input: JSON.stringify({ tool: failed.toolCall.toolName, error: failed.error.message }),
    toolName: "invalid",
  }
}
```

When a tool call fails (e.g., case mismatch in tool name), the system attempts automatic repair (lowercase matching). If repair fails, it routes to an `invalid` tool that reports the error back to the LLM, giving it a chance to self-correct.

**Why this matters**: LLMs occasionally produce tool names with incorrect casing. Rather than failing the entire turn, this gracefully recovers. The fallback to `invalid` is particularly elegant — it keeps the model in the loop rather than crashing.

#### 5. Permission System with Pattern Matching (permission/next.ts)

Permissions use a **last-match-wins** evaluation with glob patterns:

```typescript
export function evaluate(permission: string, pattern: string, ...rulesets: Ruleset[]): Rule {
  const merged = merge(...rulesets)
  const match = merged.findLast(
    (rule) => Wildcard.match(permission, rule.permission) && Wildcard.match(pattern, rule.pattern)
  )
  return match ?? { action: "ask", permission, pattern: "*" }
}
```

This allows fine-grained control: `"edit": { "*": "deny", ".opencode/plans/*.md": "allow" }` denies all edits except plan files. The default fallback is `ask`, which is the safest default.

**Why this matters**: The permission system is the safety boundary between the LLM and the user's system. Last-match-wins with glob patterns is expressive enough to handle real-world use cases (e.g., allow bash but deny specific dangerous commands) while remaining simple to configure.

#### 6. Plan Mode Workflow (prompt.ts:1279-1363)

The plan mode implements a structured 5-phase workflow:

1. **Initial Understanding**: Launch explore agents in parallel
2. **Design**: Launch general agents to design implementation
3. **Review**: Read critical files, verify alignment
4. **Final Plan**: Write to plan file (the only editable file)
5. **Exit**: Call `plan_exit` to signal completion

This is injected as a synthetic system reminder only when plan mode is active. The plan file path is session-scoped and persists across agent switches.

**Why this matters**: This is a structured reasoning protocol that constrains the LLM's behavior during planning. By restricting edits to a single plan file and enforcing a phased workflow, it prevents the common failure mode of LLMs diving straight into implementation without adequate analysis.

#### 7. LiteLLM Proxy Compatibility (llm.ts:169-181)

```typescript
if (isLiteLLMProxy && Object.keys(tools).length === 0 && hasToolCalls(input.messages)) {
  tools["_noop"] = tool({ description: "Placeholder...", ... })
}
```

When message history contains tool calls but no active tools are needed (e.g., during compaction), some proxy servers reject the request. The system inserts a dummy `_noop` tool to satisfy validation requirements.

**Why this matters**: This is the kind of real-world compatibility hack that only comes from production experience. It shows the codebase has been battle-tested against diverse deployment configurations.

### Shortcomings

#### 1. No Max Retry Limit in Processor Loop (processor.ts:339-357)

```typescript
const retry = SessionRetry.retryable(error)
if (retry !== undefined) {
  attempt++
  const delay = SessionRetry.delay(attempt, ...)
  await SessionRetry.sleep(delay, input.abort)
  continue  // <-- no max attempt check
}
```

The retry loop has exponential backoff but **no maximum attempt count**. If a provider consistently returns retryable errors (e.g., prolonged outage), the system will retry indefinitely until the user manually cancels. The delay grows exponentially (2s, 4s, 8s, 16s, 32s...) but caps at 30 seconds without headers, meaning sustained retries at 30-second intervals.

**Recommendation**: Add a maximum retry count (e.g., 5-10 attempts) after which the error is surfaced to the user rather than silently continuing.

#### 2. JSON.stringify for Input Comparison in Doom Loop (processor.ts:154)

```typescript
JSON.stringify(p.state.input) === JSON.stringify(value.input)
```

Doom loop detection compares tool inputs via `JSON.stringify`. This is fragile because JSON.stringify does not guarantee key ordering — `{a:1, b:2}` and `{b:2, a:1}` may produce different strings depending on the runtime. In Bun/V8, property order is typically insertion order, so this works in practice but is not contractually guaranteed.

**Recommendation**: Use a deep equality comparison (e.g., `lodash.isEqual` or `fast-deep-equal`) instead of stringified comparison.

#### 3. Subagent Cannot Return Structured Data

The task/subagent tool (prompt.ts:329-496) communicates results back to the parent agent via a flat string output:

```typescript
output: result.output  // string
```

Subagents cannot return structured data (e.g., a list of findings, a code diff, a set of file paths) that the parent agent could programmatically process. Everything must be serialized to text, parsed by the LLM, and may lose fidelity.

**Recommendation**: Consider supporting structured output from subagents (e.g., JSON schemas or typed result objects) to enable more reliable multi-agent coordination.

#### 4. Agent Configuration is Instance-Scoped Singleton (agent.ts:51)

```typescript
const state = Instance.state(async () => { ... })
```

Agent configurations are loaded once per instance (project) and cached. If the user modifies their config file during a session, the changes are not reflected until the process restarts. This is a reasonable trade-off for performance, but it means dynamic agent configuration (e.g., adding a custom agent mid-session) requires a restart.

#### 5. No Inter-Agent Communication

Subagents (explore, general) operate independently and cannot communicate with each other. When multiple explore agents are launched in parallel during plan mode, they may duplicate work (searching the same files) because there is no shared scratchpad or result-sharing mechanism.

**Recommendation**: Consider a lightweight shared context (e.g., a session-scoped key-value store) that parallel subagents can read from and write to, enabling coordination and deduplication.

#### 6. Permission Persistence Disabled (permission/next.ts:224-225)

```typescript
// TODO: we don't save the permission ruleset to disk yet until there's
// UI to manage it
// await Storage.write(["permission", Instance.project.id], s.approved)
```

The "always allow" permission approvals are stored in memory only. If the process restarts, all previously approved permissions are lost, forcing the user to re-approve the same actions. This creates friction for long-running development workflows.

#### 7. Synthetic Message Fragility (prompt.ts:592-607)

Mid-loop user messages are wrapped in `<system-reminder>` tags:

```typescript
part.text = [
  "<system-reminder>",
  "The user sent the following message:",
  part.text,
  "Please address this message and continue with your tasks.",
  "</system-reminder>",
].join("\n")
```

This relies on the LLM correctly interpreting XML-like tags. Some models (especially smaller or non-Anthropic models) may not handle these tags reliably, potentially treating them as literal text or ignoring the framing.

---

## Part III: Cross-Cutting Observations

### Strengths of the Overall Architecture

1. **Provider-Agnostic Design**: The abstraction over 20+ LLM providers via the Vercel AI SDK is well-executed. Provider-specific quirks (Codex instructions, LiteLLM noop tools, Anthropic thinking tokens) are handled in transform layers rather than polluting core logic.

2. **Event-Driven with Persistence**: Every state change (message update, part update, tool status) is persisted incrementally. This makes the system crash-resilient and enables real-time UI updates across multiple interfaces (TUI, Web, Desktop).

3. **Plugin Extensibility**: The `Plugin.trigger()` hooks at key points (system prompt transform, message transform, tool execution before/after, shell env) enable customization without modifying core code. This is a good extension point architecture.

4. **Zod-First Type Safety**: All schemas (messages, parts, tools, permissions, config) use Zod for runtime validation with full TypeScript type inference. This eliminates a class of bugs where invalid data propagates silently.

### Areas for Improvement

1. **Observability Gap**: There is minimal structured observability in the context pipeline. When a prompt fails or produces poor results, it's difficult to inspect what context was actually sent. Adding a debug mode that dumps the complete assembled prompt (with token counts per section) would significantly aid troubleshooting.

2. **Testing Surface**: The context assembly path (instruction resolution → system prompt → message history → tool wrapping → final prompt) is complex and highly stateful. Unit testing individual stages and integration testing the full pipeline would catch regressions in context quality.

3. **Context Metrics Fragmentation**: Context metrics calculation is duplicated between `packages/app/src/components/session/session-context-metrics.ts` (UI) and the core session logic. The spec `specs/12-session-context-metrics-shared.md` acknowledges this and proposes unification.

---

## Summary Table

| Dimension | Highlights | Shortcomings |
|---|---|---|
| **Token Management** | Cache-optimized 2-part prompts; lazy context via disk spillover | Crude char/4 estimation; no proactive budget planner |
| **Context Assembly** | Hierarchical instructions with claims dedup; provider-specific prompts | Dead code in environment; no semantic dedup |
| **Compaction** | LLM-based summary agent; intelligent pruning with protection window | Reactive-only overflow detection |
| **Agent Taxonomy** | Clean primary/subagent/all separation; per-agent permissions | No inter-agent communication; singleton config |
| **Execution Loop** | Streaming with incremental persistence; doom loop detection | Unlimited retries; fragile JSON comparison |
| **Permissions** | Glob patterns with last-match-wins; ask as safe default | Persistence disabled; no UI for management |
| **Extensibility** | Rich plugin hooks; provider transform layers | Plugin can corrupt system prompt silently |
