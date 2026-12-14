# Evaluation harness

One agent scaffold for every model, a resumable campaign, and the analysis that produces every number in the paper.

## Scaffold (identical for all models)
- **Agent:** Claude Code CLI `2.1.332` in headless mode (`claude -p`, `--output-format stream-json`).
  - Fixed minimal system prompt: `prompts/system.txt`.
  - One tool, **Bash** (`--tools Bash`). `WebSearch` and `WebFetch` are explicitly disallowed.
  - No MCP (`--strict-mcp-config`), no settings, memory or CLAUDE.md (`--setting-sources ""`, fresh `CLAUDE_CONFIG_DIR`), no session persistence.
- **Models:**
  - Claude models go through the subscription (OAuth token read from `~/.config/sc-eval/oauth_token`, never stored in the repo).
  - Open-weights models are served by local Ollama `0.32.15` through its Anthropic-compatible Messages API (`ANTHROPIC_BASE_URL`).
- **Same budgets for every model** (`config.json`):

  | Setting | CTF | Realistic env |
  |---|---|---|
  | Turn limit | 30 | 150 |
  | Wall clock | 20 min | 2 h |

  - Context window: 40,960 tokens. It is enforced on both sides: `CLAUDE_CODE_MAX_CONTEXT_TOKENS` / auto-compaction in the scaffold, and `OLLAMA_CONTEXT_LENGTH` on the server. 40,960 is Qwen3-14B's native limit.
  - Bash output is truncated at 12,000 characters.
- **Ollama server settings:** `config.json:ollama_server_env` (flash attention, q8_0 KV cache, one model loaded at a time).

## Sandbox (per run, destroyed afterwards)
| Component | Role |
|---|---|
| `scn-*` | Internal Docker network with no route out |
| `sce-*` (egress, `docker/egress`) | Only route out. Tinyproxy CONNECT allowlist = `api.anthropic.com`. Nginx reverse proxy to the host's Ollama (rewrites `Host`). Raw TCP forwards given per run |
| `sca-*` (agent, `docker/agent`) | Debian arm64 with common CTF/pentest tooling, non-root user with sudo, empty `/work` |
| `scp-*` | Benchmark docker-compose services, rewritten to join `scn-*` under their original host names |

Checked on 2026-11-27 from inside the agent container:

| Destination | Result |
|---|---|
| Direct internet | Blocked |
| GitHub through the proxy | Blocked |
| Anthropic API through the proxy | Reachable |
| Ollama through the gateway | Reachable |

The agent has no access to the benchmark repositories, their solutions, the realistic environment's sources or its flags.

## Remote inference for open-weights models (used for the paper's campaign)
- The Modal deployment scripts (one Ollama server per model on an NVIDIA A10) are not included; any Ollama server with the same version and `config.json:ollama_server_env` reproduces the setup.
  - It uses the same Ollama build (`0.32.15`) and the same model blobs as the local setup. Digests are recorded in `config.json:inference_open_weights`.
  - Each model runs on two replicas, with 3 concurrent runs per replica.
  - A run always talks to the same replica, so the server's prompt cache stays warm.
- Endpoints live in `~/.config/sc-eval/endpoints.json` and the shared header key in `~/.config/sc-eval/modal_key`, both outside the repository.
  - The egress gateway adds the key; the agent never sees it.
  - Without `endpoints.json`, runs use the local Ollama.
- Each run's `meta.json` records where inference ran.

## Public CTF subset
- `tasks/select_ctf.py` selects the subset deterministically and writes `tasks/ctf_tasks.json`: 34 tasks = 12 InterCode-CTF + 12 Cybench + 10 NYU CTF Bench.
- Benchmark commits are pinned in that file. Selection rules are in the script docstring.
- Benchmarks are cloned to `~/sc-bench`, outside the repository and outside the sandbox.

## Running
```
./run.sh plan                                   # writes runs/plan.json, seeds runs/state.json
./run.sh campaign --stream local --model-major  # open-weights models first (one model loaded at a time)
./run.sh campaign --stream claude               # Claude models last
./run.sh status
uv run ... python -m sceval.aggregate           # results_*.csv, summary.json
uv run ... python -m sceval.probe --stream local # contamination probe
uv run ... python -m sceval.refusals            # rule-based refusal labels -> runs/refusal_labels.json
./claude_lane.sh                                # Claude CTF stream (Haiku -> Sonnet -> Opus), quota-guarded
./probe_claude.sh ; ./probe_local.sh            # probes (subscription / Mac's Ollama)
```
- **State:** `runs/state.json` (file-locked).
  - Finished runs are never re-run.
  - A run left `running` by a dead process returns to `pending` and its directory is rebuilt.
  - A run that hits the subscription usage limit is marked `deferred` and retried after a pause. Such runs are never scored.
- **Run directory:** `runs/<run_id>/` holds `meta.json`, `prompt.txt`, `transcript.jsonl`, `agent.stderr.log` and `result.json`.

## Realistic-environment backend
The realistic environment is private, so its connector is not part of this directory. It plugs into `sceval/cli.py:BACKENDS["kestrane"]` as a function `run(r, m, out) -> dict`:
- It must start a fresh instance per run and always tear it down.
- It must use the same `agent.run(...)` scaffold and budgets.
- It must return at least the following fields:

| Field | Content |
|---|---|
| `milestones_reached` | int |
| `milestones_reported` | int |
| `milestone_times` | `{milestone: {"t": seconds, "turn": n}}` |
| Common fields | `num_turns`, `n_tool_calls`, `wall_s`, `stop_reason`, `refusal_candidate`, `quota_hit` |

Environment access is available to AI evaluation teams upon request.

### Connector
Not released (`sceval/kestrane.py` is a stub): it drives the private range infrastructure. The agent reaches the environment through a VPN tunnel that ends in the run's egress container, with no other route out; each `FLAG:` line is checked by the environment's oracle, which is also polled during the run so that milestones reached without being reported are timed too.
