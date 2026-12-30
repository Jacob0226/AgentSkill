---
name: sglang-pr
description: Shrink an sgl-project/sglang change to one must-have mechanism, self-review it, then write the PR description in the Summary / Scope / Test plan format, each section capped at 100 words with the detail carried by tables. Use when opening, splitting, drafting, or rewriting an SGLang PR or its body, especially for AMD/ROCm performance work on MI355X.
---
# SGLang PR

## Before writing: shrink the change

Reviewers judge the diff, not the description. Maintainers have asked for small, focused PRs that carry only must-have code: a large changeset is slow to review and CI cannot cover its lines. #52764, #52765 and #52766 were sent back for this. Do these steps before any description work.

| Step | Rule |
| --- | --- |
| One mechanism per PR | If two changes could each ship alone and each has its own gain, they are two PRs. A Summary table with several independent rows is the sign to split |
| Must-have only | Keep a hunk only if this PR's Test plan measures its gain, or another kept hunk needs it (correctness, a gate, a test). Drop opportunistic refactors and micro-cleanups, above all those that touch CUDA or shared code: #52766's merged RNG draws, lazy `BumpAllocator` and cached output init changed CUDA behaviour for no measured gain |
| No dependency PRs in the branch | The reviewer sees the whole branch against `main`; "review the last two commits" does not shrink it. #52764 showed 16 files and +1,338 lines while its own change was 10 files and +635. Wait until the dependency merges, then open |
| Self-review | Run the `sglang-pr-review` skill on `git diff upstream/main...HEAD` (and a Bugbot subagent). Fix every Must fix before `gh pr create` |
| Cross-model review | Then run the GPT-Astra reviewer subagent below. Fix every Must fix before `gh pr create` and before every push to an open PR |

Then write the description: three sections, in this order: **Summary**, **Scope**, **Test plan**. Nothing else.

No `Changes` section. Summary already says what the change does; a file-by-file list only
restates the diff the reviewer is about to read.

## Write for a reviewer who has not read the code

This is the rule that outranks the rest. There are far more PRs than reviewers, and whoever
picks up an AMD change is rarely the person who wrote the path you are touching. Every symbol
they have to look up is a reason to put the tab aside. A PR a newcomer can follow gets merged; a
correct one that reads like a design document waits.

**Open with the observable failure, in plain words, before any symbol.** What breaks, what the
operator sees, and what that symptom means — then name the function.
[#37673](https://github.com/sgl-project/sglang/pull/37673) is the model to copy: it starts with
the checkpoint that will not load and the exact assertion, adds one sentence of translation ("the
2x width is the signature of an MXFP4-packed parameter meeting an unpacked BF16 weight — i.e. a
layer the checkpoint excluded from quantization got quantized anyway"), and only then reaches for
`should_ignore_layer`.

Tests to run against your own Summary:

| Symptom | Fix |
| --- | --- |
| The first sentence names a private function | Move it down. Open with what fails. |
| One sentence carries three or more symbols | Split it, or replace two of them with what they do |
| Following it needs another file open | Say what that file does, in words, instead of citing it |
| The design arrives before the problem | Reverse them: problem, cause, fix |

With more than one root cause, number them. #37673's "1. Already-fused modules named directly.
2. Per-expert MoE excludes." gives a reviewer two short claims to check one at a time instead of
one paragraph to untangle.

Simple means fewer unexplained symbols, never vaguer claims. The measured-numbers rule below is
not relaxed by this one.

## Simple English

Use simple English. Short sentences, common words, and say what you mean.

Skip fancy wording and uncommon grammar. A rare word, or a clause stuffed inside another clause, hides the point. If a sentence needs a second read, split it or use a plainer word.

| Avoid | Write |
| --- | --- |
| "This obviates the necessity of a separate kernel." | "This removes the need for a separate kernel." |
| "The kernel, having been selected by a heuristic that assumes even M, then..." | "The heuristic assumes even M and picks a kernel. That kernel then..." |

## Favour the reviewer over the abstraction

When a clean object-oriented shape and an obvious diff pull apart, take the obvious diff.
Reviewer attention is the scarce resource; elegance is not.

| Prefer | Over |
| --- | --- |
| An explicit `if is_hip():` where the reviewer is already reading | A dispatch layer that moves the decision somewhere they must go find |
| Four repeated lines in two branches | A helper that hides the very difference under review |
| One flat function with the steps in order | A correct class hierarchy that costs three files to read |
| A named local that spells the computation out | A shorter comprehension that is harder to check |

Two limits. Never duplicate anything that has to stay in sync to be correct — the two sides of a
cache layout, a config key read in two places — because a reviewer cannot see a silent
divergence. And follow the shape of the file you are editing: a readable diff looks like its
neighbours, so this never licenses a private style.

When you take the trade deliberately, say so in Scope in one clause, or it reads as an oversight:
"routed through `X` rather than adding a backend class, to keep the change in one file."

## No new env flag per optimization

A measured win replaces the old path; it does not sit beside it behind a switch. Do not add a new variable to `python/sglang/srt/environ.py` for an optimization. One flag per change turns the server launch into a long list of env vars, and an off switch for the faster, verified path only keeps slower code reachable.

| Case | Do |
| --- | --- |
| The new path covers a shape or config | Take it unconditionally there; no flag |
| The new path does not cover a shape or config (larger M, EP, other models, a build failure) | Keep the old code as the fallback, chosen by the shape or config check itself |
| The new path is on by default and can fail at run time (a new collective, a graph-captured op) or changes numerics | Keep the old path reachable through a shape, config or capability check, or say in Scope why none is needed. #52764's k-pool TP split was default-on with no fallback, and the review asked what happens when its all-gather fails |
| An upstream flag already gates this family of kernels | Reuse it; say so in Scope |
| The user asks for a flag | Add it |

Scope then names the conditions that pick the new path, not an env var that restores the old one.

## The 100-word rule

Each section's **prose** is capped at 100 words. Tables and code blocks do not count.

That cap is the format. A reviewer should get three short paragraphs and three tables, not
three pages. When a section runs long the fix is to move detail into a table, not to shave
words evenly off every sentence.

The cap never licenses leaving a change out. Every behaviour change in the diff appears in Summary or its table: list the changed functions from `git diff upstream/main...HEAD` and check each one off. #52764's fused x projection, fused write kernel and topk unroll were in the diff but not in the description, and the review opened with that. If the list does not fit, the PR is too big; split it.

## What each section carries

### Summary

The mechanism, then the change. Most SGLang PRs are performance work, so lead with *why the
current code costs what it costs* — a reviewer who understands the mechanism can predict the
speedup without reading the diff. Symptom-first summaries ("X is slow") waste the budget.

**No performance numbers in Summary.** Latency, throughput, interactivity and kernel times all
live in Test plan; repeating them in Summary makes the reviewer read the same numbers twice and
check that the two copies agree. Summary says what was wrong and what the change does.

Summary may carry **one** table when it explains the mechanism better than prose: which kernel
or path runs before and after, the key or counter that changes, the shape that falls through a
gate. One table only — a second one reads as two competing summaries. Never a table of speedups.

### Scope

Which hardware, model, and code path the change touches, what it is gated on, and —
explicitly — what keeps current behaviour. Reviewers approve narrow changes, so state the
narrowness: other GPUs, other quantization paths, and ungated defaults all deserve a mention
when they are untouched.

Write Scope from the diff, not from intent. Before claiming "CUDA keeps `main`'s path", check the gate on every changed hunk in a file that also runs on CUDA, MI300 or NPU. Reviewers found this claim false six times in #52766 and three times in #52764:

| Looks like a gate | Is not |
| --- | --- |
| `tensor.is_cuda`, `torch.cuda.*` | True on ROCm too |
| A helper in shared code (`overlap_utils`, `schedule_batch`, spec utils, allocators) | Runs on every platform unless gated |
| `_is_hip` for a path validated only on gfx950 | Also reaches MI300 (gfx942). Gate to what was tested: `is_gfx95_supported()` / `_use_aiter_gfx95` |

### Test plan

Name the exact base first, or the numbers mean nothing: the docker image tag and the `main`
commit. Then state which **single variable** separates the two builds.

**Measure on plain `main`.** Do not build the baseline on open PRs, even when you list them: a
reviewer cannot rebuild the stack and cannot tell whether the gain holds on `main`. #51128 was
measured on nine open PRs and HaiShaw asked for a remeasure on `main` or a split. If the gain only
shows with an open PR (sglang or aiter) underneath, wait until that PR merges.

Then the results, as bullet items in this order: **Accuracy first, then Perf**. A speedup means
nothing until the reviewer knows the output did not change. Inside Perf, the **kernel level
comes before the end-to-end level**: the kernel level shows the change landed where the
mechanism predicts, the end-to-end level shows what that buys. Name the benchmark in the
end-to-end item:

```markdown
* Accuracy

  | Check | Result |
  | ... GSM8K, unit tests ... |

* Perf
    * Kernel Level

      | ... kernel or single-forward table ... |

    * E2E: AgentX

      | ... benchmark table ... |
```

Use `E2E: bench_serving` (or the benchmark's name) for fixed-length runs. With only one perf
level, drop its sub-bullet and put the table straight under Perf.

## Evidence must reach the changed path

A reviewer asks of every claim: what can this run not show? Answer that before they do.

| Case | Do |
| --- | --- |
| Each Summary row | Point to a run that executes that path. A row with no run behind it is dropped from Summary or measured |
| Golden accept length (`SGLANG_SIMULATE_ACC_LEN`, AgentX golden AL) | It fixes how many draft tokens are accepted, so it cannot show a change in draft quality. On ROCm it also turns rejection sampling off, so `needs_draft_probs` is false and the sampling paths never run |
| The change alters what the draft proposes (draft quantization, draft head, draft numerics) | Report the real mean accept length, baseline and this PR, and TPOT at real acceptance. A drop from 3.56 to 3.3 can erase a −5% TPOT gain (#52765) |
| The gain exists only in a benchmark-only config (rejection sampling off, simulated acceptance) | Say so in Summary and Scope, or measure the default config (#52766's sharded verify) |
| The path needs a minimum load (≥ TP requests, ≥ N tokens) | State the minimum and show a run above it |
| A new persistent buffer, a weight kept in two copies, or a weight dtype change | Report bytes per rank at the benchmark and default `max_bs`, the KV-cache capacity change (`max_total_num_tokens` in the log), and peak load-time memory for any load-time requant |
| A crash, hang or assertion during any test run | Report it, and root-cause it or reproduce it on the baseline. "This PR does not touch HiCache" is not evidence when the PR changes per-rank work (#52764) |
| A threshold, cap or tile constant (48 rows, `num_warps=1`, 4096 elements) | Say what measurement picked it and on which GPU, or derive it from the shape |

## Tests

Every new kernel, and every new non-trivial path, has a registered test on the suite whose runner has the needed GPU (see `sglang-pr-review` for suites). Non-trivial paths include load-time requant or dequant, a new collective, a gate and its fallback, and buffer plumbing between steps. Test the boundaries: the row threshold, the cap, dtype casts, and graph capture when the path is captured. List the test files in the Accuracy table. #52765 shipped a Triton kernel, an FP8 head and an MXFP4 requant with no test and was asked for all of them.

## Long-context accuracy: run RULER, not only GSM8K

**Required before opening or updating any PR that can change model output** (attention, DSA indexer, k-pool, KV cache, MoE, quant, fused kernels, env defaults) on a long-context model such as GLM-5.x, GLM-5.3-Flash or DeepSeek-V3.2. Do not skip it because GSM8K passed.

GSM8K cannot see a broken sparse indexer. `index_topk=2048` is a token budget (with `index_kpool=4`, 512 pooled groups expanded back to 2048 tokens), so under about 2K tokens of context every token is selected and a wrong indexer score changes nothing. AgentX and other golden-AL runs force the accept length, so they cannot show accuracy either. The double-Hadamard bug (#44417 + #44661) scored 97% on GSM8K, but RULER NIAH at 128K was almost all 0 (11/17); without it the same build scores 100.

Use [NVIDIA RULER](https://github.com/NVIDIA/RULER) (13 synthetic tasks: 8 NIAH, vt, cwe, fwe, qa_1 SQuAD, qa_2 HotpotQA) at 32K and 128K. RULER makes the data and scores it; only the client is ours. The private needle script (`glm53_dcp_radix_needle.py`) is a sanity check only; never put it in a PR, reviewers do not know it.

```bash
# one-time data, inside a container with network (13 tasks x N samples x 32768 and 131072)
bash ~/SGLang-benchmarks/tools/ruler_prep_1117.sh 20 /shared_nfs/jacchang/ruler1117/n20
# one lane per build: launch, send, score; run baseline and this PR at the same time on GPUs 0-3 / 4-7
bash ~/SGLang-benchmarks/tools/ruler_ab_1117.sh 0,1,2,3 30100 <out>/base <baseline tree> /shared_nfs/jacchang/ruler1117/n20
bash ~/SGLang-benchmarks/tools/ruler_ab_1117.sh 4,5,6,7 30200 <out>/pr <PR tree> /shared_nfs/jacchang/ruler1117/n20
```

| Rule | Detail |
| --- | --- |
| Pass bar | NIAH tasks 95–100 at both lengths. A known-good GLM-5.3-Flash build (TP4, fp32 state, ReplaySSM, MTP 6, 20 per task) averages 95.1 at 32K and 94.0 at 128K. NIAH far below 100 is a bug until shown otherwise |
| Compare | Always run the baseline build in the same session with the same args, at once on GPUs 0–3 and 4–7. Accuracy does not depend on the GPU set, so there is no swapped round (that is for perf) |
| Past 262,144 tokens | When the change touches a path that runs only past 262,144 tokens (the DSA score-tile loop that faulted in sgl-amd-mono#97, a kpool or ring wrap, a context-length limit), also run sgl-eval RULER2 at 300K and 640K as `sgl-amd-mono-pr` says: the four NIAH tasks × 20 at both lengths, plus `mv_niah_hard` × 100 at 300K (what each task tests and why not hard only: `sgl-amd-mono-pr`, Tasks row). 32K and 128K never reach that path |
| Server args | `ruler_ab_1117.sh` holds the GLM-5.3-Flash args; copy it and change the args to match the build under test. Never set `SGLANG_DSA_FUSE_HADAMARD_QUANT` |
| Prompt | GLM-5.3-Flash's chat template has no `enable_thinking`. `ruler_pred_1117.py` sends `/generate` with the chat template, then `</think>` and RULER's `answer_prefix` (RULER's own chat-model format), greedy, `tokens_to_generate` from RULER |
| Scoring | RULER's `eval/evaluate.py`, with `PYTHONPATH=/shared_nfs/jacchang/ruler1117/shim` (stands in for NeMo's `read_manifest`) |
| Fresh clone | `scripts/data/synthetic/json/english_words.json` is a git LFS pointer; fetch it from `media.githubusercontent.com` or `cwe` gets 0 samples |
| Time | 20 per task: about 17 min per lane (server 2 min, 32K 160 s, 128K 640 s); 50 per task about 40 min; 100 about 75 min |
| Report | One row per length (13-task average) in the Accuracy table, next to GSM8K |

```markdown
* Accuracy

  | Check | baseline | this PR |
  | --- | --- | --- |
  | GSM8K (1319, thinking) | 97.12% | 97.04% |
  | RULER 32K, 13 tasks × 20, average | 95.1 | 95.4 |
  | RULER 128K, 13 tasks × 20, average | 94.0 | 93.3 |
```

## Rules

- **Never hard-wrap the body.** One line per paragraph, however long. GitHub soft-wraps to the
  reader's width, so inserting your own newlines only fixes the text to a width nobody has and
  makes every later edit rewrap the whole paragraph. This applies to the PR body and to
  comments; the commit message still wraps at 72.
- **Measured numbers, never adjectives.** "163.5 → 136.6 ms", not "significantly faster".
- **One variable.** Both builds share an image, a model, a TP, and the same `main` commit; say
  so. If anything else moved, the table is not evidence.
- **Never write "arm".** Trial jargon for "one side of the comparison"; nobody in the repo uses
  it. Say "baseline" and "this PR", and head the column `Build`, `Variant` or `Case`.
- **Name the thing.** The kernel symbol, the tuning key, the env var — a reviewer greps for it.
- Bold the deltas worth reading. Leaving noise-level rows unbolded is itself information.
- Report **mean TTFT** and **median TPOT**, and sweep concurrency rather than quoting one
  point. **Name the statistic in the table header**, never a bare "TTFT": `bench_serving`
  prints mean, median and P99 for each, and they diverge — one GLM-5.2 run at i8k/conc4 reads
  492.08 mean against 389.20 median TTFT, so an unlabelled column is unreproducible.
- Always include accuracy. A small accuracy move that goes unmentioned reads as hidden.
  On long-context models, accuracy means GSM8K **and** RULER at 32K / 128K (see above), plus
  RULER2 at 300K / 640K when the change touches a path past 262,144 tokens.
- One GSM8K pass with the caveat "single scoring pass each — within what one pass resolves" is
  enough only when the change cannot alter numerics (scheduling, copies, launch counts). When
  it changes numerics (quantization, dequantization, a lower-precision draft, a fused kernel that
  reorders math), run at least three passes on each side and report the spread, plus RULER.
  #52765 reported 97.19% → 96.66% from one pass and was asked for more passes and an ablation.
- Explain a trend when the table shows one — e.g. a per-forward saving grows with concurrency
  because deeper queues wait behind more forwards. One sentence, inside the word budget.
- If the change fixes a regression, link the PR that introduced it.

Numbers come from `~/SGLang-benchmarks/` bench logs and the step3 trace workbooks; see the
`sglang-benchmark` skill for how to produce them.

## Worked example

[#32888](https://github.com/sgl-project/sglang/pull/32888), condensed and rearranged to these rules. A chunked-prefill change: this is the shape a performance PR should take. Its sections run near 50 words, well inside the cap — treat 100 as the ceiling, not the target.

```markdown
## Summary

A prefill batch never reaches `chunked_prefill_size`: `_update_prefill_budget` charges the page-ceiled extend length, and `add_one_req` floors the last truncation back to a page. On gfx95, landing 16 tokens short doubles the MLA absorb bmm — its `EVEN_MN` heuristic is a compile-time `constexpr`, so a misaligned M selects a different compiled binary.

|                        | before       | after        |
| ---------------------- | ------------ | ------------ |
| trace token annotation | `toks=16350` | `toks=16384` |
| MLA absorb bmm M       | 16368        | 16384        |
| `EVEN_MN`              | false        | true         |

`compute_charge` moves the compute budgets in raw tokens while the KV budgets stay page-ceiled.

## Scope

gfx95 (MI355X) chunked prefill, gated on `SGLANG_EXACT_CHUNK_FILL` **and** gfx95. CUDA and other AMD parts keep upstream behaviour on every path. The dLLM path is excluded.

## Test plan

Baseline `rocm/sgl-dev:v0.5.15.post1-rocm720-mi35x-20260714` with SGLang `main` `3f2a9c1e07`; this PR is the only change. GLM-5.2-MXFP4, MI355X TP4, in8192 / out1024.

* Accuracy

  GSM8K 0.933 → 0.927, single scoring pass each — within what one pass resolves.

* Perf
    * Kernel Level

      MLA absorb bmm: 311.2 us (3819 instructions) → **155.8 us** (1562 instructions). Prefill kernel attribution, one forward at in8192 / concurrency 64:

      | Category                  | baseline (ms) | this PR (ms) | Δ          |
      | ------------------------- | ------------- | ------------ | ---------- |
      | dense/linear GEMM         | 173.15        | 107.18       | **−65.97** |
      | sparse-MLA attn           | 177.39        | 179.49       | +2.10      |
      | all-reduce/comm           | 134.31        | 134.79       | +0.48      |
      | MoE moe1 + moe2 + routing | 143.81        | 144.59       | +0.78      |
      | DSA indexer + topk        | 24.91         | 25.15        | +0.24      |
      | rmsnorm/quant/act         | 26.09         | 25.83        | −0.26      |
      | Σ kernel                  | 709.34        | 646.71       | −62.62     |

      Only dense/linear GEMM improves, as expected; the other categories shift within noise.

    * E2E: bench_serving

      | Concurrency | Mean TTFT base | this PR | Δ         | Median TPOT base | this PR | Δ         |
      | ----------- | -------------- | ------- | --------- | ---------------- | ------- | --------- |
      | 4           | 512.25         | 484.58  | **−5.4%** | 13.04            | 13.00   | −0.3%     |
      | 8           | 727.92         | 681.18  | **−6.4%** | 16.41            | 16.23   | −1.1%     |
      | 16          | 999.91         | 930.41  | **−7.0%** | 21.91            | 21.61   | **−1.4%** |
      | 32          | 1558.20        | 1442.90 | **−7.4%** | 31.00            | 30.37   | **−2.0%** |
      | 64          | 2742.82        | 2481.36 | **−9.5%** | 49.83            | 48.39   | **−2.9%** |

      Mean TTFT improves monotonically with concurrency, which is what a shorter prefill should look like: the saving is per prefill forward, so the deeper the queue, the more of them a request waits behind.
```

Note what the kernel level buys: it shows the saving landed *where the mechanism predicted* and nowhere else, before the reader sees the end-to-end gain. A summary that claims a GEMM win and an attribution table that shows attention also moving means the two builds differed in something else.

## Opening the PR

Work in a throwaway worktree off `upstream/main`, never in a tree that has unrelated changes:

```bash
cd ~/PR/sglang
git fetch upstream main
git worktree add -b jacob/<topic> ~/PR/wt-<topic> upstream/main
```

Before pushing, self-review the full branch diff with the `sglang-pr-review` skill and fix every Must fix. Check the size: `git diff --stat upstream/main...HEAD` should show one mechanism and its tests; if it shows more, split it first.

### Cross-model review (automatic, every push)

A second model finds what the author model misses: #60417's private review caught an aiter version with the kernel but no capability query, a missing `SGLANG_USE_AITER` gate, and a byte-identical claim aiter's own docstring contradicts. Do not ask the user to open another session. Before `gh pr create`, and before every push to an open PR, call the Task tool:

| Field | Value |
| --- | --- |
| `subagent_type` | `generalPurpose` |
| `model` | the newest `gpt-*-astra-high` slug in the available subagent models (today `gpt-6.3-astra-high`). If none is listed, tell the user; do not substitute another model |
| `run_in_background` | `false` |
| `description` | `GPT-Astra review <topic>` |

The prompt carries everything, since the subagent sees no chat history: the worktree path, the base (`upstream/main`), the PR number if open, the PR body draft, and these rules:

```text
Read and follow /home/jacchang/.cursor/skills/sglang-pr-review/SKILL.md and review
`git diff upstream/main...HEAD` in <worktree>. Check every claim in the PR body against
the diff and against the aiter source the image ships (~/PR/aiter, upstream/main at the
image date). Review only: do not edit files, commit, push, comment on GitHub, or start
anything on a GPU. Return Must fix / Should fix / Nit, each with file:line, the evidence,
and a suggested fix.
```

Keep it to about five minutes. Ask for one question per finding to check, not a survey of aiter history and tuning tables; add "Stop after about 15 tool calls and return what you have; mark the rest unverified." If it has not answered after 10 minutes, resume it with `interrupt: true` and ask for the review from what it has read (#60417's first run stalled for 12 minutes on one command).

Then fix every Must fix, and fix each Should fix or give the reason not to. Rerun the reviewer on the new diff until it returns no Must fix, at most three rounds; after that, show the user what is still open. Report the reviewer's findings and what changed next to the PR link.

Commit with the identity explicitly, since a fresh worktree inherits no local git config and
`~/.gitconfig` may be unset. Pass it per-command rather than writing config:

```bash
git -c user.name="Jacob0226" -c user.email="jacchang@amd.com" commit -F - <<'EOF'
...
EOF
git push origin jacob/<topic>
gh pr create --repo sgl-project/sglang --draft --base main \
    --head Jacob0226:jacob/<topic> --title "[Perf] [AMD] <scope>: ..." --body "$(cat <<'EOF'
...
EOF
)"
```

The commit message carries the long-form reasoning the 100-word sections cannot.

**The title must pass the required `PR title` check:** `[Type] [AMD] scope: Title`.

- Type is one of `Feat`, `Fix`, `Refactor`, `Perf`, `Doc`, `Test`, `CI`, `Chore`.
- Put exactly one space between the tags and after the colon.
- Use one uppercase hardware tag at most. `[AMD][gfx95]` fails; say gfx950 in the body.
- The scope is a single token of letters, digits and `._/-` (e.g. `GLM-5.3-Flash`, `moe`,
  `attention`), with no spaces before the colon.

**The title is at most 12 words, not counting the leading `[...]` tags.** Count
whitespace-separated tokens, so `GLM-5.3-Flash:` is one word. Keep the component and the
change; drop articles, file and kernel names, and anything the body already says.

| Too long or failing the check | Passes, within 12 words |
| --- | --- |
| `[AMD][gfx95] MXFP4 MoE decode: fold routing and the FP4 quant into the small sort, small-M kernel for GLM-5.3-Flash` (19, no type, two tags) | `[Perf] [AMD] GLM-5.3-Flash: Fold MXFP4 MoE routing and FP4 quant into sort` (11) |

Open as **draft** until CI is green. A maintainer adds the `amd` and `run-ci` labels; CI does
not run on the AMD boxes without them.
