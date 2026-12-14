# RFC 0004 — Measuring the tool: recall, labels, baselines, impact, VRAM accuracy

**Status:** Draft
**Created:** 2026-12-02
**Affects:** `tests/recall/` (new), `tests/corpus/` (labels), `tests/baselines/` (new),
`tests/calibration/` (multi-GPU matrix). No change to the shipped package.

---

## 1. Problem

We can say one thing about this tool with evidence: on 13 pinned training repositories, most
of what it reports is real. Spike [0002](../spikes/0002-scanning-real-training-repos.md)
found 22 rule bugs that way, and `tests/corpus/scan.py` keeps the numbers honest from one
release to the next.

There are five things we cannot say:

1. **How many real bugs it catches.** The corpus scan cannot tell us. A removed finding could
   be a fixed false positive or a lost true positive, and `scan.py` prints that warning on
   every run.
2. **What its precision actually is.** Every finding has been read, but the verdicts were
   never recorded. They live in commit messages and in one person's memory. Nobody else can
   check them, and nothing tells us whether a second reader would agree.
3. **Whether it beats the obvious alternative.** In 2026 the obvious alternative is to paste
   the file into a language model and ask. If that does as well, the analysis is not paying
   for itself.
4. **Whether the bugs matter.** "Retains the graph" is a mechanism, not a cost. We have
   measured cost for TG001 (RFC 0003 §2), and for nothing else.
5. **How accurate the VRAM estimate is beyond one GPU.** `CUDA_CONTEXT_BYTES` is measured on
   T4s only (#21). Three more calibration questions need a GPU (#22–24).

This RFC defines the five measurements and what would make each one credible. The bar is an
evaluation that a sceptical reviewer, one who did not write the rules, would accept.

## 2. The one constraint that runs through all five

**The person who wrote the rules is the worst possible judge of them.** Spike 0002 learned
this the hard way: fixtures written by the rule's author agree with the rule by construction.
So every measurement below separates *choosing the cases* from *running the tool*, and makes
any judgement a second person can repeat.

In practice:

- **Choose cases without looking at the tool's output.** A benchmark built from "bugs the
  tool finds" measures nothing.
- **Hold cases out.** Any set of cases we use to improve a rule is a development set. The
  number we report comes from a set nobody tuned against.
- **Write the instructions down before labelling**, so the labels can be audited.
- **Script everything**, the way `scan.py` is. If a number cannot be regenerated with one
  command, it does not go in a report.

## 3. Recall: a benchmark of real bug fixes

### What a case is

A **case** is a commit in a public repository that fixes a bug in one of our rule classes. It
records:

| field | meaning |
|---|---|
| `repo`, `fix_sha`, `parent_sha` | where the bug was and where it was fixed, pinned |
| `path` | the file the fix touches |
| `rule` | which rule's class the bug belongs to, assigned by a person reading the diff |
| `hunks` | the line ranges the fix changed, on the parent's side |
| `note` | one sentence on what the bug was |
| `labeller` | who confirmed it |
| `split` | `dev` or `test` (see below) |

Cases store **pointers, not code**. The evaluator fetches each file at its pinned SHA, so we
never redistribute someone else's source. Each fetched file's hash is recorded, so silent
changes are detectable (a force-push, or a deleted repository).

### How cases are found

There are four stages, and the tool runs in none of them:

1. **Search.** GitHub commit search, with message queries for each rule class (`no_grad`,
   `zero_grad`, `set_epoch`, `BCEWithLogits`, `manual_seed`, ...). A probe on 2026-12-02 found
   2,690 commits for `"torch.no_grad" fix memory` and 9,989 for `"zero_grad" fix`, so supply
   is not the problem; noise is. The same probe hit GitHub's secondary rate limit after three
   searches in a row, so the miner paces itself and resumes from a cache.
2. **Diff signature.** Keep a commit only if a Python file's diff *adds* the shape of the fix
   for that rule: an added `torch.no_grad()` or `inference_mode()`, an added `zero_grad()`, an
   added `.item()` or `.detach()` on an accumulated value, an added `set_epoch(`, and so on.
   These signatures describe the **fix**, not the rule's detection logic, which is what keeps
   the selection independent of the tool.
3. **Human confirmation.** A triage command shows the message and the diff, and records one of
   `confirm <rule>`, `reject`, or `out-of-scope` (a real bug that no rule covers). It never
   shows what the tool says.
4. **Split.** `test` if the first byte of `sha256(fix_sha)` is below 179 (about 70%),
   otherwise `dev`. The split is fixed by the SHA before anyone looks at the case, so nobody
   can choose which cases land in the test set.

### Existing datasets: what is out there (surveyed 2026-12-14)

None of the published datasets is a ready-made recall benchmark for these rules. One is a
ready-made **comparison**.

| dataset | what it is | use here |
|---|---|---|
| **PySiAssist** (SANER 2024, "Investigating and Detecting Silent Bugs in PyTorch Programs") | 365 silent-bug posts from the PyTorch forum, with root causes; 14 bug patterns; a static checker; and a **test set of 144 buggy and 70 correct snippets** with the checker's and ChatGPT's per-snippet results | **A head-to-head comparison.** Five of its patterns overlap ours: model evaluation ↔ TG002/TG011, optimizer and loss ↔ TG003, computational graph ↔ TG001, random ↔ TG008, loss and activation ↔ TG005/TG006. That is about 66 positives. It also brings a published LLM baseline. |
| **TrainCheck** (OSDI 2025) | 20 reproduced silent training errors, plus an empirical study of 88; a runtime checker based on training invariants | **Related work, and a few cases.** It is the runtime counterpart to this tool. A small number of its cases, such as a missing `zero_grad`, may fit our classes. |
| **gDefects4DL** (2022) | 64 reproducible bugs from TensorFlow/Keras and PyTorch projects | Check the PyTorch subset for our classes. Small. |
| **Defects4ML** (Morovati et al., 2023) | 100 bugs, TensorFlow/Keras only | Not usable: no PyTorch. |
| **Humbatova et al.** (ICSE 2020) | A taxonomy built from 1,059 GitHub artefacts, with a Zenodo package | Taxonomy for the coverage analysis (out-of-scope categories). Mostly TensorFlow/Keras. |
| **Denchmark** (2021) | 4,577 bug reports, not reproduced | Not usable as cases. |

"Real faults in deep learning fault benchmarks: how real are they?" (arXiv 2412.16336) found
that many faults in published benchmarks are not real, or not reproducible. That is why
every case here, whatever its source, goes through the same human confirmation.

**PySiAssist comes with conditions.**

- **No licence.** Its repository declares none, so it is all rights reserved. We may read it
  and evaluate against it, citing it, but we **do not redistribute its snippets**. Ask the
  authors before publishing any per-snippet results.
- **Pattern ≠ class.** Its patterns are not our classes. Pattern 2, for example, also flags
  `no_grad` *without* `eval()`, which is a different bug. Each positive needs a person to
  map it to one of our classes, or to none, using the same guidelines. No snippet's pattern
  is taken as our label.
- **Held out from the start.** We do not run this tool on any of its snippets until that
  mapping is done, and no rule changes in response to its results. Its test set is a test
  set for us too.
- **Snippets, not files.** They are forum excerpts. Some will not parse, and some lack the
  context a file-level analysis needs. Report those, rather than dropping them.

### Scoring

For each case the evaluator analyses both versions of the file, at the file's original path
so path-based behaviour such as the test-suite exemption still applies:

- **Hit:** the rule fires on the parent inside the bug's region, meaning the function that
  encloses one of the hunks, or within 5 lines of a hunk at module level.
- **Fix-silenced:** the same rule does *not* fire in the corresponding region of the fixed
  version. A hit that keeps firing after the fix is reported separately. Either the fix was
  partial, or the rule's notion of the bug is wrong.

We report recall per rule and overall, with Wilson 95% intervals, and the fix-silenced rate.
Every table is reported twice: over all confirmed cases, and excluding files in test suites.
TG002 exempts test suites by design, so counting those cases only as misses would penalise a
deliberate decision, and dropping them would look like cherry-picking. Two numbers state the
choice openly. The evaluator decides what counts as a test suite by file path, with the same
definition as the rule's exemption. It is written out separately in the evaluator rather than
imported, so the rule's own code never scores itself.
Results on `dev` are for working on the rules. The reported number is `test`, run with an
explicit flag, and how often it was run is recorded. If test results are looked at and a rule
is then changed, the next test number gets a footnote. We do not quietly re-run until it
looks better.

### A second labeller for confirmations

`triage.py --second` gives a second person a fixed sample (default 50) of candidates the
first labeller has judged: half confirmed, half not, chosen by hash rather than by anyone. The
first verdict and note are hidden, and the first labeller is refused. `--agreement` reports
Cohen's κ, three-way and as confirm vs. not, and lists the disagreements. The second labeller
needs no mining cache, because their diffs come from GitHub directly.

### Coverage

The `out-of-scope` verdicts from stage 3 are themselves a result: **which real training bugs
does no rule cover?** We report them by category. Turned around, they are the backlog for new
rules.

### Size and effort

The target is **≥ 200 confirmed cases**, with ≥ 15 for every rule that has any, and the ones
that have none listed as such. If one in three candidates survives confirmation at 2–3
minutes each, that is about 600 reviews, or 20–30 hours of reading. This is the expensive part,
and it is meant to be.

## 4. Precision: recorded labels

- **Guidelines first.** [`tests/LABELLING.md`](../../tests/LABELLING.md) (draft 0.1, written 2026-12-14), one section per rule: what counts as a
  true positive, a false positive, and *deliberate*. Deliberate is right about the code, but
  the author meant it, as in pipeline-parallel graph retention. TG004 needs the most care. It
  accounts for a large share of the findings, and whether a DataLoader "stalls the GPU"
  depends on context.
- **Labels file.** `tests/corpus/labels.json`, keyed like the baseline, holding a verdict, a
  reason and the labeller for every finding. `scan.py` fails if a finding in the baseline has
  no label, so labels cannot fall behind rule changes.
- **Agreement.** A second person labels a random, stratified sample (≥ 100 findings) without
  seeing the first person's labels. Report Cohen's κ for each rule. Where κ is low, the
  guidelines are what needs fixing; overruling the second person does not.
- **Reported:** precision per rule, with *deliberate* reported separately rather than folded
  into either side.

## 5. Baselines

Every baseline runs on the same inputs: the recall benchmark's `test` split and the labelled
corpus findings.

| baseline | why |
|---|---|
| **Language models**, 2–3 of them, at least one with open weights | The alternative a user actually has. Pin model versions, use temperature 0, publish the prompts, and give the model the same rule descriptions the tool prints. Report cost and wall-clock time as well as precision and recall. |
| **Prior ML linters** | Find out which run on PyTorch at all. Several target Keras/TensorFlow, which is itself worth reporting. |
| **Generic linters** (pylint, ruff) | A floor. Brief. |
| **This tool without provenance analysis** | An ablation. Does the data-flow work earn its precision, or would name matching do? |

The LLM baseline needs one design decision: **whole file, or the function around a finding?**
Whole file is the fair comparison, because the tool sees the whole file. Function-scoped is
cheaper and makes the model's job easier. Run whole-file as the headline comparison, and
function-scoped only if cost forces it, labelled as such.

## 6. Impact

For each confirmed true positive in a class whose cost we can measure, reproduce the bug
with a minimal script, then run it with and without the fix.

| rule | measure |
|---|---|
| TG001, TG002 | peak memory (already the method of RFC 0003 §2) |
| TG004, TG007, TG013 | throughput, steps per second |
| TG003, TG005, TG006, TG011, TG014 | final loss or accuracy after a fixed budget, over several seeds |
| TG008, TG012 | run-to-run variance and data-order correctness |

Separately: send upstream fixes for the clear-cut cases, one at a time and only with a
reproduction, then report how many were accepted. Maintainers' time is not ours to spend on
borderline findings.

## 7. VRAM accuracy across GPUs

- **One command** runs the whole test matrix on whatever GPU it finds and writes one results
  file. `measure_cuda_context.py` and its siblings already do this one at a time.
- **GPUs:** T4 (done), plus an L4 or A10G, an A100 and an H100. That's three architectures
  beyond Turing.
- **Models:** 10–15, covering CNNs, encoders and decoder LLMs from 0.1B to 7B parameters.
- **Settings:** training and inference, mixed precision, gradient checkpointing and LoRA, at
  several batch sizes and sequence lengths.
- **Baselines:**
  - a DNNMem-style analytic model (Gao et al., FSE 2020)
  - Hugging Face's `accelerate estimate-memory`
  - "four times the parameter memory"
- **Reported:**
  - mean absolute percentage error
  - **how often each method under-estimates**, since that is the failure that lets an OOM
    through
  - how wide the error interval the tool prints is, against how often it actually contains
    the measurement
- **Budget:** tens of GPU-hours on rented hardware. This closes #21–24.

## 8. Order

| weeks | work | blocks |
|---|---|---|
| 1–3 | §4 guidelines and labels; §3 miner and triage tool | nothing |
| 1–6 | §3 triage to ≥ 200 cases | the miner |
| 4–8 | §5 baselines | §3 test split frozen |
| 4–12 | §7 GPU matrix, in parallel | budget |
| 6–10 | §6 impact | §4 labels (which TPs exist) |

Sections 3–5 stand on their own as an evaluation. Sections 6–7 extend it.

## 9. Threats to validity, stated now

- **Search bias.** Commit-message search finds bugs whose authors *described* them. Silent
  fixes are missed, so recall is measured on bugs that someone noticed and named.
- **Diff signatures can still leak the tool's view.** A signature such as "added `no_grad`" is
  close to the rule's own trigger. That is unavoidable for recall *of this bug class*. It
  says nothing about bugs in the same class fixed differently, for example by moving code.
  We report this limit rather than claim generality.
- **One labeller writes the guidelines.** κ measures whether two people agree; it does not
  prove the guidelines are right.
- **LLM baselines drift.** A pinned version can still be retired. Record outputs, not just
  prompts.

## 10. Open questions

*Decided 2026-12-04:* test-suite fixes are triaged like any other, and every result is reported
both with and without them (§3, Scoring). That beat marking them out of scope at triage, which
would have added a judgement call to every one.

- Who is the second labeller, for §4 and for a sample of §3's confirmations?
- Which LLMs, and what spend cap for the baseline runs?
- What GPU budget, and on which provider, for §7?
- Do we archive fetched source for reproducibility, given that cases store pointers so as not
  to redistribute code? That would mean archiving only repositories whose licences permit it.
