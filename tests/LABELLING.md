# Labelling guidelines

**Version 0.1 (draft), 2026-12-14.** Both labellers revise this together *before* any
labelling counts, and the version is recorded with every label. If a guideline changes
afterwards, labels made under the old version are re-checked for the rules it touched.

These guidelines serve two jobs in [RFC 0004](../design/rfcs/0004-measuring-the-tool.md):

- **Recall triage** (§3): is a mined *commit* a real fix for a bug of one rule's class?
  Done with [`recall/triage.py`](recall/triage.py).
- **Precision labels** (§4): is a *finding* the tool reported on the corpus a real defect?

## The principle: judge the code, not the tool

Each rule's **bug class** below is defined by what goes wrong when the code runs, not by
what the rule happens to detect. The rule may be narrower than its class, which costs it
recall. It may also flag things outside the class, which costs it precision. Neither one
redefines the class.

TG005 shows why this matters. The rule used to report `log_softmax` before
`CrossEntropyLoss` as a bug, but `log_softmax` gives the same result when applied twice, so
that loss is exactly correct. Under these guidelines such a finding is a **false positive**,
whatever the rule says.

So, while labelling:

- **Don't run torch-preflight** on the code, and don't look up what it reported.
- **Don't ask an LLM** whether a particular case is a bug. Asking what an API does in
  general is fine.
- **When the diff isn't enough, read the whole file.** Commit links open on GitHub.

---

## Part A: triaging commits (recall)

The question: ***before this commit, did this code have a bug of this class, and does this
commit remove it?***

| verdict | when |
|---|---|
| `c` | Yes, for the suggested rule's class. |
| `c TGxxx` | Yes, but the bug belongs to a different rule's class. |
| `o` | A real training or inference bug that **no rule's class covers**. Note what it is. |
| `r` | Anything else. |

**Reject (`r`) when:**

- **The guarded code is new.** It arrived in the same commit as the fix, so nothing was ever
  defective. This is the most common reason.
- **The "before" was a stub** (`raise NotImplementedError`, `pass`, a TODO), or the file is
  being created.
- **It's a refactor, rename, move or reformat** that leaves behaviour the same, including
  swapping one correct form for another, such as `no_grad` → `inference_mode`.
- **The change goes the other way.** For example, `num_workers` lowered to fix a crash.
- **You can't tell after about 3 minutes.** Note it as `unclear`. Don't skip it: skipping
  hard cases leaves only the easy ones and inflates recall.

**Confirm (`c`) when:**

- **The bug existed in committed code**, even if it was introduced recently.
- **The commit also does unrelated things.** It's still a fix if it removes at least one
  instance of the bug.
- **It's a partial fix.** Confirm if this commit removes at least one instance.
- **It's in a test file.** Judge it like any other; the evaluator reports test suites
  separately.

**Notes.** One line, written whenever you hesitated, and always for `o`. Say *why*, not
*what*: "forward already existed at L40, now wrapped" beats "added no_grad".

## Part B: labelling corpus findings (precision)

The question: ***is what the finding says true, and is it a defect?***

| label | when |
|---|---|
| `tp` | The finding is accurate, and the code is defective as described. |
| `fp` | The finding is wrong. The described situation does not occur, or the code is correct. |
| `deliberate` | Accurate, but the author evidently meant it, and changing it would be wrong or pointless. Pipeline-parallel graph retention is the classic case. |
| `unclear` | Cannot be decided from the repository. Say why. |

For `deliberate`, cite the evidence: a comment, an API contract, or code that depends on
the behaviour. "They probably meant it" is not evidence. Report `deliberate` separately in
the results; never fold it into `tp` or `fp`.

**Severity is not the question.** A `note` is `tp` if what it observes is accurate, even
though notes describe tuning rather than defects.

---

## Bug classes, rule by rule

Each rule below gives **Class** (the bug, defined by its effect), **Confirm / TP** (what
counts) and **Reject / FP** (what doesn't), plus **Deliberate** where it applies.

### TG001: a stored tensor keeps its autograd graph alive

**Class.** A tensor that carries an autograd graph is kept beyond the step that produced it
(appended to a list, accumulated with `+=`, stored in a dict or attribute), when later code
only needs its *value*. Memory grows every iteration: VRAM if nothing has backwarded
through it, host memory for the graph nodes if something has.

- **Confirm / TP:**
  - `.item()`, `.detach()` or `float(...)` added to a value that was being accumulated or
    stored across iterations.
- **Reject / FP:**
  - `.item()` added to a value that was already a Python number or a tensor without a graph.
  - `.detach()` added to *change how gradients flow*: target networks, stop-gradient,
    teacher outputs. That is a correctness fix in a different class; use `o` with the note
    "stop-gradient semantics".
- **Deliberate:**
  - The stored tensors are backwarded later: microbatch losses in pipeline parallelism,
    chunked losses summed into the training loss.

### TG002: evaluation or inference runs with autograd on

**Class.** A model's forward pass runs with autograd enabled in code whose outputs are
never differentiated: validation, testing, inference or serving. Every activation is kept
for a backward that never comes, which raises peak memory and slows the pass.

- **Confirm / TP:**
  - `torch.no_grad()` or `inference_mode()` added around, or as a decorator on, a forward
    pass that already existed in evaluation or inference code.
- **Reject / FP:**
  - The guard is added together with the code it guards (new code).
  - The guard was swapped for another.
  - The newly guarded region contains no model forward at all, only preprocessing or
    metrics.
  - The code differentiates the outputs (saliency, attribution, adversarial examples,
    `autograd.grad`). That isn't evaluation.
- **Not this class (`o`):**
  - `no_grad` added around a *frozen* submodule's forward during **training**, such as a
    feature extractor. That's a related bug, but this rule is about evaluation and
    inference. Note "frozen submodule forward under autograd during training". If it was a
    real defect, it is a candidate for a new rule.
  - If wrapping it changes *what trains*, because the submodule wasn't meant to be frozen,
    it's a behaviour change, not a memory fix: `r`.

### TG003: gradients are never reset between steps

**Class.** A loop runs `.backward()` and `optimizer.step()` with nothing resetting gradients,
so every step trains on the running sum of all previous gradients.

- **Confirm / TP:**
  - `zero_grad()` added inside, or moved into, an existing training loop that lacked any
    reset.
- **Reject / FP:**
  - New loops.
  - `zero_grad()` moved between equivalent positions: before `backward()` and after
    `step()` are both fine.
  - Gradients are reset another way: `p.grad = None`, a framework that resets them, or a
    reset elsewhere in the loop.
- **Deliberate:**
  - Gradient accumulation, where the reset is conditional on the step count.

### TG004: a CUDA DataLoader is set up to stall the GPU (a note)

**Class.** A `DataLoader` feeding a CUDA training or inference path runs with
`num_workers=0`, so loading blocks compute, or without `pin_memory`, so host-to-device
copies cannot overlap. The code works; this is tuning.

- **Confirm / TP:**
  - The loader feeds a CUDA path, and the setting is as the finding says.
  - For a commit: `num_workers` raised from 0, or `pin_memory=True` added, on an existing
    loader, to fix slowness.
- **Reject / FP:**
  - No CUDA path.
  - The value is set somewhere the tool can't see (`**loader_kwargs`, a config file).
  - For a commit: a new loader, a change between two non-zero worker counts, or workers
    *lowered* to fix a crash.
- **Deliberate:**
  - Tutorials or notebooks keeping `num_workers=0` for portability, especially Windows
    spawn, when a comment or the context says so.
  - Debugging code.

### TG005: softmax applied before a loss that applies it again

**Class.** `softmax` outputs (probabilities) are passed to `CrossEntropyLoss` /
`F.cross_entropy`, which applies `log_softmax` itself. Or plain `softmax` outputs are passed
to `NLLLoss`, which expects `log_softmax` output. Either way the loss and gradients are
wrong, and training is slow or plateaus.

- **Confirm / TP:**
  - `softmax` removed before `CrossEntropyLoss`.
  - `CrossEntropyLoss` swapped for `NLLLoss` with `log_softmax`.
  - `softmax` changed to `log_softmax` before `NLLLoss`.
- **Reject / FP:**
  - **`log_softmax` before `CrossEntropyLoss`.** Applying `log_softmax` twice changes
    nothing, so the loss and gradients are exactly correct. (The rule flagged this until it was fixed.)
  - `softmax` used only for predictions or metrics, off the loss path.
  - Attention softmax.

### TG006: the wrong activation for binary cross-entropy

**Class.** `sigmoid` outputs passed to `BCEWithLogitsLoss`, which applies sigmoid itself, so
the effective output is squashed twice. Or raw logits passed to `BCELoss`, which expects
probabilities.

- **Confirm / TP:**
  - A sigmoid removed before `BCEWithLogitsLoss`.
  - A sigmoid added before `BCELoss` that was receiving logits.
- **Reject / FP:**
  - **`sigmoid` + `BCELoss` replaced by `BCEWithLogitsLoss`.** That pairing was already
    correct; the change is for numerical stability. It's an improvement, not a fix for this
    class. The miner catches many of these, so expect plenty of `r` here.
  - Sigmoid used only for predictions.

### TG007: a GPU sync inside an inner loop (corpus only)

**Class.** Something that forces a CPU–GPU synchronisation (`.item()`, `.cpu()`,
`.numpy()`) inside a loop nested within the training step, so the GPU stalls once per
element. Or `torch.cuda.synchronize()` every step.

- **TP:** a per-element or per-sample sync in the hot path.
- **FP:**
  - Once per step, for logging.
  - Outside the training step.
  - Not on CUDA.
- **Deliberate:** benchmarking or profiling code that synchronises in order to time things.

### TG008: randomness is not fully seeded

**Class.** The script relies on random number generators and seeds only some of them. For
example, torch is seeded while NumPy and `random` are used unseeded, so runs differ despite
an evident intent to be reproducible. That is the `warning`. Separately, the script seeds
nothing at all (the `note`).

- **Confirm / TP:**
  - The partly seeded case: an unseeded generator that is actually *used*, while others are
    seeded.
  - The unseeded case: no seeding anywhere in the code the run executes.
  - For a commit: seeding added for a generator the existing code used.
- **Reject / FP:**
  - Seeding happens elsewhere where you can see it: an imported `seed_everything`, or a
    launcher in the repository.
  - The "unseeded" generator is never used.
  - For a commit: a new script, or only the seed *value* changed.
- **Deliberate:** run-to-run variance is intended, for example ensembles or a
  `--seed none` option.

### TG010: projected out-of-memory (not labelled here)

This is evaluated by measurement (RFC §7), not by labelling. Skip it.

### TG011: stuck in eval mode after validation

**Class.** Inside an epoch loop, `model.eval()` is called for validation and nothing restores
`model.train()`. From the second epoch on, the model trains with dropout off and batch-norm
frozen.

- **Confirm / TP:** `model.train()` added at the top of the epoch loop, or after validation,
  in a loop that already alternated training and validation.
- **Reject / FP:**
  - New loops.
  - The `evaluate()` helper restores train mode itself.
  - `train()` is already called elsewhere in each epoch.
- **Deliberate:** freezing a submodule, for example a backbone's batch-norm in `eval()` for
  small-batch fine-tuning. The receiver is a submodule, not the whole model.

### TG012: DDP training without a DistributedSampler

**Class.** Under DistributedDataParallel, a training `DataLoader` has no
`DistributedSampler`, so every rank trains on the full dataset in the same order. N GPUs
then do the work of one.

- **Confirm / TP:** a `DistributedSampler` added to an existing training loader that runs
  under DDP.
- **Reject / FP:**
  - Not actually run under DDP.
  - Lightning, Accelerate or the HF `Trainer` already injects a sampler.
  - New loaders.
  - An evaluation loader: duplicated evaluation wastes work but gives the right number.
- **Not this class (`o`):** a **missing `sampler.set_epoch(epoch)`**. That is a different
  bug (the shuffle order never changes between epochs), and TG012 does not detect it. The
  miner's TG012 filter matches `set_epoch`, so expect these. Note "missing set_epoch".

### TG013: an unchanging transfer repeated every iteration (corpus only)

**Class.** Data that does not change between iterations is copied host-to-device every
iteration: a mask that lives outside the loop, a tensor literal built inside it, or
`model.to(device)` inside the loop.

- **TP:** the transferred data really is loop-invariant and stays on the host.
- **FP:**
  - The batch transfer itself.
  - `x = x.to(device)` reassigning the same name, which copies only the first time.

### TG014: gradient accumulation without scaling the loss

**Class.** Several micro-batch backward passes accumulate into one optimizer step without
dividing the loss by the accumulation count. The gradient is N times too large, which is
the same as an N× learning rate.

- **Confirm / TP:** a division by the accumulation steps added to an existing accumulation
  loop.
- **Reject / FP:**
  - The framework scales already (Accelerate, the HF `Trainer`, Lightning, DeepSpeed).
  - `reduction="sum"` used deliberately, with the learning rate set for it.
  - New loops.

---

## Open points for the two labellers to settle

- **TG004 and notes in general.** Is "accurate observation" the right bar for `tp` on a
  note, or should it also have to *matter* in context?
- **TG008, unseeded.** How far to look for a launcher that seeds: same repo only?
- **Bugs introduced and fixed within one pull request.** Confirm, as Part A says, or reject
  as never released?
- **Leftover `unclear` cases.** Should they be resolved together after both passes, or left
  as `unclear` in the results?
