<!--
Copyright Advanced Micro Devices, Inc.
SPDX-License-Identifier: BSD-3-Clause
-->

# FINN benchmark suite

End-to-end build benchmarks for a set of reference models (the former
`finn-examples`). Each model directory contributes a `BenchmarkSpec` and nothing
else; the suite builds it once into an **archive** -- one directory holding
every number that build produced -- and asserts a fixed set of hypotheses over
it. The archive travels: to the card as a zip, back as a zip, and is judged
once, wherever both halves are.

These are **slow, hardware-toolchain tests** (they invoke Vivado/Vitis), marked
`slow`, `vivado`, and `finn_examples`. They are not part of the per-PR or nightly
`full` CI matrix; they run on their own `benchmark` cadence.

The whole interface — input, output and result atoms — is stated as Haskell
types in `CLAUDE.md`, in about forty lines. Read that first.


## Usage

``` bash
# On Build machine. Produces archives/<model>/<sha>/<model>.zip
python bench.py build <model> --archives archives

# On FPGA Board. Produces <model>_run.zip beside its input
python <model>.zip --pci-bus e2 # PCI Bus of V80, ignored if PYNQ

# To plot
python plot_hypotheses.py history/ --model <model> --out plots/
```

## Layout

```
tests/benchmark/
  CLAUDE.md                # the interface as types, and the invariants around it
  bench.py                 # the two legs with a repository: build, and judge
  benchmark.py             # benchmark(spec, archives) -> the archive's path
  test_benchmark.py        # the hypotheses, asserted once per discovered spec
  lib/
    config.py              # what a spec may ask for, and what the driver owns
    steps.py               # the pipeline as data, and where a spec deviates
    result.py              # the build's one boundary: a finished build, ingested
    archive.py             # the archive: artifacts, manifests, facts, result sets
    pack.py                # a zip is the transport encoding of a directory
    report.py              # the result atoms and the verdicts -- no FINN, no build dir
    judge.py               # evaluate(hypothesis, archive), and all nine of them
    board.py               # which card, and how the machine holding it is told
    board_main.py          # the board leg, staged into the archive as __main__.py
    util.py                # the helpers a model directory reaches for
  boards/<board>/          # a board whose shell flow is its own
    execute.py             # runs the bitstream on the card; imported there, not here
    build.py               # the shell build steps a spec for this board injects
    shell/                 # the shell sources the build steps compile
  models/                  # ONNX models (fetched by download_models.sh)
  <model>/
    __init__.py            # SPEC (one network) or SPECS (a family)
    custom_steps_*.py      # that model's build steps, if it has any
```

`lib/report.py`, `lib/archive.py`, `lib/pack.py`, `lib/board.py`,
`lib/board_main.py` and `boards/<board>/execute.py` are copied into the archive
and run on a machine that has no FINN. Nothing in them may import it.
`lib/result.py`, `lib/config.py` and `lib/steps.py` do, and never travel.

## Running

```bash
# every hypothesis about every model
pytest -m finn_examples

# a single model (the id is the spec's name)
pytest tests/benchmark/test_benchmark.py -k cnv_1w1a_gtsrb

# just the harness's own tests, which need no toolchain
pytest tests/benchmark/test_benchmark.py -k "not finn_examples" -m "not slow"

# keep the archives: without this they die with the pytest session
pytest -m finn_examples --archives ./archives      # or $BENCH_ARCHIVES
```

`FINN_ROOT` must point at the repo; models are fetched by
`models/download_models.sh`. Run the suite with `--dist=loadgroup` under xdist:
every hypothesis about a model is grouped onto the worker that built it, so the
build happens once.

## Anatomy of a spec

A model directory exports a `BenchmarkSpec`: a name, a thunk that loads the
ONNX, a `Config`, and — only if the model needs one — a `StepInjection`.

```python
SPEC = BenchmarkSpec(
    name="cnv_1w1a_gtsrb",
    onnx=lambda: ModelWrapper(suite_dir("models", "cnv_1w1a_gtsrb.onnx")),
    config=Config(
        target_fps=1000,
        device=Device(board="AUP-ZU3_8GB", clock_period_ns=10.0),
        mlo=None,
        verification=uniform_frames((3, 32, 32), DataType["UINT8"], seed=0),
    ),
    injection=StepInjection(
        before={STOCK["step_qonnx_to_finn"]: (ADD_PREPROC, ADD_POSTPROC)},
    ),
)
```

A directory holding a family of networks — the BNN-PYNQ topologies, a model
built for two boards — exports `SPECS`, a list, instead. Both are discovered
automatically; nothing has to be registered.

### Config

`Config` is deliberately short, and it is the whole of what a model may ask for:

| Field | What it says |
|-------|--------------|
| `target_fps` | the throughput the build is folded to reach, and the first hypothesis |
| `device` | board and clock period; the fpga part, vitis platform and shell flow are resolved from the board |
| `mlo` | `None`, or an `MLO(hierarchy, node_range)` loop-body marker |
| `verification` | the `N_INPUTS` input frames, a constant of the directory |

Everything else — output products, verification steps, batch size, FIFO sizing,
threshold handling — is owned by `lib/config.py` rather than per model, so what
the suite measures is FINN's own defaults and not a configuration tuned per
model until it passed. There is no folding config and no specialize-layers
config: `target_fps` is what drives the parallelisation.

The expected output is **not** declared. The harness takes it itself, by running
the graph on `verification` just before the dataflow partition is cut — the last
point at which the model is still a whole network that executes in Python, and
the first at which every step the spec asked for has been applied.

### StepInjection

Deviations from the default pipeline are stated as data: `before`, `instead` and
`after`, each a map from an anchor to a tuple of steps. An anchor is a `Phase` or
a stock `Step` (`STOCK["step_tidy_up"]`), and an empty tuple in `instead` drops
the step entirely.

```python
StepInjection(instead={Phase.OPTIMIZE_MODEL: (STREAMLINE,)})   # custom streamline
StepInjection(after={STOCK["step_tidy_up"]: (PRE_STREAMLINE,)})
StepInjection(instead={STOCK["step_qonnx_to_finn"]: ()})       # already FINN dialect
```

FINN silently ignores an injection keyed on a name that never runs, so
`lib/steps.py` rejects anything unsound before the build starts: an unknown
anchor, a step inside a phase that branches on the model, or an injection around
a step some other deviation has removed.

## The hypotheses

One test each, over the shared archive, so a model that misses one still
reports a verdict on all the others. The right-hand column is the evidence each
claim needs: a hypothesis whose result sets are not all in the archive is
**withdrawn**, never refuted.

| Test | Claim | Needs |
|------|-------|-------|
| `test_fps_target` | the simulated design reaches `target_fps` — a floor, with no slack | analytic, simulation, board |
| `test_analytic_throughput_correspondence` | the estimate's cycles per frame are the simulation's within 10 % | analytic, simulation, board |
| `test_analytic_latency_correspondence` | the estimate's fill cycles are the simulation's within 10 % | analytic, simulation, board |
| `test_utilisation_correspondence[lut/ram/dsp]` | the estimate predicts the synthesised accelerator within 10 % | analytic, hardware |
| `test_semantic_conservation` | cppsim and rtlsim agree elementwise within 10 %, frame for frame | analytic, simulation |
| `test_simulation_predicts_board` | rtlsim's cycles per frame predict the card's within 5 % | simulation, board |
| `test_board_semantic_conservation` | the card computes what rtlsim computed, frame for frame, exactly | simulation, board |

`ram` is BRAM and URAM as the one quantity they are two ways of spending,
converted to KiB (`lib/report.ram_kib`): a design that puts on URAM what another
puts on BRAM has not used a different amount of memory. FF is not claimed —
`node_res_estimation` has no model for it.

All nine are `evaluate(hypothesis, archive)` in `lib/judge.py`, with a pytest
adapter around it, so one set of tolerances decides a run however it was
started. pytest and `report.json` differ in exactly one way: an archive the
card has not visited **skips** the five board hypotheses, because a build host
going red over a leg that has not happened reports a failure the numbers never
alleged, while the record has to *state* the absence rather than omit it.

## The three legs

```bash
python bench.py build bert_l1_int8 --archives A   # -> A/bert_l1_int8/ + A/bert_l1_int8.zip
python bert_l1_int8.zip --pci-bus e2              # on the card -> bert_l1_int8_run.zip
python bench.py judge A/bert_l1_int8_run.zip      # -> report.json inside the archive
```

Three machines, one archive. Each leg writes a manifest fragment of its own and
never edits another's, and resolution is the union of them: a key in no
fragment, an entry declared `Failed`, a declared file that is absent and two
fragments claiming one artifact are four different failures, not one. A missing
artifact is *declared* `Failed`, never omitted — "nobody owed this" and "this
was owed and did not appear" must not read the same.

```
A/bert_l1_int8/
  facts.json             # what is neither estimate nor measurement: board, clock,
                         # target_fps, batch, external_memory, build_id
  manifest.build.json    # written by ingest, read-only thereafter
  manifest.board.json    # written by the card
  manifest.judge.json    # written by the judge
  analytic/              # cycles.json  utilisation.json  cppsim_outputs.npz
  simulation/            # cycles.json  outputs.npz
  hardware/              # utilisation.json, with fmax and worst negative slack
  board/                 # cycles.json  outputs.npz  run.json      -- the card's leg
  evidence/              # FINN's own report JSONs and verification frames, verbatim
  deployment/            # bitstream, runtime, reference frames    -- outbound only
  lib/ boards/<board>/ __main__.py        # FINN-free, so the card can run it
  report.json            # the judge's leg
A/bert_l1_int8.zip       # the archive, zipped, beside it
```

A zip is the transport encoding of that directory and nothing more: what the
card runs is staged *into* the directory first, so the two hold the same thing.

### The card

Copy `<name>.zip` to the machine holding the card and run it. It unpacks itself
— the runtime is a C extension and `zipimport` will not load one from an
archive — programs the card, pushes the reference frames through it, and packs
everything **except** `deployment/` into `<name>_run.zip` *beside* its input.
The input is opened read-only: a leg that wrote back into what it was given
would leave no way to tell a second run from a different build.

The card measures and does not judge. It prints the cycles it got and the file
it wrote, and its exit status says only whether the measurement happened; a
card that raised still declares its three artifacts `Failed` with the driver's
own words, so the judge withdraws the board hypotheses rather than never
hearing of them. Running a `_run.zip` is refused by name, out of the pruned
deployment's own declaration, rather than by a `FileNotFoundError` on a
bitstream.

`SimulationPredictsBoard` is withdrawn where the design reaches off-chip. The
precondition is read off the build, not declared: a harness step after
`step_assign_ddr_weight_offsets` writes `report/external_memory.json`, naming
any layer whose `mem_mode` or `FINNLoop.mem_type` puts its weights off-chip,
and it rides to the card in `facts.json`. rtlsim drives those interfaces from a
model of memory with no contention, refresh or other master, so there is
nothing to predict. Semantic conservation is not withdrawn with it: where the
weights were read from has no bearing on what the card computed.

Raising the QDMA queue count needs root, so the package checks and names
`deployment/util/setup_queues.sh <bus>` rather than attempting it.

### The judge

`python bench.py judge` takes a directory, a zip or a `<name>_run.zip`. A run
zip is merged onto the `<name>/` beside it — only the card's fragment and the
`board/` it declares cross, and `build_id` is compared before a byte of either
is trusted. The judge imports **this** repository's `lib`, never the travelled
copy, and never puts an archive root on `sys.path`: one set of tolerances
decides a run even when the archive came back from a card that was handed an
older one.

`report.json` holds all nine verdicts whatever the archive holds, each with the
numbers that decided it as well as the sentence. Exit 1 on any refutation;
`--strict` on any withdrawal too. It is reached like any other artifact —
`lib.archive.report(archive)` — so whatever parses it next needs no knowledge
of the layout.

### A worked archive

`python sample.py [DEST]` writes one complete archive — all four result sets,
both manifest fragments, `report.json` — for an imaginary model, without a
toolchain and without a card:

```
<DEST>/sample_model/          the archive after all three legs
<DEST>/sample_model.zip       what went to the card
<DEST>/sample_model_run.zip   what came back, deployment/ pruned and declared
```

The FINN build directory it starts from is fabricated and the card is a stub,
but every byte after that is written by the functions the real legs use, so the
sample cannot drift from the schema: change `Kind` or `Facts` and it writes the
new shape or stops working. The numbers are coherent rather than arbitrary —
`analytic/cycles.json` says what the evidence beside it implies, because the
real parser is what put it there — and every hypothesis is agreed except the
one about flip-flops, which is withdrawn, because a sample where everything
agreed would not show what a withdrawal looks like.

## Adding a model

1. Put the ONNX under `models/` and wire its fetch into `download_models.sh`.
2. Add `<model>/__init__.py` exporting `SPEC` (or `SPECS`).
3. If the model needs build steps of its own, put them beside it and name them
   in a `StepInjection`.

There is nothing else to register: `benchmark.discover()` imports every
directory that has an `__init__.py` and collects whatever specs it exports, and
both pytest and `bench.py build` read that one list.
