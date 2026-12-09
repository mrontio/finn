<!--
Copyright Advanced Micro Devices, Inc.
SPDX-License-Identifier: BSD-3-Clause
-->

# FINN benchmark suite

End-to-end build benchmarks for a set of reference models (the former
`finn-examples`). Each model directory contributes a `BenchmarkSpec` and nothing
else; the suite builds it once and asserts a fixed set of hypotheses about the
numbers that come back.

These are **slow, hardware-toolchain tests** (they invoke Vivado/Vitis), marked
`slow`, `vivado`, and `finn_examples`. They are not part of the per-PR or nightly
`full` CI matrix; they run on their own `benchmark` cadence.

The whole interface — input, output and result atoms — is stated as Haskell
types in `CLAUDE.md`, in about forty lines. Read that first.

## Layout

```
tests/benchmark/
  CLAUDE.md                # the interface as types, and the invariants around it
  benchmark.py             # benchmark(spec) -> BenchmarkResult, and evaluate()
  test_benchmark.py        # the hypotheses, asserted once per discovered spec
  lib/
    config.py              # what a spec may ask for, and what the driver owns
    steps.py               # the pipeline as data, and where a spec deviates
    result.py              # what a finished build is worth, read back off disk
    report.py              # the result atoms and the verdicts -- no FINN, no build dir
    board.py               # the zip: what the build sends, what the card does with it
    board_main.py          # the package's __main__.py, staged into the archive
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

`lib/report.py`, `lib/board.py` and `boards/<board>/execute.py` are copied into
the board package and run on a machine that has no FINN. Nothing in them may
import it.

## Running

```bash
# every hypothesis about every model
pytest -m finn_examples

# a single model (the id is the spec's name)
pytest tests/benchmark/test_benchmark.py -k cnv_1w1a_gtsrb

# just the harness's own tests, which need no toolchain
pytest tests/benchmark/test_benchmark.py -k "not finn_examples" -m "not slow"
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

One test each, over the shared build, so a model that misses one still reports a
verdict on all the others:

| Test | Claim |
|------|-------|
| `test_fps_target` | the simulated design reaches `target_fps` — a floor, with no slack |
| `test_analytic_throughput_correspondence` | the estimate's cycles per frame are the simulation's within 10 % |
| `test_analytic_latency_correspondence` | the estimate's fill cycles are the simulation's within 10 % |
| `test_utilisation_correspondence[lut/ram/dsp]` | the estimate predicts the synthesised accelerator within 10 % |
| `test_semantic_conservation` | cppsim and rtlsim agree elementwise within 10 %, frame for frame |
| `test_board_package` | the build shipped a package the card can run (skipped where the board has no backend) |

`ram` is BRAM and URAM as the one quantity they are two ways of spending,
converted to KiB (`lib/report.ram_kib`): a design that puts on URAM what another
puts on BRAM has not used a different amount of memory. FF is not claimed —
`node_res_estimation` has no model for it.

The first five are `evaluate(hypothesis, result)` with a pytest adapter around
it; the comparison, the tolerance and the evidence string live in
`benchmark.py` and `lib/report.py`, so the package asserts the board's two by
the same rules.

## The board package

A build for a board with a backend of its own (`lib/board.py: BACKENDS`) ends at
a zip, beside the deployment directory under `FINN_BUILD_DIR`:

```
bert_l1_int8_v80.zip
  __main__.py               # python bert_l1_int8_v80.zip --pci-bus e2
  lib/, boards/v80/          # the harness, FINN-free
  results/                   # the analytic, simulation and hardware results
  deployment/                # bitstream, runtime, xfer config, reference frames
```

Copy it to the machine holding the card and run it. It extracts itself — the
runtime is a C extension and `zipimport` will not load one from an archive —
programs the card, pushes the reference frames through it and asserts the two
board hypotheses against the bundled results:

| Hypothesis | Claim |
|------------|-------|
| `SimulationPredictsBoard` | *if the design has no external memory access*, rtlsim predicts the measured cycles per frame within 5 % |
| `BoardSemanticConservation` | the card computes what rtlsim computed, frame for frame |

The precondition is read off the build, not declared: a harness step after
`step_assign_ddr_weight_offsets` writes `report/external_memory.json`, naming any
layer whose `mem_mode` or `FINNLoop.mem_type` puts its weights off-chip, and that
rides to the card in `HardwareResult.external_memory`. Where it holds, the
throughput hypothesis is *withdrawn* rather than refuted — rtlsim drives those
interfaces from a model of memory with no contention, refresh or other master,
so there is nothing to predict. Semantic conservation is not withdrawn with it:
where the weights were read from has no bearing on what the card computed.

Verdicts are printed, written to `board_report.json`, and summed into the exit
status — a withdrawn one counts as neither agreed nor refuted and leaves the
status at zero. Nothing comes back to the build: the two machines are separate arrows,
and the report is the board's own output.

Raising the QDMA queue count needs root, so the package checks and names
`deployment/util/setup_queues.sh <bus>` rather than attempting it.

## Adding a model

1. Put the ONNX under `models/` and wire its fetch into `download_models.sh`.
2. Add `<model>/__init__.py` exporting `SPEC` (or `SPECS`).
3. If the model needs build steps of its own, put them beside it and name them
   in a `StepInjection`.

There is nothing else to register: `test_benchmark.discover()` imports every
directory that has an `__init__.py` and collects whatever specs it exports.

## Aggregation

`benchmark_helpers.py` folds a set of build directories' `report/*.json` into one
timestamped JSON + CSV for over-time comparison, and runs standalone:

```bash
python benchmark_helpers.py [model:board:]BUILD_DIR ...
```

It is a leftover of the retired per-model `test_build_<model>.py` flow, along
with the `bench_recorder` fixture in `conftest.py` and the `fifo_sizing` marker
in `setup.cfg`; none of them has a caller in the suite any more.
