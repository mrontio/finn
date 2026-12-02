<!--
Copyright Advanced Micro Devices, Inc.
SPDX-License-Identifier: BSD-3-Clause
-->

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

The FINN benchmark suite builds a set of reference models (the former `finn-examples`) end to end and asserts a fixed set of hypotheses about the numbers that come back. A model directory contributes a `BenchmarkSpec` and nothing else. See `README.md` for the layout, how to run the suite, the anatomy of a spec and the hypotheses it asserts.

## Working Style

- Tidy work: be concise in language and code. No dead code, no abandoned debug additions.

## Invariants

- `Config` is closed. A model that will not meet its hypotheses gets a different `target_fps` or a `StepInjection` — never a new per-model build knob. `lib/config.py` owns the output products, verification steps and batch size for every model alike, so what the suite measures is FINN's own defaults and not a configuration tuned until it passed.
- Deviations from the default pipeline are stated as a `StepInjection`, not as a hand-written `steps` list. FINN silently ignores an injection keyed on a name that never runs; `lib/steps.py` rejects those before the build starts, and it only sees what went through it.
- One build per spec. Every hypothesis reads that same `BenchmarkResult`, because a build is hours of synthesis.
- A model directory exports `SPEC` or `SPECS` and its own steps. Nothing registers it: `test_benchmark.discover()` imports every directory holding an `__init__.py`.

## Type Specification

This benchmark was designed with Haskell types to ensure we handle all cases.
It is imperative to comply with this type signature, humans use this to
understand exactly what happens in the benchmark syntactically.
If you need to update the data movement, make sure to update this section
accordingly.

``` haskell
-- Input Specification
data BenchmarkSpec = (Name, Onnx, Config, StepInjection)

--- Configuration
data Name = String
data Onnx = ModelWrapper
data TargetFPS = Int
data Device = String ClockPeriod
data MLOSetting =
  NoMLO
  | MLO Hierarchy Range
data VerificationInput = Numpy Tensor      -- the input frames, a constant
data Config = (TargetFPS, Device, MLOSetting, VerificationInput)

--- Step injection
data Phase =
  PrepareModel
  | OptimizeModel
  | ConvertToHardware
  | OptimizeHardware
  | BuildHardware
  | GenerateOutputs
data Step = Step String ((ModelWrapper, DataflowBuildConfig) -> ModelWrapper)
data Anchor = AtPhase Phase | AtStep Step
data StepInjection = StepInjection
                     { before  :: Map Anchor [Step]
                     , instead :: Map Anchor [Step]
                     , after   :: Map Anchor [Step]
                     }


-- Output Specification
data Stage a = Produced a | Failed Reason
data BenchmarkResult = (Stage AnalyticResult, Stage SimulationResult, Stage HardwareResult)

--- Result atoms
data Utilisation = Utilisation (Maybe LUT) (Maybe FF) (Maybe BRAM) (Maybe URAM) (Maybe DSP)
data Cycles = Cycles CycleCount LatencyCycles SteadyStateCycles
data Outputs = Outputs [Tensor]
data BoardRun = BoardRun Cycles Outputs

--- Result types
data AnalyticResult = AnalyticResult Cycles Utilisation Outputs
data SimulationResult = SimulationResult Cycles Outputs
data HardwareResult = HardwareResult Utilisation AchievedClock (Maybe BoardRun)

benchmark :: BenchmarkSpec -> IO BenchmarkResult
```
