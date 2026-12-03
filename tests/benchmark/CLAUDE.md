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
- A step that writes something declares it. `GenerateStep` returns a `Manifest` and `lib/steps.py` checks the declared artifacts exist before the build moves on, so a missing report fails at the step that owed it rather than hours later in `lib/result.py`. Nothing downstream reconstructs a path by globbing a directory.
- The build and the board are separate arrows. `benchmark` ends at a `Deployment`; `executeShell` runs on the machine holding the card, after synthesis, with privileges the build does not have. `HardwareResult` carries `Maybe BoardRun` because the first can succeed without the second.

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
data VerificationInput = Numpy Tensor
data Config = (TargetFPS, Device, MLOSetting, VerificationInput)

--- Step injection
data Phase =
  PrepareModel
  | OptimizeModel
  | ConvertToHardware
  | OptimizeHardware
  | BuildHardware
  | GenerateOutputs
data StepOutput =
  TransformStep ModelWrapper
  | GenerateStep (IO (ModelWrapper, Manifest))
data Step = Step String ((ModelWrapper, DataflowBuildConfig) -> StepOutput)
data Anchor = AtPhase Phase | AtStep Step
data StepInjection = StepInjection
                     { before  :: Map Anchor [Step]
                     , instead :: Map Anchor [Step]
                     , after   :: Map Anchor [Step]
                     }

-- Artifact Specification

--- Artifact payloads
newtype StitchedIPDir  = StitchedIPDir  FilePath
newtype BitfilePath    = BitfilePath    FilePath
newtype ShellBitstream = ShellBitstream FilePath
newtype RuntimeDir     = RuntimeDir     FilePath
newtype XferConfig     = XferConfig     FilePath
newtype ReferenceDir   = ReferenceDir   FilePath
data VerificationStep = Cppsim | Rtlsim
data FrameIndex = Int

--- Artifacts
data Artifact =
  EstimateNetworkPerformance
  | EstimateLayerResources
  | RtlsimPerformance
  | PostSynthResources
  | OocSynthAndTiming
  | VerificationOutput VerificationStep FrameIndex
  | ReferenceOutput
  | StitchedIP
  | Bitfile
  | DeploymentBitstream
  | DeploymentRuntime
  | DeploymentConfig
  | DeploymentReference
data Manifest = Map Artifact FilePath

--- Artifact readers
estimateNetworkPerformance :: Manifest -> Stage Cycles
estimateLayerResources     :: Manifest -> Stage Utilisation
rtlsimPerformance          :: Manifest -> Stage Cycles
postSynthResources         :: Manifest -> Stage Utilisation
oocSynthAndTiming          :: Manifest -> Stage AchievedClock
verificationOutput         :: VerificationStep -> FrameIndex -> Manifest -> Stage Tensor
referenceOutput            :: Manifest -> Stage Tensor
stitchedIP                 :: Manifest -> Stage StitchedIPDir
bitfile                    :: Manifest -> Stage BitfilePath
deployment                 :: Manifest -> Stage Deployment

-- Board Specification
data Deployment = Deployment ShellBitstream RuntimeDir XferConfig ReferenceDir
data HostConfig = HostConfig PciBus QueueMax
data BatchSize = Int
data BoardBackend = BoardBackend
                    { boardName    :: String
                    , shellBuild   :: StitchedIPDir -> IO Manifest
                    , executeShell :: Deployment -> HostConfig -> BatchSize -> IO BoardRun
                    }

backendFor :: String -> Maybe BoardBackend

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
