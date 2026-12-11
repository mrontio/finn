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
- One build per spec. Every hypothesis reads that same `Archive`, because a build is hours of synthesis.
- A model directory exports `SPEC` or `SPECS` and its own steps. Nothing registers it: `test_benchmark.discover()` imports every directory holding an `__init__.py`.
- The declaration is per leg, not per step: `lib/result.py` holds the build's artifact table (`SOURCES`, `DEPLOYMENT`) and `ingest` fails by naming the artifact that is missing. Nothing downstream of ingest reconstructs a path; it resolves one out of a manifest. A `GenerateStep` declaring its own artifacts would cover the two steps this suite injects and none of FINN's twenty, which is not a declaration layer.
- Three legs are separate arrows over one archive. Each writes its own manifest fragment and never edits another's; `boardRun` re-packs *beside* its input rather than into it, so the evidence a leg was given is still there, byte for byte, afterwards — which is what makes a second run a second run rather than a different build.
- The card measures and the repo judges. `runBoard` runs on the machine holding the card, after synthesis, with privileges the build does not have, and returns a `BoardResult` and no verdict. Every hypothesis is a claim over one `Archive` and is reached by `evaluate` back here, which is what keeps one set of tolerances over a run even when the archive travelled with an older copy of them.
- A hypothesis that has not got its evidence is withdrawn, not refuted, and the two ways of having none read differently: `missing` reports what no leg *declared* — a card that has not run — while a set that was declared and will not read is reported by the reader that could not read it, naming what went wrong.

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

-- The Archive
-- One directory per spec, written by three legs that never edit each other's
-- work. Resolution is the union of the manifest fragments: a key in no
-- fragment, an entry declared Failed, a declared file that is absent and two
-- fragments claiming one artifact are four different failures, not one.
newtype Archive   = Archive   FilePath
newtype ZipOnDisk = ZipOnDisk FilePath  -- the transport encoding of one
type RelPath      = FilePath            -- from the archive root, always

data Kind     = Facts | Report | EstimateNetworkPerformance | ... -- see lib/archive.py
data Artifact = Artifact Kind [String] -- Kind plus what distinguishes it
type Manifest = Map Artifact (Stage RelPath)

openArchive   :: FilePath -> IO Archive          -- every manifest.<leg>.json in it
writeManifest :: FilePath -> Leg -> Manifest -> IO FilePath
resolve       :: Archive -> Artifact -> Stage FilePath

--- What is neither estimate nor measurement
data Facts = Facts
             { name, board    :: String
             , clockPeriodNs  :: Double
             , targetFps      :: Int
             , batch          :: Int
             , externalMemory :: Bool      -- read off the graph, not off synthesis
             , buildId        :: String
             , suiteCommit    :: Maybe String }
cycleBudget :: Facts -> Double             -- derived, never stored

--- The four bodies of evidence, and which hypothesis is a claim over which
data ResultSet = Analytic | Simulation | Hardware | Board
contents :: ResultSet -> [Artifact]
requires :: Hypothesis -> [ResultSet]
present  :: Archive -> Set ResultSet
missing  :: Hypothesis -> Archive -> [ResultSet]

--- Readers: one result set each, or the reason it is not one
facts      :: Archive -> Stage Facts
analytic   :: Archive -> Stage AnalyticResult
simulation :: Archive -> Stage SimulationResult
hardware   :: Archive -> Stage HardwareResult
board      :: Archive -> Stage BoardResult
report     :: Archive -> Stage FilePath    -- the whole of what a plotter is owed

-- Artifact Specification

--- Artifact payloads
newtype StitchedIPDir  = StitchedIPDir  FilePath
newtype BitfilePath    = BitfilePath    FilePath
newtype ShellBitstream = ShellBitstream FilePath
newtype HwHandoff      = HwHandoff      FilePath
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
  | DeploymentHandoff
  | DeploymentRuntime
  | DeploymentConfig
  | DeploymentReference
data Manifest = Map Artifact FilePath

--- Artifact readers
estimateNetworkPerformance :: Manifest -> Stage Cycles
estimateLayerResources     :: Manifest -> Stage Utilisation
rtlsimPerformance          :: Manifest -> Stage Cycles
postSynthResources         :: Manifest -> Stage Utilisation
oocSynthAndTiming          :: Manifest -> Stage (AchievedClock, WorstNegativeSlack)
verificationOutput         :: VerificationStep -> FrameIndex -> Manifest -> Stage Tensor
referenceOutput            :: Manifest -> Stage Tensor
stitchedIP                 :: Manifest -> Stage StitchedIPDir
bitfile                    :: Manifest -> Stage BitfilePath
deployment                 :: Manifest -> Stage Deployment

-- Board Specification
-- Four cards, two shapes. The V80's compiled bindings are configured by an
-- xfer config; a PYNQ driver reads the overlay out of the handoff beside the
-- shell bitstream -- a PDI on the VCK190, a .bit on the KV260 and on the
-- AUP-ZU3 -- and runs on the card's own APU, so there is no bus to name.
data DeploymentContents =
    V80Contents  ShellBitstream RuntimeDir XferConfig ReferenceDir
  | PynqContents ShellBitstream HwHandoff  RuntimeDir ReferenceDir
data Deployment = Deployment Board DeploymentContents
data HostConfig = V80Host PciBus QueueMax | PynqHost
data BatchSize = Int
data BoardBackend = BoardBackend
                    { boardName    :: String
                    , shellBuild   :: StitchedIPDir -> IO Manifest
                    , executeShell :: Deployment -> HostConfig -> BatchSize -> IO BoardResult
                    }
backendFor :: String -> Maybe BoardBackend

-- Output Specification
data Stage a = Produced a | Failed Reason

--- Result atoms
data Utilisation = Utilisation (Maybe LUT) (Maybe FF) (Maybe BRAM) (Maybe URAM) (Maybe DSP)
data Cycles = Cycles CycleCount LatencyCycles SteadyStateCycles
data Outputs = Outputs [Tensor]
data Resource = LUT | FF | BRAM | URAM | RAM | DSP
ramKiB :: Utilisation -> Maybe Double
used   :: Utilisation -> Resource -> Maybe Double

--- Result types
data AnalyticResult   = AnalyticResult Cycles Utilisation Outputs
data SimulationResult = SimulationResult Cycles Outputs
-- What synthesis produced, and only that: `externalMemory` is a Fact, read off
-- the graph long before Vivado ran, and a fact carried on a result set is one
-- that disappears when the set fails to read.
data HardwareResult   = HardwareResult Utilisation AchievedClock WorstNegativeSlack
data BoardResult      = BoardResult Cycles Outputs

-- Tests (Hypotheses)
-- One union, not two. The split was a split between two machines holding
-- different evidence; the archive is what both legs write into, so a
-- hypothesis says which result sets it is a claim over (`requires`) rather
-- than which machine it belongs to.
data Hypothesis
    = FpsTarget                     -- the budget is cycleBudget of the Facts
    | AnalyticPredictsThroughput
    | AnalyticPredictsLatency
    | AnalyticPredictsUtilisation Resource
    | SimulationSemanticConservation
    | SimulationPredictsBoard
    | BoardSemanticConservation
hypotheses :: [Hypothesis]          -- all nine, so a report can be silent about none
name       :: Hypothesis -> String  -- what report.json keys on
-- The numbers compared, for the report. A record and not a sentence: the
-- report is parsed as well as read, and `reference` is the yardstick `within`
-- divides by, so which side is which is a field and not a convention.
data Evidence = Evidence
                { phrasing  :: String          -- names the sentence, not the format
                , measured  :: Maybe Double
                , reference :: Maybe Double
                , unit      :: String
                , tolerance :: Maybe Double
                , note      :: String }
render           :: Evidence -> String
maxRelativeDrift :: Outputs -> Outputs -> Maybe Double
data Outcome = Agreed Evidence | Refuted Evidence
data Verdict h = Verdict h (Stage Outcome)

-- Arrows
--- The build leg: one FINN build, read into the archive the other two legs
--- write into. A path and not a record, because the evidence has to outlive
--- the process that asked for it.
benchmark    :: BenchmarkSpec -> FilePath -> Force -> IO Archive
ingest       :: BenchmarkSpec -> BuildDir -> FilePath -> ReturnCode -> IO Archive
discover     :: IO [BenchmarkSpec]                -- every model directory's spec
sources      :: Map Artifact RelPath              -- where FINN leaves each thing
deployment   :: Board -> Map Artifact RelPath     -- what each shell build owes

--- Judging: one evaluator over one archive, so there is one set of tolerances
--- and no hypothesis is unreachable for want of the machine that holds its
--- evidence. `judge` is that over all nine, written down.
evaluate     :: Hypothesis -> Archive -> Stage Outcome
verdicts     :: Archive -> [Verdict Hypothesis]
judge        :: Archive -> IO FilePath            -- writes and declares report.json
--- Which archive the judge was pointed at: a directory is judged where it is,
--- and a `<name>_run.zip` is merged onto the `<name>/` beside it. Only the
--- card's fragment and the `board/` it declares cross, and `buildId` is
--- compared before a byte of either is trusted.
archiveFor   :: FilePath -> FilePath -> IO Archive

--- The zip: a zip is the transport encoding of an archive directory and
--- nothing more. What the card runs is staged *into* the directory first, so
--- the two hold the same thing; a subtree `pack` leaves out has its manifest
--- entries rewritten to Failed inside the zip, and never on the disk it was
--- read from.
stageHarness :: Archive -> Board -> IO [RelPath]
pack         :: Archive -> FilePath -> [RelPath] -> IO ZipOnDisk
unpack       :: ZipOnDisk -> FilePath -> IO Archive

--- The board leg. The card measures and does not judge. `boardRun` never
--- mutates its input: it unpacks, measures, declares what it measured in a
--- fragment of its own, and packs everything but `deployment/` beside it. A
--- zip whose deployment has already been pruned is refused by that
--- declaration, before anything is written.
boardRun     :: ZipOnDisk -> HostConfig -> Maybe BatchSize -> IO ZipOnDisk
runBoard     :: Archive -> HostConfig -> BatchSize -> Maybe BoardBackend -> IO BoardResult
```

### Where the Python deviates, and why

- `GenerateStep` does not return a `Manifest`. FINN's driver does `model =
  step(model, cfg)` and discards anything else, and the five report JSONs come
  from FINN's own steps rather than the two this suite injects. The declaration
  happens once, at `ingest`, against `SOURCES` and `DEPLOYMENT`.
- `Deployment` is one directory plus the name, board and clock period, not the
  five paths. The layout inside it is fixed and `_deployment` checks it, so
  there is nothing a caller can get wrong by passing the pieces apart.
- `BoardBackend` is a module named lazily (`BACKENDS = {"V80":
  "boards.v80.execute", "VCK190": "boards.vck190.execute", "KV260_SOM":
  "boards.kv260.execute", "AUP-ZU3_8GB": "boards.aup_zu3.execute"}`), not a record of
  functions. A record would have to be constructed at import time, and
  `shellBuild` imports FINN — which the card does not have. `backendFor`
  returns the module path; `boardName` is its key. `shellBuild` is likewise not
  a field: it is the two or three `Step`s a spec injects after
  `Phase.GENERATE_OUTPUTS`, because the shell is built inside FINN's own
  pipeline and not after it. `boards/shell.py` is the build-side twin of
  `BACKENDS` — `SHELLS` maps board to the module holding those steps
  (`boards/{aup_zu3,kv260,vck190,v80}/build.py`) and `shell_steps` reads them
  out of it, lazily and in order. Two tables and not one because they are read
  on different machines: the card has no FINN and cannot import a build step.
  A spec names `shell_steps(device.board)` and never a board's steps directly,
  so re-targeting a spec moves its shell with it.
- `DeploymentContents` is a per-board map from artifact to path
  (`lib/result.py: DEPLOYMENT`) checked against the one directory, not a sum
  type that is constructed. `host_for` reads the board out of
  `facts.json` and picks the `HostConfig` constructor, so the operator does
  not have to.
- `StepInjection` is not quite all of what runs. The harness appends two steps
  of its own to whatever a spec asked for (`lib/steps.py`): `REFERENCE` before
  `Phase.CONVERT_TO_HARDWARE`, which writes the expected output the verify steps
  compare against, and `MEMORY_PROBE` after `step_assign_ddr_weight_offsets`,
  which records whether the design reaches off-chip. Both are facts about the
  build the hypotheses need and neither is a deviation a spec may state, so they
  are merged in at `_make_cfg` rather than being offered as knobs.
- `runBoard` takes the *extracted* archive, not the zip. The board runtime is
  a C extension and `zipimport` will not load one out of an archive, so
  `__main__.py` unpacks before it calls. Its `backend` argument is the seam a
  machine with no card drives it through, and the real path takes it too: a
  card is not a mode, it is the default argument.
