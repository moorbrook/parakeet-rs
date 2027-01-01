---- MODULE WorkerIpcLifecycle ----
EXTENDS Naturals

\* Models src/coreml_worker.rs (WorkerProcess / WorkerState) + Worker.swift framed IPC:
\* - Phases: AwaitingReady -> Ready -> ShuttingDown | Terminated, plus Respawn after Terminated.
\* - WorkerProcess establishes ownership BEFORE set_nonblocking so PipeSetupErr reaps immediately.
\* - Mandatory decode fields (text, decode_seconds) are validated INSIDE transaction; any
\*   framing error, missing mandatory field, ok:false response, timeout, I/O error, or
\*   cancellation transitions immediately to Terminated with child killed, pipes closed, reaped.
\* - RequestShutdown closes pipes and kills child without blocking; DropReap reaps it.

MaxRespawns == 2

VARIABLES
  phase,
  childAlive,
  pipesOpen,
  reaped,
  desynced,
  respawns,
  lastIoPhase

vars == <<phase, childAlive, pipesOpen, reaped, desynced, respawns, lastIoPhase>>

Init ==
  /\ phase = "AwaitingReady"
  /\ childAlive = TRUE
  /\ pipesOpen = TRUE
  /\ reaped = FALSE
  /\ desynced = FALSE
  /\ respawns = 0
  /\ lastIoPhase = "none"

\* Fallible pipe setup (fcntl O_NONBLOCK) fails after WorkerProcess construction:
\* Drop kills & reaps the child immediately.
PipeSetupErr ==
  /\ phase = "AwaitingReady"
  /\ phase' = "Terminated"
  /\ childAlive' = FALSE
  /\ pipesOpen' = FALSE
  /\ reaped' = TRUE
  /\ UNCHANGED <<desynced, respawns, lastIoPhase>>

ReadyOk ==
  /\ phase = "AwaitingReady"
  /\ phase' = "Ready"
  /\ childAlive' \in (IF childAlive THEN BOOLEAN ELSE {FALSE})
  /\ lastIoPhase' = "AwaitingReady"
  /\ UNCHANGED <<pipesOpen, reaped, desynced, respawns>>

ReadyErr ==
  /\ phase = "AwaitingReady"
  /\ phase' = "Terminated"
  /\ childAlive' = FALSE
  /\ pipesOpen' = FALSE
  /\ reaped' = TRUE
  /\ lastIoPhase' = "AwaitingReady"
  /\ UNCHANGED <<desynced, respawns>>

VocabOk ==
  /\ phase = "Ready"
  /\ ~desynced
  /\ lastIoPhase' = "Ready"
  /\ UNCHANGED <<phase, childAlive, pipesOpen, reaped, desynced, respawns>>

DecodeOk ==
  /\ phase = "Ready"
  /\ ~desynced
  /\ lastIoPhase' = "Ready"
  /\ UNCHANGED <<phase, childAlive, pipesOpen, reaped, desynced, respawns>>

\* Framing error, ok:false, or missing mandatory text/decode_seconds inside transaction.
TransactionProtocolErr ==
  /\ phase = "Ready"
  /\ phase' = "Terminated"
  /\ childAlive' = FALSE
  /\ pipesOpen' = FALSE
  /\ reaped' = TRUE
  /\ desynced' = TRUE
  /\ lastIoPhase' = "Ready"
  /\ UNCHANGED respawns

\* Pipe I/O error, request deadline timeout, or cooperative cancel_flag interruption.
TransactionTimeoutOrIoErr ==
  /\ phase = "Ready"
  /\ phase' = "Terminated"
  /\ childAlive' = FALSE
  /\ pipesOpen' = FALSE
  /\ reaped' = TRUE
  /\ lastIoPhase' = "Ready"
  /\ UNCHANGED <<desynced, respawns>>

RequestShutdown ==
  /\ phase \in {"AwaitingReady", "Ready"}
  /\ phase' = "ShuttingDown"
  /\ childAlive' \in (IF childAlive THEN BOOLEAN ELSE {FALSE})
  /\ pipesOpen' = FALSE
  /\ UNCHANGED <<reaped, desynced, respawns, lastIoPhase>>

\* Kernel child exit observed asynchronously before DropReap (waitid WNOWAIT).
ChildExitAsync ==
  /\ phase \in {"AwaitingReady", "Ready", "ShuttingDown"}
  /\ childAlive
  /\ childAlive' = FALSE
  /\ UNCHANGED <<phase, pipesOpen, reaped, desynced, respawns, lastIoPhase>>

DropReap ==
  /\ phase \in {"AwaitingReady", "Ready", "ShuttingDown"}
  /\ phase' = "Terminated"
  /\ childAlive' = FALSE
  /\ pipesOpen' = FALSE
  /\ reaped' = TRUE
  /\ UNCHANGED <<desynced, respawns, lastIoPhase>>

Respawn ==
  /\ phase = "Terminated"
  /\ respawns < MaxRespawns
  /\ phase' = "AwaitingReady"
  /\ childAlive' = TRUE
  /\ pipesOpen' = TRUE
  /\ reaped' = FALSE
  /\ desynced' = FALSE
  /\ respawns' = respawns + 1
  /\ UNCHANGED lastIoPhase

Done ==
  /\ phase = "Terminated"
  /\ reaped
  /\ ~childAlive
  /\ ~pipesOpen
  /\ UNCHANGED vars

Next ==
  \/ PipeSetupErr
  \/ ReadyOk
  \/ ReadyErr
  \/ VocabOk
  \/ DecodeOk
  \/ TransactionProtocolErr
  \/ TransactionTimeoutOrIoErr
  \/ RequestShutdown
  \/ ChildExitAsync
  \/ DropReap
  \/ Respawn
  \/ Done

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ phase \in {"AwaitingReady", "Ready", "ShuttingDown", "Terminated"}
  /\ childAlive \in BOOLEAN
  /\ pipesOpen \in BOOLEAN
  /\ reaped \in BOOLEAN
  /\ desynced \in BOOLEAN
  /\ respawns \in 0..MaxRespawns
  /\ lastIoPhase \in {"none", "AwaitingReady", "Ready", "ShuttingDown", "Terminated"}

LiveMeansOpenPipes ==
  (phase \in {"AwaitingReady", "Ready"}) <=> (pipesOpen /\ ~reaped)

ShuttingDownClosesPipes ==
  phase = "ShuttingDown" => (~pipesOpen /\ ~reaped)

TerminatedIsReaped ==
  phase = "Terminated" => (~childAlive /\ ~pipesOpen /\ reaped)

DesyncedNeverStaysReady ==
  desynced => phase = "Terminated"

IoOnlyWhenLive ==
  lastIoPhase \in {"none", "AwaitingReady", "Ready"}
====
