---- MODULE WorkerIpcLifecycle ----
EXTENDS Naturals

\* Models src/coreml_worker.rs (WorkerProcess / WorkerState) + Worker.swift framed IPC:
\* - Phases: AwaitingReady -> Ready -> ShuttingDown | Terminated, plus Respawn after Terminated.
\* - No PRKV/PRKT/VAD request before Ready, and no I/O once ShuttingDown or Terminated.
\* - Any transaction I/O error, timeout, or protocol `ok: false` response (framing desync)
\*   transitions immediately to Terminated with child killed, pipes closed, and process reaped.
\* - RequestShutdown closes pipes and kills the child without blocking; DropReap reaps it.

MaxRespawns == 2

VARIABLES
  phase,
  childAlive,
  pipesOpen,
  reaped,
  desynced,
  respawns,
  ioWhileDeadBug

vars == <<phase, childAlive, pipesOpen, reaped, desynced, respawns, ioWhileDeadBug>>

Init ==
  /\ phase = "AwaitingReady"
  /\ childAlive = TRUE
  /\ pipesOpen = TRUE
  /\ reaped = FALSE
  /\ desynced = FALSE
  /\ respawns = 0
  /\ ioWhileDeadBug = FALSE

ReadyOk ==
  /\ phase = "AwaitingReady"
  /\ phase' = "Ready"
  /\ UNCHANGED <<childAlive, pipesOpen, reaped, desynced, respawns, ioWhileDeadBug>>

ReadyErr ==
  /\ phase = "AwaitingReady"
  /\ phase' = "Terminated"
  /\ childAlive' = FALSE
  /\ pipesOpen' = FALSE
  /\ reaped' = TRUE
  /\ UNCHANGED <<desynced, respawns, ioWhileDeadBug>>

VocabOk ==
  /\ phase = "Ready"
  /\ ~desynced
  /\ UNCHANGED vars

DecodeOk ==
  /\ phase = "Ready"
  /\ ~desynced
  /\ UNCHANGED vars

TransactionProtocolErr ==
  /\ phase = "Ready"
  /\ phase' = "Terminated"
  /\ childAlive' = FALSE
  /\ pipesOpen' = FALSE
  /\ reaped' = TRUE
  /\ desynced' = TRUE
  /\ UNCHANGED <<respawns, ioWhileDeadBug>>

TransactionTimeoutOrIoErr ==
  /\ phase = "Ready"
  /\ phase' = "Terminated"
  /\ childAlive' = FALSE
  /\ pipesOpen' = FALSE
  /\ reaped' = TRUE
  /\ UNCHANGED <<desynced, respawns, ioWhileDeadBug>>

RequestShutdown ==
  /\ phase \in {"AwaitingReady", "Ready"}
  /\ phase' = "ShuttingDown"
  /\ childAlive' = FALSE
  /\ pipesOpen' = FALSE
  /\ UNCHANGED <<reaped, desynced, respawns, ioWhileDeadBug>>

DropReap ==
  /\ phase \in {"AwaitingReady", "Ready", "ShuttingDown"}
  /\ phase' = "Terminated"
  /\ childAlive' = FALSE
  /\ pipesOpen' = FALSE
  /\ reaped' = TRUE
  /\ UNCHANGED <<desynced, respawns, ioWhileDeadBug>>

Respawn ==
  /\ phase = "Terminated"
  /\ respawns < MaxRespawns
  /\ phase' = "AwaitingReady"
  /\ childAlive' = TRUE
  /\ pipesOpen' = TRUE
  /\ reaped' = FALSE
  /\ desynced' = FALSE
  /\ respawns' = respawns + 1
  /\ UNCHANGED ioWhileDeadBug

Done ==
  /\ phase = "Terminated"
  /\ reaped
  /\ ~childAlive
  /\ ~pipesOpen
  /\ UNCHANGED vars

Next ==
  \/ ReadyOk
  \/ ReadyErr
  \/ VocabOk
  \/ DecodeOk
  \/ TransactionProtocolErr
  \/ TransactionTimeoutOrIoErr
  \/ RequestShutdown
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
  /\ ioWhileDeadBug \in BOOLEAN

LiveMeansOpenPipes ==
  (phase \in {"AwaitingReady", "Ready"}) <=> (childAlive /\ pipesOpen /\ ~reaped)

ShuttingDownClosesPipes ==
  phase = "ShuttingDown" => (~childAlive /\ ~pipesOpen /\ ~reaped)

TerminatedIsReaped ==
  phase = "Terminated" => (~childAlive /\ ~pipesOpen /\ reaped)

DesyncedNeverStaysReady ==
  desynced => phase = "Terminated"

NoIoWhileDead ==
  ~ioWhileDeadBug
====
