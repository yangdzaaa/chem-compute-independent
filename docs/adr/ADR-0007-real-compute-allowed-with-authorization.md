# ADR-0007-real-compute-allowed-with-authorization

> 决策沿革。当前执行规则见[根约定](../../AGENTS.md)。

## Status

Historical decision. See [current execution boundaries](../14_REAL_COMPUTE_AUTHORIZATION.md).

## Title

Real Compute Authorization

## Decision

Real compute is allowed when authorized and logged.

## Context

The user wants Codex to be able to run real compute during reconstruction, but reproducibility and safety require auditable authorization.

## Consequences

All Chem Compute product runs and persistent shared-infrastructure mutations
require `ComputeAuthorization` and `ComputeRun` registry updates. Bounded
developer validation is governed by ADR-0018 and uses an external concise
validation receipt.
