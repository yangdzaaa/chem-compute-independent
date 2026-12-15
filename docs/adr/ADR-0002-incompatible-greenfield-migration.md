# ADR-0002-incompatible-greenfield-migration

> 决策沿革。当前执行规则见[根约定](../../AGENTS.md)。

## Status

Accepted

## Title

Incompatible Greenfield Migration

## Decision

Legacy import paths and CLIs are not preserved.

## Context

The old systems contain duplicated infrastructure and unstable boundaries. Compatibility shims would preserve accidental architecture.

## Consequences

The new project uses only `chem_compute_*` packages and the `chem-compute` CLI.
