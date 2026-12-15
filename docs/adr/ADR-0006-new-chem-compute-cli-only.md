# ADR-0006-new-chem-compute-cli-only

> 决策沿革。当前执行规则见[根约定](../../AGENTS.md)。

## Status

Accepted

## Title

Single New CLI

## Decision

Use only `chem-compute` as public CLI.

## Context

Multiple CLIs caused duplicated behavior and inconsistent validation.

## Consequences

All public commands are grouped under `chem-compute`. CLI remains thin and delegates to application services.
