# ADR-0001-monorepo-uv-workspace

> 决策沿革。当前执行规则见[根约定](../../AGENTS.md)。

## Status

Accepted

## Title

Monorepo uv Workspace

## Decision

Use one greenfield monorepo with uv workspace and multiple packages.

## Context

The system requires strong cross-package contracts and one shared lockfile while keeping package boundaries explicit.

## Consequences

All development occurs in one repository. Each package owns a bounded context. Dependency direction is enforced by AGENTS.md, docs, tests, and review.
