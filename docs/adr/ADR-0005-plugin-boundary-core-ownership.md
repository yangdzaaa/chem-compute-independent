# ADR-0005-plugin-boundary-core-ownership

> 决策沿革。当前执行规则见[根约定](../../AGENTS.md)。

## Status

Accepted

## Title

Core Ownership and Engine Plugin Boundaries

## Decision

Core owns common infrastructure; engines own only engine-specific science.

## Context

The old system duplicated CAS, remote runners, validators, and approvals across engines.

## Consequences

All engines implement the core plugin contract. Cross-engine orchestration belongs in campaign.
