# ADR-0004-data-platform-postgres-minio-qdrant-nats-redis

> 决策沿革。当前执行规则见[根约定](../../AGENTS.md)。

## Status

Optional deployment profile. See [current project storage](../09_DATA_PLATFORM_CONTRACT.md).

## Title

Production Data Platform

## Decision

Use PostgreSQL, MinIO/S3, Qdrant, NATS JetStream, and Redis.

## Context

The system needs durable metadata/provenance, immutable artifact storage, vector retrieval, durable worker events, and short-lived coordination.

## Consequences

PostgreSQL and MinIO are authoritative. Qdrant and Redis are rebuildable. NATS carries durable workflow events.
