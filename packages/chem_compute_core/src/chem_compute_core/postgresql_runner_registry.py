"""PostgreSQL-backed persistent runner registry for production campaign orchestration.

This module provides a production-grade, PostgreSQL-backed runner registry that
persists runner registrations, tracks runner health, and enables distributed coordination.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from typing import Any

try:
    import psycopg2
    import psycopg2.extras

    PSYCOPG2_AVAILABLE = True
except ImportError:
    PSYCOPG2_AVAILABLE = False

from chem_compute_core._postgresql_connections import (
    connect_profile,
    needs_schema_setup,
    reusable_connection,
)
from chem_compute_core.authorization import (
    AuthorizationTicketModel,
    build_compute_authorization_from_ticket,
    evaluate_authorization_ticket_for_side_effect,
)
from chem_compute_core.contracts import DomainRef, GateStatus, RunnerQueueState, RunnerQueueStatus
from chem_compute_core.durable_state import durable_state_payload_sha256
from chem_compute_core.metadata_store import MetadataStoreProfile
from chem_compute_core.runner_dispatcher import (
    EngineRunnerPort,
    RunnerCapabilities,
    RunnerDispatcherPort,
    RunnerDispatchFailure,
    RunnerDispatchReceipt,
    RunnerDispatchRequest,
    RunnerResponseBindingError,
    RunnerSubmissionRejectedError,
    _checked_submission_run_id,
    _initial_runner_observation,
    _submission_uncertain,
    runner_dispatch_request_sha256,
    validate_runner_queue_status,
)

_TERMINAL_RUNNER_STATES = frozenset(
    {
        RunnerQueueState.COMPLETED,
        RunnerQueueState.FAILED,
        RunnerQueueState.CANCELLED,
    }
)


class PostgresqlRunnerRegistry(RunnerDispatcherPort):
    """PostgreSQL-backed persistent runner registry and dispatcher.

    This implementation provides:
    - Persistent runner registration in PostgreSQL
    - Thread-safe operations with row-level locking
    - Distributed coordination via advisory locks
    - Runner health tracking and heartbeats
    - Load balancing across registered runners
    - Automatic runner failover
    """

    def __init__(
        self,
        *,
        profile: MetadataStoreProfile,
        connection_pool_size: int = 5,
        authorization_ticket_resolver: Callable[[DomainRef], AuthorizationTicketModel | None]
        | None = None,
    ) -> None:
        """Initialize PostgreSQL runner registry.

        Args:
            profile: Metadata store profile with PostgreSQL connection details
            connection_pool_size: Size of connection pool

        Raises:
            ImportError: If psycopg2 is not available
            ValueError: If profile is not PostgreSQL backend
        """
        if not PSYCOPG2_AVAILABLE:
            raise ImportError(
                "psycopg2 is required for PostgreSQL runner registry. "
                "Install with: pip install psycopg2-binary"
            )

        if profile.backend.value != "postgresql":
            raise ValueError(f"Profile backend must be 'postgresql', got '{profile.backend}'")

        self._profile = MetadataStoreProfile.model_validate(profile.model_dump(mode="python"))
        self._pool_size = connection_pool_size
        self._connections: list[Any] = []
        self._lock = threading.RLock()
        self._initialized = False
        self._authorization_ticket_resolver = authorization_ticket_resolver

        # In-memory cache of runners for fast dispatch
        # Production implementation would use distributed cache (Redis)
        self._runner_cache: dict[str, EngineRunnerPort] = {}

    def _get_connection(self) -> Any:
        """Get a database connection from the pool."""
        with self._lock:
            if not self._initialized:
                connection = self._initialize_schema()
                self._initialized = True
                return connection

            while self._connections:
                connection = self._connections.pop()
                if not connection.closed:
                    return connection
            return connect_profile(self._profile)

    def _return_connection(self, conn: Any) -> None:
        if not reusable_connection(conn):
            return
        with self._lock:
            if len(self._connections) < self._pool_size:
                self._connections.append(conn)
            else:
                conn.close()

    def _initialize_schema(self) -> Any:
        conn = connect_profile(self._profile)

        try:
            with conn.cursor() as cur:
                if not needs_schema_setup(
                    cur, self._profile.schema_name, "runner_dispatches",
                    columns=("dispatch_claim_id", "dispatch_request_sha256", "dispatch_receipt", "collection_sha256"),
                    relations=(
                        "runner_registrations", "runner_dispatch_intents", "runner_dispatch_claim",
                        "idx_runner_registrations_engine", "idx_runner_dispatches_task",
                        "idx_runner_dispatches_state", "idx_runner_dispatches_unreleased",
                    ),
                ):
                    conn.commit()
                    return conn

                # Create runner_registrations table
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS {self._profile.schema_name}.runner_registrations (
                        runner_id TEXT PRIMARY KEY,
                        engine_family TEXT NOT NULL,
                        supported_profiles JSONB NOT NULL,
                        max_concurrent_runs INTEGER NOT NULL,
                        current_load INTEGER NOT NULL DEFAULT 0,
                        available_capacity INTEGER NOT NULL,
                        resource_limits JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        healthy BOOLEAN NOT NULL DEFAULT true,
                        last_heartbeat TIMESTAMP NOT NULL,
                        registered_at TIMESTAMP NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMP NOT NULL DEFAULT NOW()
                    )
                """)

                # A committed intent survives a lost runner reply or a failed
                # receipt transaction. It never asserts acceptance or a run ID.
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS {self._profile.schema_name}.runner_dispatch_intents (
                        dispatch_claim_id TEXT PRIMARY KEY,
                        dispatch_request_sha256 TEXT NOT NULL,
                        task_id TEXT NOT NULL,
                        runner_id TEXT NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                """)

                # Create runner_dispatches table
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS {self._profile.schema_name}.runner_dispatches (
                        run_id TEXT PRIMARY KEY,
                        task_id TEXT NOT NULL,
                        runner_id TEXT NOT NULL,
                        engine_family TEXT NOT NULL,
                        runner_profile_ref TEXT NOT NULL,
                        state TEXT NOT NULL,
                        task_payload JSONB NOT NULL,
                        authorization_ref JSONB NOT NULL,
                        resource_hints JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        dispatched_at TIMESTAMP NOT NULL,
                        started_at TIMESTAMP,
                        completed_at TIMESTAMP,
                        failure_message TEXT,
                        runner_metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        evidence_refs JSONB NOT NULL DEFAULT '[]'::jsonb,
                        created_at TIMESTAMP NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMP NOT NULL DEFAULT NOW(),
                        FOREIGN KEY (runner_id) REFERENCES {self._profile.schema_name}.runner_registrations(runner_id)
                    )
                """)

                cur.execute(
                    f"ALTER TABLE {self._profile.schema_name}.runner_dispatches "
                    "ADD COLUMN IF NOT EXISTS dispatch_claim_id TEXT, "
                    "ADD COLUMN IF NOT EXISTS dispatch_request_sha256 TEXT, "
                    "ADD COLUMN IF NOT EXISTS dispatch_receipt JSONB, "
                    "ADD COLUMN IF NOT EXISTS collection_sha256 TEXT"
                )
                cur.execute(
                    f"CREATE UNIQUE INDEX IF NOT EXISTS runner_dispatch_claim "
                    f"ON {self._profile.schema_name}.runner_dispatches(dispatch_claim_id) "
                    "WHERE dispatch_claim_id IS NOT NULL"
                )
                # Create indexes
                cur.execute(f"""
                    CREATE INDEX IF NOT EXISTS idx_runner_registrations_engine
                    ON {self._profile.schema_name}.runner_registrations(engine_family)
                    WHERE healthy = true
                """)

                cur.execute(f"""
                    CREATE INDEX IF NOT EXISTS idx_runner_dispatches_task
                    ON {self._profile.schema_name}.runner_dispatches(task_id)
                """)

                cur.execute(f"""
                    CREATE INDEX IF NOT EXISTS idx_runner_dispatches_state
                    ON {self._profile.schema_name}.runner_dispatches(state)
                """)
                cur.execute(f"""
                    CREATE INDEX IF NOT EXISTS idx_runner_dispatches_unreleased
                    ON {self._profile.schema_name}.runner_dispatches(runner_id)
                    WHERE completed_at IS NULL
                """)

                conn.commit()
                return conn
        except BaseException:
            conn.close()
            raise

    def register_runner(
        self,
        *,
        runner_id: str,
        engine_family: str,
        runner: EngineRunnerPort,
    ) -> None:
        """Register a runner in the persistent registry.

        Args:
            runner_id: Unique runner identifier
            engine_family: Engine family (vasp, gaussian, md, ml)
            runner: Runner implementation
        """
        conn = self._get_connection()
        try:
            with conn.cursor() as cur:
                # Get capabilities from runner
                capabilities = runner.get_capabilities()

                now = datetime.now(UTC)

                # Upsert runner registration
                cur.execute(
                    f"""
                    INSERT INTO {self._profile.schema_name}.runner_registrations (
                        runner_id, engine_family, supported_profiles,
                        max_concurrent_runs, current_load, available_capacity,
                        resource_limits, healthy, last_heartbeat
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (runner_id) DO UPDATE SET
                        engine_family = EXCLUDED.engine_family,
                        supported_profiles = EXCLUDED.supported_profiles,
                        max_concurrent_runs = EXCLUDED.max_concurrent_runs,
                        current_load = EXCLUDED.current_load,
                        available_capacity = EXCLUDED.available_capacity,
                        resource_limits = EXCLUDED.resource_limits,
                        healthy = EXCLUDED.healthy,
                        last_heartbeat = EXCLUDED.last_heartbeat,
                        updated_at = %s
                """,
                    (
                        runner_id,
                        engine_family,
                        json.dumps(list(capabilities.supported_profiles)),
                        capabilities.max_concurrent_runs,
                        capabilities.current_load,
                        capabilities.available_capacity,
                        json.dumps(capabilities.resource_limits),
                        capabilities.healthy,
                        now,
                        now,
                    ),
                )
                if cur.rowcount != 1:
                    raise RunnerResponseBindingError("runner_registration_write_incomplete")

                # The upsert holds the registration lock. A restarted runner's
                # local cache may omit outstanding or uncertain submissions.
                schema = self._profile.schema_name
                cur.execute(
                    f"""
                    WITH reserved AS (
                        SELECT (SELECT count(*) FROM {schema}.runner_dispatch_intents WHERE runner_id = %s)
                             + (SELECT count(*) FROM {schema}.runner_dispatches
                                WHERE runner_id = %s AND completed_at IS NULL) AS n
                    ), restored AS (
                        UPDATE {schema}.runner_registrations
                        SET current_load = GREATEST(current_load, n),
                            available_capacity = LEAST(available_capacity, GREATEST(0, max_concurrent_runs - n))
                        FROM reserved WHERE runner_id = %s AND n > 0
                        RETURNING runner_id
                    )
                    SELECT n = 0 OR EXISTS (SELECT 1 FROM restored) FROM reserved
                    """,
                    (runner_id, runner_id, runner_id),
                )
                if not cur.fetchone()[0]:
                    raise RunnerResponseBindingError("runner_capacity_write_incomplete")
                conn.commit()

                # Cache runner in memory
                with self._lock:
                    self._runner_cache[runner_id] = runner

        except Exception:
            conn.rollback()
            raise
        finally:
            self._return_connection(conn)

    def _saved_dispatch(
        self, cur: Any, request: RunnerDispatchRequest, digest: str,
    ) -> RunnerDispatchReceipt | None:
        cur.execute(
            f"SELECT run_id, task_id, engine_family, runner_profile_ref, dispatch_request_sha256, dispatch_receipt "
            f"FROM {self._profile.schema_name}.runner_dispatches WHERE dispatch_claim_id = %s",
            (request.dispatch_claim_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        receipt = RunnerDispatchReceipt.model_validate(row["dispatch_receipt"])
        _checked_submission_run_id(receipt.run_id)
        if (
            row["dispatch_request_sha256"] != digest
            or receipt.run_id != row["run_id"]
            or receipt.task_id != row["task_id"]
            or receipt.engine_family != row["engine_family"]
            or receipt.runner_profile_ref != row["runner_profile_ref"]
            or any(getattr(receipt, field) != getattr(request, field) for field in (
                "contract_version", "task_id", "engine_family", "runner_profile_ref",
                "dispatch_claim_id", "queue_task_spec_sha256",
            ))
        ):
            raise ValueError("dispatch_claim_identity_conflict")
        return receipt

    def recover_dispatch(self, request: RunnerDispatchRequest) -> RunnerDispatchReceipt | None:
        """Read one committed receipt. Never infer acceptance from a task ID alone."""
        digest = runner_dispatch_request_sha256(request)
        conn = self._get_connection()
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                return self._saved_dispatch(cur, request, digest)
        finally:
            self._return_connection(conn)

    def dispatch_task(
        self,
        request: RunnerDispatchRequest,
    ) -> RunnerDispatchReceipt | RunnerDispatchFailure:
        """Dispatch a task to an appropriate runner.

        Resolves and validates the referenced authorization ticket before any
        database runner lookup or runner call.  The resolved authorization is
        passed to the runner as part of the dispatch payload; runners must not
        construct a replacement authorization.
        """
        authorization_ref = request.authorization_ref
        decision_package_ref = request.decision_package_ref
        if authorization_ref is None or decision_package_ref is None:
            return RunnerDispatchFailure(
                task_id=request.task_id,
                engine_family=request.engine_family,
                runner_profile_ref=request.runner_profile_ref,
                failure_kind="authorization_denied",
                failure_message="Authorization and decision package references are required",
                retryable=False,
            )
        ticket = self._resolve_authorization_ticket(authorization_ref)
        if ticket is None:
            return RunnerDispatchFailure(
                task_id=request.task_id,
                engine_family=request.engine_family,
                runner_profile_ref=request.runner_profile_ref,
                failure_kind="authorization_denied",
                failure_message=(
                    "Authorization ticket could not be resolved from "
                    f"{authorization_ref.ref_id}"
                ),
                retryable=False,
            )

        auth_evaluation = evaluate_authorization_ticket_for_side_effect(
            ticket=ticket,
            action="run.submit",
            target_environment=self._profile.target_environment,
            operator="campaign_queue_orchestrator",
            purpose=f"Dispatch task {request.task_id} for campaign {request.campaign_id}",
            authoritative_refs=[
                request.campaign_id,
                request.task_id,
                authorization_ref.ref_id,
                decision_package_ref.ref_id,
            ],
            runner_profile_ref=request.runner_profile_ref,
            requested_resources=self._requested_resources(request.resource_hints),
        )

        if auth_evaluation.gate.status != GateStatus.PASS:
            blockers = ", ".join(auth_evaluation.gate.blockers)
            return RunnerDispatchFailure(
                task_id=request.task_id,
                engine_family=request.engine_family,
                runner_profile_ref=request.runner_profile_ref,
                failure_kind="authorization_denied",
                failure_message=f"Authorization denied: {blockers}",
                retryable=False,
            )

        resolved_authorization = build_compute_authorization_from_ticket(
            ticket,
            operator="campaign_queue_orchestrator",
            purpose=f"Dispatch task {request.task_id} for campaign {request.campaign_id}",
        )
        request = request.model_copy(deep=True)
        dispatch_payload = request.model_copy(deep=True).task_payload
        dispatch_payload["authorization"] = resolved_authorization.model_dump(mode="json")
        digest = runner_dispatch_request_sha256(request) if request.dispatch_claim_id else None

        conn = self._get_connection()
        committed = False
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                if request.dispatch_claim_id and digest:
                    # Serialize equal claims across sessions before an external call.
                    cur.execute(
                        "SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0)) AS acquired",
                        (self._profile.schema_name + ":" + request.dispatch_claim_id,),
                    )
                    if not cur.fetchone()["acquired"]:
                        return _submission_uncertain(request)
                    # Check intent first. A parallel finalizer atomically
                    # replaces it with a receipt, never leaving a retry gap.
                    cur.execute(
                        f"SELECT 1 FROM {self._profile.schema_name}.runner_dispatch_intents "
                        "WHERE dispatch_claim_id = %s", (request.dispatch_claim_id,),
                    )
                    if cur.fetchone():
                        return _submission_uncertain(request)
                    try:
                        saved = self._saved_dispatch(cur, request, digest)
                    except ValueError:
                        return _submission_uncertain(request)
                    if saved is not None:
                        return saved
                with self._lock:
                    local_ids = list(self._runner_cache)
                # A healthy runner in another process cannot execute via this cache.
                cur.execute(
                    f"""
                    SELECT runner_id, supported_profiles, available_capacity
                    FROM {self._profile.schema_name}.runner_registrations
                    WHERE engine_family = %s
                        AND healthy = true
                        AND available_capacity > 0
                        AND supported_profiles::jsonb ? %s
                        AND runner_id = ANY(%s)
                        AND (NOW() - last_heartbeat) < INTERVAL '5 minutes'
                    ORDER BY available_capacity DESC, current_load ASC
                    LIMIT 1
                    FOR UPDATE SKIP LOCKED
                """,
                    (request.engine_family, request.runner_profile_ref, local_ids),
                )

                runner_row = cur.fetchone()
                if runner_row is None:
                    return RunnerDispatchFailure(
                        task_id=request.task_id,
                        engine_family=request.engine_family,
                        runner_profile_ref=request.runner_profile_ref,
                        failure_kind="runner_unavailable",
                        failure_message=f"No healthy runner available for engine '{request.engine_family}' with profile '{request.runner_profile_ref}'",
                        retryable=True,
                    )

                runner_id = runner_row["runner_id"]

                # Get runner from cache
                runner = self._runner_cache.get(runner_id)
                if runner is None:
                    return RunnerDispatchFailure(
                        task_id=request.task_id,
                        engine_family=request.engine_family,
                        runner_profile_ref=request.runner_profile_ref,
                        failure_kind="runner_unavailable",
                        failure_message=f"Runner {runner_id} not available in cache",
                        retryable=True,
                    )

                binding: dict[str, object] = {"runner_id": runner_id}
                if digest:
                    # Bound claims commit the reservation before crossing the
                    # external submission boundary.
                    binding.update(
                        task_id=request.task_id,
                        dispatch_claim_id=request.dispatch_claim_id,
                        dispatch_request_sha256=digest,
                    )
                    try:
                        self._reserve_capacity(cur, runner_id)
                        cur.execute(
                            f"INSERT INTO {self._profile.schema_name}.runner_dispatch_intents "
                            "(dispatch_claim_id, dispatch_request_sha256, task_id, runner_id) "
                            "VALUES (%s,%s,%s,%s) "
                            "RETURNING runner_id, task_id, dispatch_claim_id, dispatch_request_sha256",
                            (request.dispatch_claim_id, digest, request.task_id, runner_id),
                        )
                        self._require_runner_write(cur, binding)
                    except psycopg2.errors.UniqueViolation:
                        # Another reservation cannot be treated as a rejection.
                        return _submission_uncertain(request)
                    except (psycopg2.Error, RunnerResponseBindingError):
                        # No commit attempted and no runner called. The finally
                        # block rolls back the reservation before the caller retries.
                        return RunnerDispatchFailure(
                            task_id=request.task_id,
                            engine_family=request.engine_family,
                            runner_profile_ref=request.runner_profile_ref,
                            failure_kind="runner_unavailable",
                            failure_message="Runner capacity reservation failed before submission.",
                            retryable=True,
                        )
                    try:
                        conn.commit()
                    except psycopg2.Error:
                        return _submission_uncertain(request)

                # Submit task to runner
                try:
                    run_id = runner.submit_task(
                        task_id=request.task_id,
                        runner_profile_ref=request.runner_profile_ref,
                        task_payload=dispatch_payload,
                        authorization_ref=request.authorization_ref,
                        resource_hints=dict(request.resource_hints),
                    )

                except RunnerSubmissionRejectedError:
                    if digest:
                        try:
                            self._release_capacity(cur, runner_id)
                            self._clear_intent(cur, request, digest)
                            conn.commit()
                            committed = True
                        except (psycopg2.Error, RunnerResponseBindingError):
                            return _submission_uncertain(request)
                    return RunnerDispatchFailure(
                        task_id=request.task_id,
                        engine_family=request.engine_family,
                        runner_profile_ref=request.runner_profile_ref,
                        failure_kind="submission_rejected",
                        failure_message="Runner rejected the task before submission.",
                        retryable=False,
                    )
                except Exception:
                    return _submission_uncertain(request)

                try:
                    run_id = _checked_submission_run_id(run_id)
                    initial_state, metadata = _initial_runner_observation(runner, run_id)

                    now = datetime.now(UTC)

                    receipt = RunnerDispatchReceipt(
                        task_id=request.task_id, run_id=run_id, engine_family=request.engine_family,
                        runner_profile_ref=request.runner_profile_ref, initial_state=initial_state,
                        runner_metadata=metadata, dispatched_at=now,
                        dispatch_claim_id=request.dispatch_claim_id,
                        queue_task_spec_sha256=request.queue_task_spec_sha256,
                    )
                    # Record dispatch
                    cur.execute(
                        f"""
                        INSERT INTO {self._profile.schema_name}.runner_dispatches (
                            run_id, task_id, runner_id, engine_family,
                            runner_profile_ref, state, task_payload,
                            authorization_ref, resource_hints, dispatched_at,
                            dispatch_claim_id, dispatch_request_sha256, dispatch_receipt
                        ) VALUES (
                            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                        ) RETURNING runner_id, task_id, dispatch_claim_id, dispatch_request_sha256,
                                    run_id, engine_family, runner_profile_ref, dispatch_receipt
                    """,
                        (
                            run_id,
                            request.task_id,
                            runner_id,
                            request.engine_family,
                            request.runner_profile_ref,
                            initial_state.value,
                            json.dumps(request.task_payload),
                            json.dumps(authorization_ref.model_dump()),
                            json.dumps(request.resource_hints),
                            now,
                            request.dispatch_claim_id,
                            digest,
                            receipt.model_dump_json() if digest else None,
                        ),
                    )
                    # A BEFORE trigger can suppress or alter a write without
                    # a SQL error. Do not discard the only durable claim.
                    if digest:
                        binding.update(
                            run_id=run_id,
                            engine_family=request.engine_family,
                            runner_profile_ref=request.runner_profile_ref,
                            dispatch_receipt=receipt.model_dump(mode="json"),
                        )
                    self._require_runner_write(cur, binding)

                    if digest:
                        self._clear_intent(cur, request, digest)
                    else:
                        # Legacy callers without a durable claim hold the row
                        # lock throughout and account in the receipt transaction.
                        self._reserve_capacity(cur, runner_id)
                    conn.commit()
                    committed = True

                    return receipt

                except Exception:
                    # Rollback only undoes local SQL. The external task may be
                    # running, even when INSERT or commit acknowledgement failed.
                    return _submission_uncertain(request)

        finally:
            reusable = True
            if not committed:
                try:
                    # Includes empty lookups, missing cached runners and SQL
                    # errors before submit. Never pool an unfinished transaction.
                    conn.rollback()
                except Exception:
                    reusable = False
                    with suppress(Exception):
                        conn.close()
            if reusable:
                self._return_connection(conn)

    @staticmethod
    def _require_runner_write(cur: Any, expected: dict[str, object]) -> None:
        row = cur.fetchone()
        if row is None or any(row[key] != value for key, value in expected.items()):
            raise RunnerResponseBindingError("runner_write_incomplete")

    def _reserve_capacity(self, cur: Any, runner_id: str) -> None:
        cur.execute(
            f"UPDATE {self._profile.schema_name}.runner_registrations "
            "SET current_load = current_load + 1, available_capacity = available_capacity - 1, "
            "updated_at = NOW() WHERE runner_id = %s RETURNING runner_id",
            (runner_id,),
        )
        self._require_runner_write(cur, {"runner_id": runner_id})

    def _clear_intent(self, cur: Any, request: RunnerDispatchRequest, digest: str) -> None:
        cur.execute(
            f"DELETE FROM {self._profile.schema_name}.runner_dispatch_intents "
            "WHERE dispatch_claim_id = %s AND dispatch_request_sha256 = %s",
            (request.dispatch_claim_id, digest),
        )
        if cur.rowcount != 1:
            raise RunnerResponseBindingError("dispatch_claim_identity_conflict")

    def _resolve_authorization_ticket(
        self,
        authorization_ref: DomainRef,
    ) -> AuthorizationTicketModel | None:
        resolver = self._authorization_ticket_resolver
        if resolver is None:
            return None
        try:
            ticket = resolver(authorization_ref)
            if ticket is not None:
                ticket = AuthorizationTicketModel.model_validate(ticket)
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
        if ticket is None or ticket.authorization_ticket_id != authorization_ref.ref_id:
            return None
        return ticket

    @staticmethod
    def _requested_resources(resource_hints: dict[str, Any]) -> dict[str, int | float]:
        allowed = {
            "max_walltime_minutes",
            "max_nodes",
            "max_cpus",
            "max_gpus",
            "max_storage_gb",
        }
        return {
            key: value
            for key, value in resource_hints.items()
            if key in allowed and isinstance(value, (int, float))
        }

    def get_runner_status(
        self,
        *,
        run_id: str,
    ) -> RunnerQueueStatus:
        """Observe a run and release its capacity on the first confirmed terminal state."""
        return self._observe_run_status(run_id=run_id, cancel=False)

    def cancel_run(
        self,
        *,
        run_id: str,
    ) -> RunnerQueueStatus:
        """Cancel an active run; a recorded terminal run is never cancelled again."""
        return self._observe_run_status(run_id=run_id, cancel=True)

    def _observe_run_status(self, *, run_id: str, cancel: bool) -> RunnerQueueStatus:
        conn = self._get_connection()
        reusable = True
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                # Serialize status and release decisions for this run. The
                # runner observation and both local writes share this transaction.
                cur.execute(
                    f"""
                    SELECT runner_id, state, completed_at
                    FROM {self._profile.schema_name}.runner_dispatches
                    WHERE run_id = %s FOR UPDATE
                    """,
                    (run_id,),
                )
                row = cur.fetchone()
                if row is None:
                    raise ValueError(f"Run {run_id} not found")
                previous_state = RunnerQueueState(row["state"])
                if cancel and previous_state in _TERMINAL_RUNNER_STATES:
                    raise ValueError("run_already_terminal")
                runner_id = row["runner_id"]
                runner = self._runner_cache.get(runner_id)
                if runner is None:
                    raise ValueError(f"Runner {runner_id} no longer available")
                response = runner.cancel(run_id) if cancel else runner.get_status(run_id)
                status = validate_runner_queue_status(response, run_id=run_id)
                self._record_runner_status(
                    cur,
                    run_id=run_id,
                    runner_id=runner_id,
                    previous_state=previous_state,
                    completed_at=row["completed_at"],
                    status=status,
                )
                conn.commit()
                return status
        except Exception:
            try:
                conn.rollback()
            except Exception:
                # A connection with unrolled writes must never re-enter the pool.
                reusable = False
                with suppress(Exception):
                    conn.close()
            raise
        finally:
            if reusable:
                self._return_connection(conn)

    def _record_runner_status(
        self,
        cur: Any,
        *,
        run_id: str,
        runner_id: str,
        previous_state: RunnerQueueState,
        completed_at: datetime | None,
        status: RunnerQueueStatus,
    ) -> None:
        if previous_state in _TERMINAL_RUNNER_STATES and status.state != previous_state:
            raise RunnerResponseBindingError("runner_status_terminal_conflict")
        now = datetime.now(UTC)
        # Existing cancellation transactions already used completed_at when
        # releasing capacity. Preserve that marker, including historical rows.
        release_capacity = status.is_terminal and completed_at is None
        if release_capacity:
            completed_at = now
        cur.execute(
            f"""
            UPDATE {self._profile.schema_name}.runner_dispatches
            SET state = %s, completed_at = %s, updated_at = %s
            WHERE run_id = %s
            """,
            (status.state.value, completed_at, now, run_id),
        )
        if cur.rowcount != 1:
            raise RunnerResponseBindingError("runner_status_write_incomplete")
        if release_capacity:
            self._release_capacity(cur, runner_id)

    def _release_capacity(self, cur: Any, runner_id: str) -> None:
        cur.execute(
            f"""
            UPDATE {self._profile.schema_name}.runner_registrations
            SET current_load = GREATEST(0, current_load - 1),
                available_capacity = LEAST(GREATEST(0, max_concurrent_runs - GREATEST(0, current_load - 1)),
                                           available_capacity + 1),
                updated_at = NOW()
            WHERE runner_id = %s
            """,
            (runner_id,),
        )
        if cur.rowcount != 1:
            raise RunnerResponseBindingError("runner_capacity_write_incomplete")

    def get_capabilities(
        self,
        *,
        engine_family: str,
    ) -> tuple[RunnerCapabilities, ...]:
        """Get capabilities of runners for the given engine family."""
        conn = self._get_connection()
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    f"""
                    SELECT *
                    FROM {self._profile.schema_name}.runner_registrations
                    WHERE engine_family = %s
                        AND healthy = true
                        AND (NOW() - last_heartbeat) < INTERVAL '5 minutes'
                """,
                    (engine_family,),
                )

                capabilities_list: list[RunnerCapabilities] = []
                for row in cur.fetchall():
                    capabilities = RunnerCapabilities(
                        engine_family=row["engine_family"],
                        supported_profiles=tuple(
                            json.loads(row["supported_profiles"])
                            if isinstance(row["supported_profiles"], str)
                            else row["supported_profiles"]
                        ),
                        max_concurrent_runs=row["max_concurrent_runs"],
                        current_load=row["current_load"],
                        available_capacity=row["available_capacity"],
                        resource_limits=json.loads(row["resource_limits"])
                        if isinstance(row["resource_limits"], str)
                        else row["resource_limits"],
                        healthy=row["healthy"],
                        observed_at=datetime.now(UTC),
                    )
                    capabilities_list.append(capabilities)

                return tuple(capabilities_list)

        finally:
            self._return_connection(conn)

    def collect_artifacts(
        self,
        *,
        run_id: str,
    ) -> tuple[str, ...]:
        """Collect evidence artifacts from a completed run."""
        conn = self._get_connection()
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    "SELECT runner_id, task_id, state, evidence_refs, collection_sha256 "
                    f"FROM {self._profile.schema_name}.runner_dispatches "
                    "WHERE run_id = %s FOR UPDATE",
                    (run_id,),
                )
                row = cur.fetchone()
                if row is None:
                    raise ValueError(f"Run {run_id} not found")

                if row["state"] not in ("completed", "failed", "cancelled"):
                    raise ValueError(f"Run {run_id} is not in terminal state")

                # Reuse the winning collection after a race or a lost reply,
                # even when this process has no local runner. Pre-migration
                # rows have no binding: confirm their refs before reuse.
                saved = _checked_refs(row["evidence_refs"])
                if row["collection_sha256"] is not None:
                    if not saved or row["collection_sha256"] != _collection_digest(run_id, row, saved):
                        raise RunnerResponseBindingError("runner_collection_identity_mismatch")
                    return saved

                runner_id = row["runner_id"]
                runner = self._runner_cache.get(runner_id)
                if runner is None:
                    raise ValueError(f"Runner {runner_id} no longer available")

                evidence_refs = _checked_refs(runner.collect_artifacts(run_id))
                if saved and evidence_refs != saved:
                    raise RunnerResponseBindingError("runner_collection_identity_mismatch")
                if not evidence_refs:
                    return ()

                # Update dispatch with evidence refs
                now = datetime.now(UTC)
                cur.execute(
                    f"""
                    UPDATE {self._profile.schema_name}.runner_dispatches
                    SET evidence_refs = %s, collection_sha256 = %s, updated_at = %s
                    WHERE run_id = %s
                """,
                    (json.dumps(evidence_refs), _collection_digest(run_id, row, evidence_refs), now, run_id),
                )
                if cur.rowcount != 1:
                    raise RunnerResponseBindingError("runner_collection_write_incomplete")

                conn.commit()
                return evidence_refs

        finally:
            self._return_connection(conn)

    def update_runner_heartbeat(
        self,
        *,
        runner_id: str,
        healthy: bool = True,
    ) -> None:
        """Update runner heartbeat and health status.

        Args:
            runner_id: Runner identifier
            healthy: Whether runner is healthy
        """
        conn = self._get_connection()
        try:
            with conn.cursor() as cur:
                now = datetime.now(UTC)
                cur.execute(
                    f"""
                    UPDATE {self._profile.schema_name}.runner_registrations
                    SET
                        healthy = %s,
                        last_heartbeat = %s,
                        updated_at = %s
                    WHERE runner_id = %s
                """,
                    (healthy, now, now, runner_id),
                )
                conn.commit()
        finally:
            self._return_connection(conn)

    def cleanup_stale_runners(
        self,
        *,
        stale_threshold_seconds: int = 300,
    ) -> int:
        """Mark runners as unhealthy if heartbeat is stale.

        Args:
            stale_threshold_seconds: Seconds without heartbeat before marking unhealthy

        Returns:
            Number of runners marked unhealthy
        """
        conn = self._get_connection()
        try:
            with conn.cursor() as cur:
                now = datetime.now(UTC)
                cur.execute(
                    f"""
                    UPDATE {self._profile.schema_name}.runner_registrations
                    SET healthy = false, updated_at = %s
                    WHERE healthy = true
                        AND (EXTRACT(EPOCH FROM (%s - last_heartbeat)) > %s)
                """,
                    (now, now, stale_threshold_seconds),
                )

                count: int = cur.rowcount
                conn.commit()
                return count

        finally:
            self._return_connection(conn)


def _collection_digest(run_id: str, row: dict[str, Any], refs: tuple[str, ...]) -> str:
    return durable_state_payload_sha256({
        "run_id": run_id, "task_id": row["task_id"], "runner_id": row["runner_id"],
        "state": row["state"], "evidence_refs": refs,
    })


def _checked_refs(refs: object) -> tuple[str, ...]:
    if (
        not isinstance(refs, (list, tuple))
        or any(not isinstance(ref, str) or not ref.strip() for ref in refs)
        or len(set(refs)) != len(refs)
    ):
        raise RunnerResponseBindingError("runner_collection_invalid")
    return tuple(refs)
