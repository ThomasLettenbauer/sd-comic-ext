from __future__ import annotations

from dataclasses import dataclass
import json
import secrets
import time
from typing import Any, Iterable, Mapping

from .db import ProjectDatabase, json_text, json_value, utc_now
from ..schemas import JobEnvelope


@dataclass(frozen=True)
class ClaimedJob:
    id: str
    project_id: str
    operation_id: str
    primitive: str
    adapter: str
    payload: dict[str, Any]
    input_hashes: list[str]
    attempt: int
    max_attempts: int
    lease_owner: str
    lease_token: str
    lease_expires_at: float
    remote_id: str | None = None


class JobQueue:
    """Transactional SQLite queue with leases and explicit reconciliation."""

    def __init__(self, database: ProjectDatabase):
        self.database = database

    def enqueue(self, job: JobEnvelope) -> str:
        now = utc_now()
        with self.database.transaction() as conn:
            existing = conn.execute("SELECT id FROM jobs WHERE id=?", (job.id,)).fetchone()
            if existing:
                return existing["id"]
            conn.execute(
                "INSERT INTO jobs(id,project_id,operation_id,primitive,adapter,status,payload_json,"
                "input_hashes_json,max_attempts,attempts,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    job.id, job.project_id, str(job.operation_id), job.primitive, job.adapter, "queued",
                    json_text(job.payload), json_text(job.input_hashes), job.max_attempts, 0, now, now,
                ),
            )
            conn.execute(
                "UPDATE operations SET status='queued',job_id=?,updated_at=? WHERE id=?",
                (job.id, now, str(job.operation_id)),
            )
            self.database.event(conn, job.project_id, "job_queued", job.id, {"adapter": job.adapter})
        return job.id

    def get(self, job_id: str) -> dict[str, Any]:
        row = self.database.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
        if not row:
            raise KeyError(f"unknown job {job_id}")
        result = dict(row)
        for key in ("payload_json", "input_hashes_json", "result_json", "error_json"):
            result[key.removesuffix("_json")] = json_value(result.pop(key), None)
        return result

    def claim(
        self,
        *,
        owner: str,
        adapters: Iterable[str],
        lease_seconds: float = 60.0,
        exclusive_adapters: Iterable[str] = ("comfy_krea", "comfy_krea2edit"),
    ) -> ClaimedJob | None:
        accepted = sorted(set(adapters))
        if not accepted:
            return None
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        now_epoch = time.time()
        now = utc_now()
        with self.database.transaction() as conn:
            exclusive = set(exclusive_adapters)
            if exclusive:
                exclusive_placeholders = ",".join("?" for _ in exclusive)
                exclusive_busy = conn.execute(
                    f"SELECT 1 FROM jobs WHERE status='running' AND adapter IN ({exclusive_placeholders}) LIMIT 1",
                    tuple(sorted(exclusive)),
                ).fetchone()
                if exclusive_busy:
                    accepted = [adapter for adapter in accepted if adapter not in exclusive]
            if not accepted:
                return None
            placeholders = ",".join("?" for _ in accepted)
            row = conn.execute(
                f"SELECT * FROM jobs WHERE status='queued' AND adapter IN ({placeholders}) "
                "AND attempts < max_attempts ORDER BY created_at,id LIMIT 1",
                tuple(accepted),
            ).fetchone()
            if not row:
                return None
            token = secrets.token_urlsafe(24)
            attempt = int(row["attempts"]) + 1
            expiry = now_epoch + lease_seconds
            updated = conn.execute(
                "UPDATE jobs SET status='running',attempts=?,lease_owner=?,lease_token=?,lease_expires_at=?,"
                "updated_at=? WHERE id=? AND status='queued'",
                (attempt, owner, token, expiry, now, row["id"]),
            )
            if updated.rowcount != 1:
                return None
            conn.execute(
                "INSERT INTO job_attempts(job_id,attempt,status,started_at) VALUES(?,?,?,?)",
                (row["id"], attempt, "running", now),
            )
            conn.execute(
                "UPDATE operations SET status='running',updated_at=? WHERE id=?", (now, row["operation_id"])
            )
            self.database.event(conn, row["project_id"], "job_claimed", row["id"], {"owner": owner, "attempt": attempt})
        return ClaimedJob(
            id=row["id"], project_id=row["project_id"], operation_id=row["operation_id"],
            primitive=row["primitive"], adapter=row["adapter"], payload=json_value(row["payload_json"], {}),
            input_hashes=json_value(row["input_hashes_json"], []), attempt=attempt,
            max_attempts=int(row["max_attempts"]), lease_owner=owner, lease_token=token,
            lease_expires_at=expiry, remote_id=row["remote_id"],
        )

    def heartbeat(self, job_id: str, lease_token: str, *, lease_seconds: float = 60.0) -> float:
        expiry = time.time() + lease_seconds
        with self.database.transaction() as conn:
            changed = conn.execute(
                "UPDATE jobs SET lease_expires_at=?,updated_at=? WHERE id=? AND status='running' AND lease_token=?",
                (expiry, utc_now(), job_id, lease_token),
            )
            if changed.rowcount != 1:
                raise RuntimeError("job lease is no longer valid")
        return expiry

    def record_remote_id(self, job_id: str, lease_token: str, remote_id: str) -> None:
        with self.database.transaction() as conn:
            changed = conn.execute(
                "UPDATE jobs SET remote_id=?,updated_at=? WHERE id=? AND status='running' AND lease_token=?",
                (remote_id, utc_now(), job_id, lease_token),
            )
            if changed.rowcount != 1:
                raise RuntimeError("job lease is no longer valid")
            conn.execute(
                "UPDATE job_attempts SET remote_id=? WHERE job_id=? AND attempt=(SELECT attempts FROM jobs WHERE id=?)",
                (remote_id, job_id, job_id),
            )

    def finish(
        self,
        job_id: str,
        lease_token: str,
        *,
        status: str,
        result: Mapping[str, Any] | None = None,
        error: Mapping[str, Any] | None = None,
        remote_id: str | None = None,
    ) -> None:
        if status not in {"succeeded", "failed", "uncertain"}:
            raise ValueError(f"invalid terminal status {status}")
        now = utc_now()
        with self.database.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE id=? AND status='running' AND lease_token=?", (job_id, lease_token)
            ).fetchone()
            if not row:
                raise RuntimeError("job lease is no longer valid")
            persisted_status = "reconciling" if status == "uncertain" else status
            conn.execute(
                "UPDATE jobs SET status=?,result_json=?,error_json=?,remote_id=COALESCE(?,remote_id),"
                "lease_owner=NULL,lease_token=NULL,lease_expires_at=NULL,updated_at=? WHERE id=?",
                (
                    persisted_status, json_text(dict(result or {})) if result is not None else None,
                    json_text(dict(error or {})) if error is not None else None,
                    remote_id, now, job_id,
                ),
            )
            conn.execute(
                "UPDATE job_attempts SET status=?,remote_id=COALESCE(?,remote_id),detail_json=?,finished_at=? "
                "WHERE job_id=? AND attempt=?",
                (
                    status, remote_id, json_text({"result": dict(result or {}), "error": dict(error or {})}),
                    now, job_id, int(row["attempts"]),
                ),
            )
            operation_status = "running" if persisted_status == "reconciling" else persisted_status
            conn.execute(
                "UPDATE operations SET status=?,updated_at=? WHERE id=?",
                (operation_status, now, row["operation_id"]),
            )
            self.database.event(conn, row["project_id"], f"job_{persisted_status}", job_id, {})

    def retry_verified_pre_submit(
        self, job_id: str, lease_token: str, *, error: Mapping[str, Any]
    ) -> str:
        now = utc_now()
        with self.database.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE id=? AND status='running' AND lease_token=?",
                (job_id, lease_token),
            ).fetchone()
            if not row:
                raise RuntimeError("job lease is no longer valid")
            status = "queued" if int(row["attempts"]) < int(row["max_attempts"]) else "failed"
            conn.execute(
                "UPDATE jobs SET status=?,error_json=?,lease_owner=NULL,lease_token=NULL,"
                "lease_expires_at=NULL,updated_at=? WHERE id=?",
                (status, json_text(dict(error)), now, job_id),
            )
            conn.execute(
                "UPDATE job_attempts SET status='failed',detail_json=?,finished_at=? "
                "WHERE job_id=? AND attempt=?",
                (
                    json_text({"verified_pre_submit": True, "error": dict(error)}),
                    now, job_id, int(row["attempts"]),
                ),
            )
            conn.execute(
                "UPDATE operations SET status=?,updated_at=? WHERE id=?",
                (status, now, row["operation_id"]),
            )
            self.database.event(
                conn, row["project_id"],
                "job_pre_submit_retry" if status == "queued" else "job_failed",
                job_id, {"attempt": int(row["attempts"]), "status": status},
            )
        return status

    def resolve_reconciliation(
        self,
        job_id: str,
        *,
        status: str,
        result: Mapping[str, Any] | None = None,
        error: Mapping[str, Any] | None = None,
        requeue_verified_safe: bool = False,
    ) -> None:
        if status not in {"succeeded", "failed", "queued", "needs_human"}:
            raise ValueError(f"invalid reconciliation result {status}")
        if status == "queued" and not requeue_verified_safe:
            raise ValueError("requeue requires verified-safe evidence")
        now = utc_now()
        with self.database.transaction() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=? AND status='reconciling'", (job_id,)).fetchone()
            if not row:
                raise RuntimeError("job is not awaiting reconciliation")
            persisted = "failed" if status == "needs_human" else status
            conn.execute(
                "UPDATE jobs SET status=?,result_json=?,error_json=?,updated_at=? WHERE id=?",
                (
                    persisted, json_text(dict(result or {})) if result is not None else row["result_json"],
                    json_text(dict(error or {})) if error is not None else row["error_json"], now, job_id,
                ),
            )
            conn.execute(
                "UPDATE operations SET status=?,updated_at=? WHERE id=?",
                ("needs_human" if status == "needs_human" else persisted, now, row["operation_id"]),
            )
            self.database.event(conn, row["project_id"], "job_reconciled", job_id, {"status": status})

    def reap_expired(self, *, now_epoch: float | None = None) -> list[str]:
        threshold = time.time() if now_epoch is None else now_epoch
        now = utc_now()
        expired: list[str] = []
        with self.database.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE status='running' AND lease_expires_at IS NOT NULL AND lease_expires_at<?",
                (threshold,),
            ).fetchall()
            for row in rows:
                conn.execute(
                    "UPDATE jobs SET status='reconciling',lease_owner=NULL,lease_token=NULL,lease_expires_at=NULL,"
                    "error_json=?,updated_at=? WHERE id=?",
                    (json_text({"code": "lease_expired", "message": "worker lease expired; reconcile before retry"}), now, row["id"]),
                )
                conn.execute(
                    "UPDATE job_attempts SET status='uncertain',detail_json=?,finished_at=? WHERE job_id=? AND attempt=?",
                    (json_text({"reason": "lease_expired"}), now, row["id"], int(row["attempts"])),
                )
                expired.append(row["id"])
                self.database.event(conn, row["project_id"], "job_lease_expired", row["id"], {})
        return expired
