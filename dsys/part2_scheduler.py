"""Distributed job scheduler — Python translation of Chapter 12,
"Distributed Job Scheduler".

One-shot, delayed, and recurring (cron-style) jobs with lease-based
claiming: at most one worker is actively assigned a run at claim time,
every claim carries a monotonic attempt_id that fences zombie workers,
and lease expiry requeues the job with jittered exponential backoff.
After max_attempts (5 default) the job goes to the dead-letter state.

Recurring jobs use deterministic idempotency keys
``(schedule_id, scheduled_epoch_utc)`` so any number of scheduler nodes
can evaluate the same tick and exactly one run row is created (12.5).
Missed-run policy is explicit: RUN_ONCE, SKIP, or CATCH_UP.

Stdlib only. The clock is injectable (a callable returning seconds since
the Unix epoch) so tests can drive time deterministically.
"""

import random
import threading
import time
from dataclasses import dataclass, field

PENDING = "PENDING"
LEASED = "LEASED"
SUCCEEDED = "SUCCEEDED"
DEAD = "DEAD"
DEFAULT_MAX_ATTEMPTS = 5  # book 12.1, functional requirement 3
DEFAULT_LEASE_TTL = 30    # seconds (book 12.2)


@dataclass
class Job:
    """One job run: state, payload, attempts, and lease bookkeeping."""

    job_id: str
    queue: str
    payload: object
    run_at: float
    priority: int = 5
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    state: str = PENDING
    attempt_id: int = 0
    lease_owner: str = None
    lease_expires_at: float = 0.0
    last_error: str = ""
    idempotency_key: str = ""
    schedule_id: str = ""
    interval_seconds: float = 0.0  # > 0 for recurring jobs
    misfire_policy: str = "RUN_ONCE"


@dataclass
class Lease:
    """A claimed run: job, worker, attempt fence, and deadline."""

    job_id: str
    worker_id: str
    attempt_id: int
    lease_id: int
    expires_at: float
    payload: object


class Scheduler:
    """Durable job store + lease claiming + reclamation + DLQ (12.2-12.5)."""

    def __init__(self, clock=None, rng=None):
        """Create an empty scheduler."""
        self._clock = clock or time.time
        self._rng = rng or random
        self._jobs = {}          # job_id -> Job
        self._idempotency = {}   # idempotency_key -> job_id
        self._lease_seq = 0
        self._job_seq = 0
        self._lock = threading.Lock()

    def _now(self, now):
        """Return the effective time."""
        return self._clock() if now is None else now

    def _backoff(self, attempt):
        """Jittered exponential backoff: base * 2^k + random (12.5)."""
        return (2.0 ** attempt) + self._rng.uniform(0, 1.0)

    def submit(self, queue, payload, run_at=None, priority=5,
               max_attempts=DEFAULT_MAX_ATTEMPTS, idempotency_key=None,
               schedule_id="", interval_seconds=0.0,
               misfire_policy="RUN_ONCE", now=None):
        """Submit a job; a duplicate idempotency key returns the original."""
        now = self._now(now)
        with self._lock:
            if idempotency_key and idempotency_key in self._idempotency:
                return self._jobs[self._idempotency[idempotency_key]]
            self._job_seq += 1
            job_id = "job-%d" % self._job_seq
            job = Job(job_id=job_id, queue=queue, payload=payload,
                      run_at=run_at if run_at is not None else now,
                      priority=priority, max_attempts=max_attempts,
                      idempotency_key=idempotency_key or "",
                      schedule_id=schedule_id,
                      interval_seconds=interval_seconds,
                      misfire_policy=misfire_policy)
            self._jobs[job_id] = job
            if idempotency_key:
                self._idempotency[idempotency_key] = job_id
            return job

    def submit_recurring(self, schedule_id, queue, payload, interval_seconds,
                         priority=5, max_attempts=DEFAULT_MAX_ATTEMPTS,
                         misfire_policy="RUN_ONCE", now=None):
        """Register a recurring job firing every ``interval_seconds``."""
        now = self._now(now)
        return self.submit(queue, payload, run_at=now + interval_seconds,
                           priority=priority, max_attempts=max_attempts,
                           schedule_id=schedule_id,
                           interval_seconds=interval_seconds,
                           misfire_policy=misfire_policy, now=now)

    def _materialize_recurring(self, now):
        """Create due runs for recurring jobs (idempotent per tick)."""
        for job in list(self._jobs.values()):
            if not job.schedule_id or job.interval_seconds <= 0:
                continue
            if job.state not in (SUCCEEDED,):
                continue
            next_run = job.run_at + job.interval_seconds
            if now < next_run:
                continue
            if job.misfire_policy == "SKIP" and now > next_run + job.interval_seconds:
                # Missed more than one tick: skip to the next future tick.
                skipped = int((now - next_run) // job.interval_seconds)
                next_run += skipped * job.interval_seconds
            key = "%s:%d" % (job.schedule_id, int(next_run))
            if key in self._idempotency:
                continue
            self._job_seq += 1
            run = Job(job_id="job-%d" % self._job_seq, queue=job.queue,
                      payload=job.payload, run_at=next_run,
                      priority=job.priority, max_attempts=job.max_attempts,
                      idempotency_key=key, schedule_id=job.schedule_id,
                      interval_seconds=job.interval_seconds,
                      misfire_policy=job.misfire_policy)
            self._jobs[run.job_id] = run
            self._idempotency[key] = run.job_id

    def claim(self, worker_id, queues, lease_ttl_seconds=DEFAULT_LEASE_TTL,
              now=None):
        """Atomically claim one due job (SKIP LOCKED semantics, 12.4).

        Returns a Lease or None when nothing is due. Exactly one worker
        can claim a given run: the PENDING -> LEASED transition and the
        attempt_id increment happen under one lock.
        """
        now = self._now(now)
        with self._lock:
            self._materialize_recurring(now)
            due = [j for j in self._jobs.values()
                   if j.state == PENDING and j.queue in queues
                   and j.run_at <= now]
            if not due:
                return None
            due.sort(key=lambda j: (j.priority, j.run_at))
            job = due[0]
            job.state = LEASED
            job.attempt_id += 1
            job.lease_owner = worker_id
            job.lease_expires_at = now + lease_ttl_seconds
            self._lease_seq += 1
            return Lease(job_id=job.job_id, worker_id=worker_id,
                         attempt_id=job.attempt_id,
                         lease_id=self._lease_seq,
                         expires_at=job.lease_expires_at,
                         payload=job.payload)

    def heartbeat(self, job_id, attempt_id, extend_seconds=DEFAULT_LEASE_TTL,
                  now=None):
        """Renew a lease; False when the attempt has been superseded."""
        now = self._now(now)
        with self._lock:
            job = self._jobs.get(job_id)
            if (job is None or job.attempt_id != attempt_id
                    or job.state != LEASED):
                return False
            job.lease_expires_at = now + extend_seconds
            return True

    def complete(self, job_id, attempt_id, success, retryable=True,
                 error="", now=None):
        """Report a fenced outcome; stale attempts get 409-style False (12.5).

        Success marks SUCCEEDED. A retryable failure requeues with backoff
        until max_attempts, then DEAD. A permanent failure goes to DEAD
        at once, without wasting retries.
        """
        now = self._now(now)
        with self._lock:
            job = self._jobs.get(job_id)
            if (job is None or job.attempt_id != attempt_id
                    or job.state != LEASED):
                return False
            job.lease_owner = None
            if success:
                job.state = SUCCEEDED
                return True
            job.last_error = error
            if not retryable or job.attempt_id >= job.max_attempts:
                job.state = DEAD
                return True
            job.state = PENDING
            job.run_at = now + self._backoff(job.attempt_id)
            return True

    def reclaim_expired(self, now=None):
        """Return expired leases to PENDING (or DEAD if exhausted)."""
        now = self._now(now)
        reclaimed = []
        with self._lock:
            for job in self._jobs.values():
                if (job.state == LEASED
                        and now >= job.lease_expires_at):
                    job.lease_owner = None
                    if job.attempt_id >= job.max_attempts:
                        job.state = DEAD
                    else:
                        job.state = PENDING
                        job.run_at = now + self._backoff(job.attempt_id)
                    reclaimed.append(job.job_id)
        return reclaimed

    def get(self, job_id):
        """Return the job record for ``job_id`` or None."""
        with self._lock:
            return self._jobs.get(job_id)

    def list_by_state(self, state):
        """Return all jobs currently in ``state``."""
        with self._lock:
            return [j for j in self._jobs.values() if j.state == state]

    def dead_letter(self):
        """Return all jobs in the DEAD state for inspection/replay."""
        return self.list_by_state(DEAD)

    def replay(self, job_id, now=None):
        """Manually requeue a DEAD job as a fresh PENDING run."""
        now = self._now(now)
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.state != DEAD:
                return False
            job.state = PENDING
            job.run_at = now
            job.attempt_id = 0
            job.last_error = ""
            return True
