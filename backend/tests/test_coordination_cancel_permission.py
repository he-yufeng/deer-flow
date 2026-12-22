import pytest
from deerflow_extension_api.agent_runs import AgentRunError

from app.gateway.coordination_workers import CoordinationWorkers
from deerflow.persistence.coordination.model import TaskStatus


class StubRepo:
    def __init__(self, status):
        self.task = {"status": status, "execution_epoch": 3}
        self.request_cancel_calls = 0

    async def request_cancel(self, owner, task_id, expected_revision):
        self.request_cancel_calls += 1
        return self.task


class StubRuns:
    def __init__(self, permissions):
        self._permissions = permissions

    def capture_authority(self):
        if self._permissions is None:
            return None
        return {"token_version": 1, "source": "session", "permissions": sorted(self._permissions)}


@pytest.mark.parametrize("status", [TaskStatus.QUEUED, TaskStatus.RUNNING, "waiting_for_clarification"])
@pytest.mark.asyncio
async def test_cancel_without_runs_cancel_never_commits_fence(status):
    repo = StubRepo(status)
    service = CoordinationWorkers(repo, host=None)
    runs = StubRuns({"runs:create", "runs:read", "threads:read", "threads:write"})

    with pytest.raises(AgentRunError) as excinfo:
        await service.cancel(runs, "owner", "task-1", 7)

    assert excinfo.value.status_code == 403
    assert repo.request_cancel_calls == 0


@pytest.mark.asyncio
async def test_cancel_without_restorable_authority_fails_closed():
    repo = StubRepo(TaskStatus.QUEUED)
    service = CoordinationWorkers(repo, host=None)

    with pytest.raises(AgentRunError) as excinfo:
        await service.cancel(StubRuns(None), "owner", "task-1", 7)

    assert excinfo.value.status_code == 403
    assert repo.request_cancel_calls == 0


@pytest.mark.asyncio
async def test_cancel_with_permission_keeps_idempotent_read():
    repo = StubRepo(TaskStatus.CANCELLED)
    service = CoordinationWorkers(repo, host=None)
    runs = StubRuns({"runs:read", "runs:cancel"})

    task = await service.cancel(runs, "owner", "task-1", 7)

    assert task["status"] == TaskStatus.CANCELLED
    assert repo.request_cancel_calls == 1
