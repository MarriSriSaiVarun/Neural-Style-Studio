from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import time


class TaskState(Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TaskStatus:
    task_id: str
    state: TaskState = TaskState.PENDING
    progress: float = 0.0
    current_iteration: int = 0
    total_iterations: int = 0
    losses: Dict[str, float] = field(default_factory=dict)
    result_path: Optional[str] = None
    error_message: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "state": self.state.value,
            "progress": round(self.progress, 4),
            "current_iteration": self.current_iteration,
            "total_iterations": self.total_iterations,
            "losses": self.losses,
            "result_url": f"/api/results/{self.task_id}" if self.result_path else None,
            "error": self.error_message,
            "elapsed_seconds": self._elapsed(),
        }

    def _elapsed(self) -> Optional[float]:
        if self.started_at is None:
            return None
        end = self.completed_at or time.time()
        return round(end - self.started_at, 1)
