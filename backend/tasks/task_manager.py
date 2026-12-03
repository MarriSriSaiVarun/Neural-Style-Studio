import uuid
import time
import threading
import logging
from typing import Dict, Optional
from collections import OrderedDict

from tasks.task_status import TaskStatus, TaskState
from core.style_transfer import StyleTransferParams, execute_style_transfer

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))
from config import Config

logger = logging.getLogger(__name__)


class TaskManager:
    def __init__(self, max_concurrent: int = Config.MAX_CONCURRENT_TASKS):
        self._tasks: OrderedDict[str, TaskStatus] = OrderedDict()
        self._lock = threading.Lock()
        self._semaphore = threading.Semaphore(max_concurrent)
        self._threads: Dict[str, threading.Thread] = {}

    def submit_task(self, params: StyleTransferParams) -> str:
        task_id = str(uuid.uuid4())
        status = TaskStatus(
            task_id=task_id,
            total_iterations=params.num_iterations,
        )

        with self._lock:
            self._tasks[task_id] = status
            self._cleanup_old_tasks()

        thread = threading.Thread(
            target=self._execute_task,
            args=(task_id, params),
            daemon=True,
        )
        self._threads[task_id] = thread
        thread.start()

        return task_id

    def _execute_task(self, task_id: str, params: StyleTransferParams) -> None:
        status = self._tasks[task_id]

        self._semaphore.acquire()
        try:
            with self._lock:
                status.state = TaskState.PROCESSING
                status.started_at = time.time()

            def progress_callback(current, total, loss_dict):
                with self._lock:
                    status.current_iteration = current
                    status.progress = min(current / max(total, 1), 1.0)
                    status.losses = {
                        k: v for k, v in loss_dict.items()
                        if isinstance(v, (int, float))
                    }

            result_path = execute_style_transfer(params, progress_callback)

            with self._lock:
                status.state = TaskState.COMPLETED
                status.progress = 1.0
                status.result_path = result_path
                status.completed_at = time.time()

        except Exception as e:
            logger.exception(f"Task {task_id} failed")
            with self._lock:
                status.state = TaskState.FAILED
                status.error_message = str(e)
                status.completed_at = time.time()

        finally:
            self._semaphore.release()

    def get_status(self, task_id: str) -> Optional[TaskStatus]:
        with self._lock:
            return self._tasks.get(task_id)

    def cancel_task(self, task_id: str) -> bool:
        with self._lock:
            status = self._tasks.get(task_id)
            if status and status.state in (TaskState.PENDING, TaskState.PROCESSING):
                status.state = TaskState.CANCELLED
                status.completed_at = time.time()
                return True
            return False

    def _cleanup_old_tasks(self) -> None:
        now = time.time()
        expired = [
            tid for tid, status in self._tasks.items()
            if status.completed_at and (now - status.completed_at) > Config.TASK_RESULT_TTL
        ]
        for tid in expired:
            del self._tasks[tid]
            self._threads.pop(tid, None)


task_manager = TaskManager()
