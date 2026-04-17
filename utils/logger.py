import os
import pprint
import shutil
import tempfile
import uuid
from collections.abc import Mapping
from typing import Any

from torch.utils.tensorboard import SummaryWriter

class _SafeTemporaryDirectory:
    # W&B creates short-lived temp directories for its local service.
    # In sandboxed Windows runs, the stdlib TemporaryDirectory can create temp
    # paths that child processes cannot write into, so we build directories
    # ourselves under the configured temp root and ignore cleanup failures.
    def __init__(self, suffix=None, prefix=None, dir=None, ignore_cleanup_errors=True):
        self._ignore_cleanup_errors = ignore_cleanup_errors
        root = os.path.abspath(dir or tempfile.gettempdir())
        prefix = prefix or 'tmp'
        suffix = suffix or ''

        while True:
            candidate = os.path.join(root, f'{prefix}{uuid.uuid4().hex}{suffix}')
            if not os.path.exists(candidate):
                os.makedirs(candidate, exist_ok=False)
                self.name = candidate
                break

    def __enter__(self):
        return self.name

    def __exit__(self, exc_type, exc, tb):
        self.cleanup()

    def cleanup(self):
        try:
            shutil.rmtree(self.name, ignore_errors=self._ignore_cleanup_errors)
        except PermissionError:
            return None


tempfile.TemporaryDirectory = _SafeTemporaryDirectory

try:
    import wandb
except Exception:
    wandb = None


class Logger:
    def __init__(self, log_file: str):
        self.log_file = log_file

    def log_print(self, value: str | object) -> None:
        with open(self.log_file, 'a') as log_handle:
            if isinstance(value, str):
                print(value)
                log_handle.write(f'{value}\n')
            else:
                pprint.pprint(value)
                pprint.pprint(value, log_handle)

    def title(self, text: str) -> None:
        self.log_print('-' * 40)
        self.log_print(text)
        self.log_print('-' * 40)


class ExperimentTracker:
    def __init__(self, writer: SummaryWriter | None, wandb_run: Any = None):
        self.writer = writer
        self.wandb_run = wandb_run
        self.tensorboard_dir = getattr(writer, 'log_dir', None)

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        scalar = float(value)
        if self.writer is not None:
            self.writer.add_scalar(tag, scalar, step)
        if self.wandb_run is not None:
            self.wandb_run.log({tag: scalar}, step=step)

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        scalars = {tag: float(value) for tag, value in metrics.items()}
        if self.writer is not None:
            for tag, value in scalars.items():
                self.writer.add_scalar(tag, value, step)
        if self.wandb_run is not None and scalars:
            self.wandb_run.log(scalars, step=step)

    def add_text(self, tag: str, text: str, step: int) -> None:
        if self.writer is not None:
            self.writer.add_text(tag, text, step)
        if self.wandb_run is not None:
            self.wandb_run.summary[tag] = text

    def flush(self) -> None:
        if self.writer is not None:
            self.writer.flush()

    def close(self) -> None:
        self.flush()
        if self.writer is not None:
            self.writer.close()
        if self.wandb_run is not None:
            self.wandb_run.finish()
