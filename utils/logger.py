import pprint
from collections.abc import Mapping
from typing import Any

from torch.utils.tensorboard import SummaryWriter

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
