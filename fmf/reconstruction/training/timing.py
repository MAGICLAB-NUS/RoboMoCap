"""Windowed throughput and CUDA-event phase timing without per-batch synchronization."""
from contextlib import contextmanager
import time

import torch


class PerformanceMeter:
    def __init__(self, device):
        self.cuda = torch.device(device).type == 'cuda'
        self.reset()

    def reset(self):
        self.started = time.perf_counter()
        self.input_wait = 0.
        self.updates = 0
        self.seconds = {}
        self.events = []

    @contextmanager
    def measure(self, name):
        if self.cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            yield
            end.record()
            self.events.append((name, start, end))
        else:
            start = time.perf_counter()
            yield
            self.seconds[name] = self.seconds.get(name, 0.) + time.perf_counter() - start

    @contextmanager
    def exclude(self):
        start = time.perf_counter()
        yield
        self.started += time.perf_counter() - start

    def report(self):
        if self.cuda:
            torch.cuda.synchronize()
            for name, start, end in self.events:
                self.seconds[name] = self.seconds.get(name, 0.) + start.elapsed_time(end) / 1000
        elapsed = time.perf_counter() - self.started
        count = max(self.updates, 1)
        result = dict(seconds_per_update=elapsed / count, input_wait_s_per_update=self.input_wait / count,
                      input_wait_fraction=self.input_wait / max(elapsed, 1e-9))
        result.update({name + '_s_per_update': seconds / count for name, seconds in self.seconds.items()})
        self.reset()
        return result
