"""GPU power sampling through NVML in a background thread."""
from __future__ import annotations

import threading
import time
from typing import Any


class NvmlPowerMonitor:
    """Context manager that samples the power draw of one GPU every ``interval_ms`` milliseconds."""

    def __init__(
        self,
        gpu_id: int = 0,
        interval_ms: int = 100,
    ) -> None:
        self.gpu_id = gpu_id
        self.interval_ms = interval_ms
        self.samples: list[dict] = []
        self.stderr_text = ""
        self.thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._pynvml: Any | None = None
        self._handle: Any | None = None

    def __enter__(self) -> "NvmlPowerMonitor":
        import pynvml  # type: ignore

        self._pynvml = pynvml
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(int(self.gpu_id))
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001
        self.stop()

    def _reader(self) -> None:
        assert self._pynvml is not None
        assert self._handle is not None
        interval_sec = max(float(self.interval_ms) / 1000.0, 0.001)
        while not self._stop.is_set():
            monotonic_ts = time.monotonic()
            wall_ts = time.time()
            try:
                power_mw = int(self._pynvml.nvmlDeviceGetPowerUsage(self._handle))
                self.samples.append(
                    {
                        "timestamp": monotonic_ts,
                        "timestamp_monotonic": monotonic_ts,
                        "timestamp_wall": wall_ts,
                        "power_w": power_mw / 1000.0,
                        "power_mw": power_mw,
                        "gpu_id": self.gpu_id,
                        "raw": str(power_mw),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                self.stderr_text = f"{self.stderr_text}\n{exc}".strip()
            self._stop.wait(interval_sec)

    def stop(self) -> None:
        self._stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
