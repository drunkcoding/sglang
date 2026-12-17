"""Local reference utilization on GPU 0, for context only."""

import json
import os
from pathlib import Path

import torch

from cb_probe import Meter


def main():
    torch.cuda.set_device(0)
    meter = Meter(0)
    a, b, c = [
        torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16) for _ in range(3)
    ]
    with (Path(os.environ["CB_OUT"]) / "references.jsonl").open("x") as file:
        for name, fn, count in [
            ("copy", lambda: c.copy_(a), 256),
            ("bf16", lambda: torch.mm(a, b, out=c), 24),
        ]:
            for _ in range(4):
                fn()
            torch.cuda.synchronize()
            for _ in range(5):
                meter.start()
                for _ in range(count):
                    fn()
                torch.cuda.synchronize()
                print(json.dumps(dict(kind=name, **meter.stop())), file=file)


if __name__ == "__main__":
    main()
