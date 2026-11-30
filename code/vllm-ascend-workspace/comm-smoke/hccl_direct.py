#!/usr/bin/env python3
import argparse
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # noqa: F401


def worker(rank: int, world: int, port: int, iterations: int) -> None:
    torch.npu.set_device(rank)
    dist.init_process_group(
        backend="hccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
    )

    x = torch.tensor([float(rank + 1)], device="npu")
    expected = world * (world + 1) / 2
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iterations):
        x.fill_(float(rank + 1))
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        if float(x.item()) != expected:
            raise RuntimeError(
                f"rank={rank} all_reduce mismatch: "
                f"got={x.item()} expected={expected}"
            )
    dist.barrier()
    elapsed = time.perf_counter() - t0
    print(
        f"rank={rank} result={x.item()} expected={expected} "
        f"ok=True iterations={iterations} elapsed_s={elapsed:.3f}",
        flush=True,
    )
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description="8-card Ascend HCCL all-reduce smoke test")
    parser.add_argument("--world", type=int, default=8)
    parser.add_argument("--port", type=int, default=29501)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    mp.spawn(worker, args=(args.world, args.port, args.iterations), nprocs=args.world, join=True)


if __name__ == "__main__":
    main()
