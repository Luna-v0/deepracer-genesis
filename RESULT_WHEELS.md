# S2f: fixed wheel speeds, ready to start

Not started. `experiments/campaign/s2f.queue` holds 56 jobs: five arms at 1.0 and 1.5 m/s (A4, 5 seeds), then F-cam-noisy and F-cam-speed at 2.0 m/s (3 seeds).
This worktree is 6c81722 plus the library change from `wt/fix-wheels` (uncommitted). Every job trains and evaluates with `wheel_speeds="rolling"`.

Start it from this folder when the GPU is free:

```
setsid -f experiments/campaign/run_queue.sh experiments/campaign/s2f.queue > logs/campaign/s2f_queue.log 2>&1 < /dev/null
```

The lock file is per worktree (`logs/campaign/gpu.lock`), so it does not see a queue in `wt/campaign`. Only `gpu_guard` does, and only while a job holds more than 1 GB.
`mkdir -p logs/campaign` first if the folder is missing.

## CPU runs

Six training runs in parallel, one thread each, took 9.4-10.2 minutes of training per run, plus the evaluations. `experiments/corner_train.py ARM SPEED SEED --plant library` runs one.
The GPU queue averaged 3.1 minutes per run, one at a time. CPU and GPU results are close but not identical, so do not mix them within one comparison.

First results with the library fix, seed 0, held-out, DR on:

| Arm | 1.0 m/s | 1.5 m/s | 2.0 m/s |
|---|---:|---:|---:|
| F-full | 97 % | - | - |
| F-cam-speed | 97 % | 95 % | 82 % |
| F-cam-noisy | - | 95 % | 90 % |
