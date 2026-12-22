# Fix before launch: disk space
Manager's estimate: base/lens/mount each write up to 42 GB of npy + ~32 GB of raw parquet; the total is ~230 GB. `/home` has 142 GB free, `/mnt/hd` has 145 GB.
1. Write `native.npy` only for the `base` geometry. `lens` and `mount` need only `low.npy`.
2. Put the raw rollout parquet windows under `/mnt/hd/deepracer-s3-raw/` (same job/attempt folders); keep the npy arrays on `/home`. Record the raw path in corpus.json. Do not delete any data.
3. Before every job, check free space: stop the queue cleanly with a clear message and exit code if `/home` has < 40 GB or `/mnt/hd` < 25 GB free.
4. Compute the expected GB per geometry from the smoke files (frame size x count) and write it in RESULT_S3.md. After S1, use the real parquet size: the queue itself must refuse to start S3 if the projection does not fit.
5. Add tests for 1 and 3, rerun the S3 tests and the CPU smoke.
If your sandbox cannot write to /mnt/hd, test with a temporary root and leave the real path to the host launch.
Then ask again to launch the same detached queue: s1 s3 s3b s4.
