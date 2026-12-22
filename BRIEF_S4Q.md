# Add: colour quantisation of the input (professor's idea, N12a)
Background: `/home/lunav0/.SecretProjects/reports/2026-12-20_cnn_ideas/REPORT.md` section 1.
Two new arms on the existing `base` corpus (no new rendering), 3 seeds each, same recipe, steps and seeds as `base` (the control):
- `poster4`: every RGB channel reduced to 4 evenly spaced levels.
- `gray`: luminance, repeated over 3 channels so the network shape stays the same.
IMPORTANT: this is a preprocessing step, not an augmentation. Apply the same transform in training, held-out scoring AND the 39 real bend frames
(today `evaluate` and `real_bends` pass "base", and the low-resolution path in `real_bends` uses `read_bends` directly). Write the transform name into the checkpoint/metrics.
Order: resize first, then quantise. Use one shared function and test it: output levels, train/eval/real all use it, existing arms unchanged.
Save a PNG with one sim frame and one real track frame (no people in it) side by side: original, poster4, gray.
Add stage `s4q` to the queue code. The detached queue (s1 s3 s3b s4) is already waiting and must not be stopped or duplicated: do not change behaviour of its stages.
Ask to launch `s4q` as a second detached queue waiting on the same GPU lock. It needs the finished `base` corpus: if that is missing when it gets the lock, exit with a clear message.
Also state in RESULT_S3.md how it will be judged: same S4 rule (real bends +3 of 39 in all 3 seeds and sim lateral MAE rise < 1 cm).
