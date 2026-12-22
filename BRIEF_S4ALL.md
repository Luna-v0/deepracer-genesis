# Two additions (base s0 scored 3/39 on real bends: sim is good, 5.7 cm at 1 m, but the real pictures fail)
See `logs/s3/base_s0_real_overlay.png` (drawn by the manager's `experiments/perception/real_look/real_bend_check.py`; tidy it, it is a scratch script).
A. New arm `alldr`: paint + floor + sensor combined on every training batch, on the base corpus, 3 seeds. Then `alldr_geo`: the same plus the lens AND mount corpora mixed with base in equal parts, 3 seeds.
   Reason: base has no colour variation at all, and one trick at a time may not be enough. The older pilot (21/39) trained on corpus frames that were repainted toward the real look.
   Order matters: paint/floor need clean part labels first, sensor last. Test it.
B. Real score: many frames have the bend starting at about 2 m, where W4 ends, so "straight" can be right. Keep the old far-label score unchanged, and ADD, for every finished and future model, an offline scorer:
   (1) score against `bend_near`; (2) count of answers OPPOSITE to the far label (wrong for either label); (3) an overlay sheet of predicted points on the real frames, cropped below row 130.
   Also a point-level check: click-free if possible, detect the yellow centre dashes in the real frames by colour, project them to the ground with GroundCamera, and report the lateral error of the predicted points where dashes exist. Show the detected dashes on the sheet so a person can check them.
   Say how many frames each score uses. Fit no threshold on these 39 frames.
Queue A behind the running queues (wait for the previous queue process by PID, then the lock). The running camera queue (see logs/s3/queue.pid) and the waiting s4q must not be changed; the modules are re-read for every new job, so keep all existing arms and stages behaving identically, and test that.
Do not commit. Ask before launching. Update RESULT_S3.md.
