# Demo video: two networks sharing one systolic array

An animated walkthrough of ChiliTPU on the Zybo Z7-20 (Zynq-7020): the Arm core loads two
networks into the TPU, they run side by side, and the scores come back to the Arm.

| File | What it is |
|---|---|
| `chilliTPU_two_networks.mp4` | The video, 1920 × 1080, 30 fps, 112 s. |
| `chilliTPU_two_networks_720p.mp4` | The same video at 1280 × 720, under 10 MB: small enough to upload to GitHub so it plays inline. |
| `chilliTPU_two_networks.html` | The same animation as a web page, with play/pause, a scrubber and speed control. |
| `chilliTPU_cover.png` | The title frame, for use as a thumbnail (for example on LinkedIn). |

GitHub does not play an MP4 that is stored in the repo; it offers a download. The root README
plays the 720p copy, which was uploaded through GitHub's editor (the 10 MB limit applies there).
GitHub shows the HTML as source code. To watch it, download the file and open it in a browser.

## What it shows

1. **0–61 s: two LeNet-5s.** Network A classifies a 7 and network B a 2. They run in Mode 1
   (equal split, 2 + 2 slices) and then Mode 2 (dynamic split). Two identical networks always
   have the same work left, so Mode 2 also picks 2 + 2 and takes the same 15,662 cycles.
2. **61–103 s: uneven work.** Network B becomes the 4-layer test mix (`n_multi_tile`, `tall_m`,
   `fc_like`, `k_gt_rows_n_gt_cols`, shown as wide, tall, fc and deep). In Mode 2 the split moves
   7 times: 3 + 1, 1 + 3 and back, and A takes every slice once B is done.
3. **103–112 s: summary.**

The video calls the hardware's mode 2 (equal) "Mode 1" and mode 3 (dynamic) "Mode 2".

## Where the numbers come from

- **Scores:** the bit-exact INT8 model on MNIST test images 0 and 1. The board matches it bit for bit.
- **Cycle totals for two LeNet-5s:** [results/board/ours.log](../../board/ours.log) and [results/board/paper.log](../../board/paper.log).
- **Cycle totals for LeNet-5 + layer mix:** [results/m4.md](../../m4.md).
- **When each layer runs and when the split changes, inside a run:** the event model in
  `scripts/tpu_video_sched.py`, stretched to the measured total. It is approximate.

## Rebuild

Both outputs come from `scripts/tpu_video.py`. The HTML page is filled in from
`scripts/tpu_video_template.html`.

```bash
python3 scripts/tpu_video.py --html     # the web page, in about a second
python3 scripts/tpu_video.py --still 30 # one PNG at t = 30 s, to check the layout
                                        # (the cover is --still 1, renamed)
python3 scripts/tpu_video.py            # both MP4s, about 7 minutes
```

The MP4 needs:

- macOS: the encoder is `scripts/frames_to_mp4.swift`, which uses AVFoundation.
- `rsvg-convert`, from `brew install librsvg`.
- The fonts Instrument Serif and Instrument Sans, both from Google Fonts under the OFL.

The HTML page loads the same fonts from Google Fonts.
