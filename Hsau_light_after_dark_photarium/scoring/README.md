# Scoring

Turns the raw videos into the gray values of the stripe, bars, lachrymal stripe (`eyebar`), iris and flank control in
every frame.

## Setup

    conda env create -f environment.yml
    conda activate melanic_scoring

Put the two DeepLabCut models in `models/dlc/`, or give their folder with `--models`. DeepLabCut uses a graphics card by
itself if there is one, else the processor.

## Use

On a computer, Windows or Linux:

    python scripts/1_cut.py RAW.mp4 IEB00811_d1_left cuts      # one video per light onset, without re-encoding
    python scripts/2_score.py cuts/*.mp4 --out export

Scoring takes about 25 min per recording on a CPU. Finished recordings are skipped when the command is run again.

On a Slurm cluster, the same two programs, one task per raw file (`list.csv`: `name,path` per line):

    sbatch --account=ACCOUNT --partition=PARTITION --array=1-$(wc -l < list.csv) cluster/score_array.sh list.csv export models/dlc

Settings are in `config.yaml`; `recordings.csv` lists the recordings and their raw files; `reference_boxes.csv` holds the
boxes drawn by hand where a tag was hidden.

## Steps

| step | module |
|---|---|
| aquarium and gray cards from the ArUco tags | `step1_references.py` |
| card values, optical flow, light, movement; DeepLabCut | `recording.py` |
| keypoints: two models combined, jumps removed, gaps filled | `step2_keypoints.py` |
| crops leveled along the eye-peduncle axis, head left | `step3_crops.py` |
| position of the mid-lateral stripe | `step4_stripe_position.py` |
| boxes on stripe, bars and flank control | `step5_flank_boxes.py`, `flank_geometry.json` |
| pupil, iris, lachrymal stripe | `step6_eye.py` |

## Another species or setup

`config.yaml` says at the top which settings to change. The two keypoint models were trained with DeepLabCut on separate
sets of images. `model_building/make_shape_model.py` makes the shape model from scored keypoints; it is not needed to
repeat our scoring.

## Output (one folder per recording)

Gray values are 0-255, uncalibrated; positions are in pixels.

`frames.csv`, one row per frame:
- `black_up` ... `grey_right`: reference cards. `flow`, `flow_dx`, `flow_dy`: mean optical flow. `light`, `movement`: lit
  frame, high movement.
- `crop`: flank crop (`regular`, `predicted` = a corner comes from the shape model, else why there is none).
- `stripe_line`: how the stripe was located (`template`, `dark_row`, `expected`; see `step5_flank_boxes.stripe_line`).
- `implausible_keypoints`: keypoints that do not fit the fish's shape.
- `k01_x`, `k01_y`, `k01_src`, `k01_fill` ... `k13_*`: keypoints in the aquarium, where each comes from (`model1`,
  `model2`, `copy`, `lk` = tracked, `procrustes` = shape model) and, if copied or tracked, from how many frames away.

`rois.csv`, one row per box: `roi`, `type` (`stripe`; `inter` = stripe row on a bar; `bar`; `no_marking` = flank control),
`field`, `grid` (row), corners in the flank crop, `mean`, `widened` (1 = a narrow stripe box that was widened), and `pos_flag` (`front_field`, `rear_strip`: boxes at the ends
of the flank that the analysis leaves out).

`face.csv`, one row per frame: `iris`, `iris_outside_eyebar`, `internal_eyebar`, `eyebar`, `eyebar_angle`, `pupil`, pupil
circle and ellipse in the whole-fish crop, and `status`: `ok`, or why there is no pupil (`pupil_rim_incomplete` = too
little of the pupil's rim visible, `eye_at_crop_edge`, `no_pupil_place` = misplaced keypoints, `pupil_far_from_eye` =
the pupil found lies too far from the eye keypoint, `no_pupil_size` = no pupil size for the recording), or `missing` =
no whole-fish crop.

`rois_not_scored.csv`, one row per box that was not scored in a frame: `roi` and `reason`.
- `field_past_body_end`, `field_past_crop_edge`, `field_without_stripe_line`: the box's field does not fit on the flank.
- `no_room`: a bar box with less than the minimum height between the dorsal (ventral) limit or the body's edge and the
  stripe zone; a flank-control box for which no place of the minimum size is free.
- `no_free_area`: a flank-control box with no free pixel in its search area.
- `off_body`: the box would reach outside the body's outline.
- `occupied`: the box would lie on another box.

`meta.json`: recording, models and the number of boxes not scored, by reason.
