# Scoring export

One folder per recording (one fish, one camera side, one light period), named `<fish>_d<day>_<side>_<repetition>`.
The analysis reads the columns below; gray values are 0 (black) to 255 (white).

**meta.json**: `fish`, `day`, `side`, `rep`, `video_ID`, `pi` (recording unit).

**frames.csv**, one row per video frame

| Column | Meaning |
|---|---|
| `frame` | frame number in the video |
| `white_up`, `black_up` | mean gray value of the white and the black reference |
| `light` | light on |
| `movement` | fast movement of the fish |
| `kNN_x`, `kNN_y` | keypoint NN in the crop of the aquarium (px) |
| `kNN_src` | origin of the position: a model, or filled (`copy`, `lk`, `procrustes`) |

Keypoints: 01 eye, 02 inner corner of the mouth, 03 operculum, 04 rostral base of the dorsal fin, 05 forehead, 06 upper
lip, 07 lower lip, 08 and 09 rostral and caudal end of the interopercle, 10 rostral base of the pelvic fin, 11 caudal base
of the anal fin, 12 peduncle, 13 caudal base of the dorsal fin.

**rois.csv**, one row per frame and scored box on the flank

| Column | Meaning |
|---|---|
| `frame`, `roi` | frame number, name of the box position |
| `type` | `stripe`, `bar`, `inter` (stripe row on a bar), `no_marking` (flank control) |
| `field`, `grid` | field of the grid, and column and row in it (`c-1_r-3`) |
| `x0`, `y0`, `x1`, `y1` | box in the flank crop (px) |
| `mean` | mean gray value |
| `widened` | 1 = a stripe box narrower than 12 px that was widened to 12 px; else 0 |
| `pos_flag` | rule by which the position is left out; empty if it is used |

**face.csv**, one row per frame

| Column | Meaning |
|---|---|
| `iris`, `eyebar` | mean gray value of the iris and the lachrymal stripe |
| `internal_eyebar`, `iris_outside_eyebar` | intraorbital stripe, rest of the iris |
| `pupil_x`, `pupil_y`, `pupil_r` | pupil in the fish crop (px) |
| `ell_x`, `ell_y`, `ell_a`, `ell_b`, `ell_theta` | ellipse fitted to the pupil |
