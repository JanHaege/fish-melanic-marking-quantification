# Colour change of *Haplochromis sauvagei* after light onset: analysis

Computes the statistics (Table S2) and the figures from the export of the video scoring.

## Install

```
conda env create -f environment.yml
conda activate fish_marking_analysis
```

## Data

From the data record, set by environment variables:

| Variable | Content | Default |
|---|---|---|
| `MARKING_EXPORT` | scoring export, one folder per recording (`EXPORT_FORMAT.md`) | `data/export` |
| `MARKING_VIDEO` | video of the recording in Fig. 2 and Movie 1 | `data/IEB00808_d4_right_rep3.mp4` |
| `MARKING_OUTPUTS` | output folder | `outputs` |

`inputs/` holds the small files that are not in the export: fish list, photos, calibration readings, drawings.

## Run

```
python run_all.py
```

runs everything in this order (the names of the steps are in `run_all.py`, one log per step in `outputs/logs/`):

| File | What it does | Writes to `outputs/` |
|---|---|---|
| `processing/step1_traces.py` | one smoothed trace per recording and marking, as it is and relative to the flank control; depth of the fish | `processed_data/`: `sides`, `side_qc`, `frames`, `frames_ref`, `thresholds`, `thresholds_ref`, `group_mean_ref`, `depth` |
| `processing/step2_change_episodes.py` | first change episode of every trace | `processed_data/`: `episodes`, `episodes_ref` |
| `processing/step3_phases_and_coupling.py` | phases of the average trace, coupling between the markings, and their tests | `processed_data/phases`, `tables/`: `phases`, `coupling`, `coupling_windows` |
| `stats/step4_tests_and_table_S2.py` | all other tests, then Table S2 | `tables/Table_S2.xlsx`, one table per group of tests, `processed_data/`: `paling`, `movement_thresholds` |
| `figures/figure_2_exemplary_response.py` | Fig. 2 | `figures/` |
| `figures/figure_3_change_episodes.py` | Fig. 3 | `figures/` |
| `figures/figure_4_phases.py` | Fig. 4 | `figures/` |
| `figures/figure_5_and_S10_coupling.py` | Figs 5 and S10 | `figures/` |
| `figures/figures_S1_to_S6.py` | Figs S1, S3, S5, S6 (S4 and panel A of S3: `figures_from_video.py`, see below) | `figures/` |
| `figures/figures_S7_to_S11.py` | Figs S7, S8, S9, S11 (S10: with Fig. 5) | `figures/` |
| `stats/step5_sensitivity.py` | steps 1 to 4 again on subsets of the data | `tables/sensitivity.xlsx`, `sensitivity/` |
| `stats/step6_numbers_in_text.py` | numbers quoted in the text that are not in Table S2 or a figure | `tables/numbers_in_text.csv` |

Helpers: `config.py` (paths and settings), `processing/read_export.py` (reads the scoring export),
`stats/significance_tests.py` (the tests and their rows in Table S2), `figures/plot_style.py` (colours, fonts, shared
drawings).

Step 5 takes longest; `python run_all.py --to figure_S11` leaves it out. `--from` and `--to` run a part,
`--only figure_S5` a single step.

## Figures drawn from the videos

`figures/figures_from_video.py` draws Fig. 1F, Fig. S3A, Fig. S4 and Movie 1; `tools/prepare_input_images.py` rebuilds the
pictures and tables in `inputs/` (its last part, `paling_floor_inputs`, needs a finished run). Both need the recordings as
lossless videos (`MARKING_CUTS`) and the scoring code (`MARKING_SCORING`, its folder; its environment): they repeat its
crops. Movie 1 needs only `MARKING_VIDEO`, a finished run and ffmpeg.

```
python run_all.py --only figure_1F figure_S3A figure_S4 movie_1
python tools/prepare_input_images.py
```

License: MIT.
