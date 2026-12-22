# Color change of *Haplochromis sauvagei* after light onset

| Folder | What it does | Needs |
|---|---|---|
| `recording/` | records the fish and switches the light | Raspberry Pi, two cameras |
| `scoring/` | raw videos -> gray values of every marking in every frame | raw videos or cuts, keypoint models |
| `analysis/` | gray values -> statistics (Table S2), figures, Movie 1 | scoring export |

Each folder has its own README with installation and commands. Videos, keypoint models and the scoring export are in the data record.

**To repeat the statistics and figures,** only `analysis/` and the scoring export are needed:

    cd analysis
    conda env create -f environment.yml
    conda activate fish_marking_analysis
    python run_all.py

Before `python run_all.py`, unpack `scoring_results.tgz` from the data record and either move the folder `scoring_results` to
`analysis/data/export` or set the environment variable `MARKING_EXPORT` to it. The panels made from the video (Fig. 1F, Fig. S4)
and Movie 1 additionally need `IEB00808_d4_right_rep3_lossless_cut.mp4` from the data record: save it as
`analysis/data/IEB00808_d4_right_rep3.mp4` or set `MARKING_VIDEO` to it.

**To start from the videos,** run `scoring/` first and give its output folder to the analysis as `MARKING_EXPORT`. The two belong together: the
analysis converts gray values to lightness with the cards as read by this version of the scoring.
