"""Runs the analysis: scoring export -> Table S2 and the figures."""
import argparse
import os
import subprocess
import sys
import time

import config

STEPS = """
step1_traces.process_traces
step1_traces.subtract_flank_control
step1_traces.measure_depth
step2_change_episodes.find_episodes
step3_phases_and_coupling.test_phases
step3_phases_and_coupling.test_coupling
step4_tests_and_table_S2.test_paling
step4_tests_and_table_S2.test_first_episodes
step4_tests_and_table_S2.test_vertical_movement
step4_tests_and_table_S2.test_flank_control_level
step4_tests_and_table_S2.test_intraorbital_stripe
step4_tests_and_table_S2.write_table_S2
figure_2_exemplary_response.figure_2
figure_3_change_episodes.figure_3
figure_4_phases.figure_4
figure_5_and_S10_coupling.figure_5_and_S10
figures_S1_to_S6.figure_S1
figures_S1_to_S6.figure_S3
figures_S1_to_S6.figure_S5
figures_S1_to_S6.figure_S6
figures_S7_to_S11.figure_S7
figures_S7_to_S11.figure_S8
figures_S7_to_S11.figure_S9
figures_S7_to_S11.figure_S11
step5_sensitivity.rerun_on_subsets
step6_numbers_in_text.numbers_in_text
""".split()
FROM_VIDEO = """
figures_from_video.figure_1F
figures_from_video.figure_S3A
figures_from_video.figure_S4
figures_from_video.movie_1
""".split()
NAMES = [s.split(".")[1] for s in STEPS]


def run(step):
    module, name = step.split(".")
    code = f"import sys; sys.path.insert(0, {config.ROOT!r}); import config, {module}; {step}()"
    start = time.time()
    print(step, end=" ", flush=True)
    with open(os.path.join(config.OUTPUTS, "logs", name + ".log"), "w") as log:
        failed = subprocess.run([sys.executable, "-c", code], stdout=log, stderr=log,
                                env=dict(os.environ, MPLBACKEND="Agg")).returncode
    print(f"{'failed' if failed else 'ok'} ({time.time() - start:.0f} s)")
    if failed:
        sys.exit(f"see {log.name}")


def main():
    by_name = {s.split(".")[1]: s for s in STEPS + FROM_VIDEO}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="first", choices=NAMES, default=NAMES[0])
    parser.add_argument("--to", dest="last", choices=NAMES, default=NAMES[-1])
    parser.add_argument("--only", nargs="+", choices=by_name, help="these steps alone")
    a = parser.parse_args()
    os.makedirs(os.path.join(config.OUTPUTS, "logs"), exist_ok=True)
    for name in a.only or NAMES[NAMES.index(a.first):NAMES.index(a.last) + 1]:
        run(by_name[name])


if __name__ == "__main__":
    main()
