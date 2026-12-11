"""Regenerates every number, table and figure of the revised manuscript RINENG-D-26-22476 (revision 3).
Usage:  python run_all.py            (full run, many hours on 2 CPU cores)
        python run_all.py --quick    (illustrative run, Olist check, keyword analysis, summary and figures)
The leakage audit additionally needs the ORIGINAL repository files in ../data/processed (see leakage_audit.py)."""
import subprocess, sys
steps = [["check_timing.py"], ["select_sarima.py"], ["run_main.py"], ["leakage_audit.py"]]
if "--quick" not in sys.argv:
    steps += [["run_rev2.py", "beta"], ["run_rev2.py", "beta_stdcal"], ["run_rev2.py", "dgp"], ["run_rev2.py", "envs"], ["run_rev2.py", "calcheck"], ["run_rev2.py", "noise", "0.10"], ["run_rev2.py", "sens"],
              ["run_rev2.py", "keywords"], ["run_rev2.py", "altkw"], ["run_rev2.py", "power"], ["launch_exante.py"], ["ridge_level_check.py"]]
steps += [["olist.py"], ["keyword_relevance.py"], ["summarize2.py"], ["make_figures2.py"], ["make_graphical_abstract2.py"]]
for s in steps:
    print(">>", " ".join(s), flush=True)
    subprocess.run([sys.executable] + s, check=True)
