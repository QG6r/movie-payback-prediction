"""Run the whole Movie Payback project end to end.

Every file in src/pipeline/ is one step of the notebook (one code cell). The steps share
one namespace, exactly like notebook cells, so they must run in order.

    python src/run_pipeline.py              # all steps (≈5 minutes on a laptop)
    python src/run_pipeline.py --part1      # only Part 1 (steps 00–13, ≈1 minute)

Outputs
    figures/<step>.png        every chart the step draws
    results/<step>.txt        everything the step prints (tables, metrics)
    data/processed/...        cleaned data and the final feature table
    web/model.json            the final model, exported for the interactive demo
Scraping is skipped unless RUN_SCRAPING=1 (it takes 2–3 hours).
"""
import contextlib, glob, io, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

part1_only = "--part1" in sys.argv
steps = sorted(glob.glob("src/pipeline/[0-9][0-9]_*.py"))
if part1_only:
    steps = [s for s in steps if int(os.path.basename(s)[:2]) <= 13]
steps += ["src/export_artifacts.py"] if not part1_only else []

namespace = {"__name__": "__pipeline__"}
for path in steps:
    name = os.path.splitext(os.path.basename(path))[0]
    counter = {"n": 0}

    def save_figure(*args, _name=name, _c=counter, **kwargs):
        for num in plt.get_fignums():
            _c["n"] += 1
            suffix = "" if _c["n"] == 1 else f"_{_c['n']}"
            plt.figure(num).savefig(f"figures/{_name}{suffix}.png", dpi=130, bbox_inches="tight")
        plt.close("all")

    plt.show = save_figure
    buffer = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(buffer):
        exec(compile(open(path, encoding="utf-8").read(), path, "exec"), namespace)
        save_figure()
    text = buffer.getvalue()
    if text.strip():
        open(f"results/{name}.txt", "w", encoding="utf-8").write(text)
    print(f"{name:34s} {time.time() - t0:6.1f} s")
print("Done.")
