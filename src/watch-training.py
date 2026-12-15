"""Progress bars of the Optuna studies, read directly from their SQLite databases (read-only).

One bar per study (finished trials / budget, with the rate and the remaining time over the last --window hours) and one
per running trial (epochs reported / epochs of the study). It does not touch the training processes, so it works with
any number of workers while they write to their own logs. Run it on the machine that has the databases.
"nothing finished in W h": no trial ended in the window, so the remaining time comes from the mean rate since the first
trial. "no heartbeat X h": a RUNNING trial whose process stopped updating its Optuna heartbeat (every 60 s) more than
5 min ago, e.g. a killed worker or a server that went down; train.py retries it when the study is resumed.
Usage: python src/watch-training.py [RESULTS_DIR ...] [--every 30] [--window 6] [--all] [--once]
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import shutil
import sqlite3
import sys
import time

from tqdm import tqdm

PATH = os.path.dirname(os.path.abspath(__file__))


def read_study(db, window_h, now):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    try:
        attrs = {k: json.loads(v) for k, v in con.execute("SELECT key, value_json FROM study_user_attributes")}
        states = dict(con.execute("SELECT state, COUNT(*) FROM trials GROUP BY state").fetchall())
        ends = [dt.datetime.fromisoformat(t) for (t,) in con.execute(
            "SELECT datetime_complete FROM trials WHERE state IN ('COMPLETE', 'PRUNED') AND datetime_complete IS NOT NULL")]
        first = con.execute("SELECT MIN(datetime_start) FROM trials").fetchone()[0]
        running = con.execute(
            "SELECT t.number, t.datetime_start, MAX(v.step), h.heartbeat FROM trials t "
            "LEFT JOIN trial_intermediate_values v ON v.trial_id = t.trial_id "
            "LEFT JOIN trial_heartbeats h ON h.trial_id = t.trial_id "
            "WHERE t.state = 'RUNNING' GROUP BY t.trial_id ORDER BY t.number").fetchall()
    finally:
        con.close()
    recent = sum(t > now - dt.timedelta(hours=window_h) for t in ends)
    return {"budget": attrs.get("budget"), "finished": len(ends), "states": states, "rate_h": recent / window_h,
            "first": dt.datetime.fromisoformat(first) if first else None, "running": running}


def render(dirs, args):
    now = dt.datetime.now()
    width = shutil.get_terminal_size((120, 20)).columns
    lines = [f"{now:%F %H:%M:%S} | rate and remaining time over the last {args.window:g} h"]
    for results_dir in dirs:
        for db in sorted(glob.glob(f"{results_dir}/*.db")):
            name = os.path.basename(db)[:-3]
            try:
                s = read_study(db, args.window, now)
            except sqlite3.Error as e:
                lines.append(f"{name}: cannot read the database ({e})")
                continue
            budget = s["budget"]
            if not args.all and budget and s["finished"] >= budget and not s["running"]:
                continue
            elapsed = (now - s["first"]).total_seconds() if s["first"] else 0
            notes = [f"failed {s['states']['FAIL']}"] if s["states"].get("FAIL") else []
            if not s["rate_h"] and not (budget and s["finished"] >= budget):
                notes.append(f"nothing finished in {args.window:g} h")
            lines.append(tqdm.format_meter(
                s["finished"], budget, elapsed, ncols=width, unit="trial", rate=s["rate_h"] / 3600 or None,
                prefix=f"{os.path.basename(results_dir)}/{name}", postfix=", ".join(notes) or None))
            epochs = int(m.group(1)) if (m := re.search(r"-E(\d+)-", name)) else None
            for number, start, step, heartbeat in s["running"]:
                done = 0 if step is None else step + 1
                since = (now - dt.datetime.fromisoformat(start)).total_seconds() if start else 0
                silent = (now - dt.datetime.fromisoformat(heartbeat)).total_seconds() if heartbeat else None
                stale = f"no heartbeat {silent / 3600:.1f} h" if silent and silent > 300 else None
                lines.append(tqdm.format_meter(done, epochs, since, ncols=width, unit="epoch", prefix=f"    trial {number}",
                                               postfix=stale))
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dirs", nargs="*", default=[f"{PATH}/results/optuna"])
    parser.add_argument("--every", type=float, default=30.0, help="Seconds between refreshes")
    parser.add_argument("--window", type=float, default=6.0, help="Hours used for the rate and the remaining time")
    parser.add_argument("--all", action="store_true", help="Also show the finished studies")
    parser.add_argument("--once", action="store_true", help="Print once and exit")
    args = parser.parse_args()

    if args.once or not sys.stdout.isatty():
        print(render(args.dirs, args))
        sys.exit(0)
    try:
        while True:
            text = render(args.dirs, args)
            sys.stdout.write("\033[H\033[2J" + text + "\n")
            sys.stdout.flush()
            time.sleep(args.every)
    except KeyboardInterrupt:
        pass
