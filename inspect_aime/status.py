"""Terminal dashboard for inspect_aime/run_4060.sh. Reads logs only, never touches the GPU.

  watch -n 60 .venv-inspect/bin/python inspect_aime/status.py
"""
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from inspect_ai.log import read_eval_log

LOGS = Path(__file__).parent.parent / "logs" / "inspect"
STAGES = ["minicpm5-think", "qwen-think", "qwen-nothink"]  # order in run_4060.sh


def stage_line(name):
    d = LOGS / name
    evals = sorted(d.glob("*.eval"), key=lambda p: p.stat().st_mtime)
    if not evals:
        return f"{name:15} not started", None
    log = read_eval_log(str(evals[-1]))
    total = log.eval.dataset.samples * (log.eval.config.epochs or 1)
    done = [s for s in log.samples or [] if s.scores and "termination" in s.scores]
    end = lambda s: s.scores["termination"].metadata["ending"]
    correct = sum(s.scores["aime_scorer"].value == "C" for s in done)
    blind = sum(s.scores["aime_scorer"].value == "C" and not s.scores["termination"].metadata["has_answer_line"] for s in done)
    state = "DONE" if (d / "DONE").exists() else "running" if log.status == "started" else log.status
    line = (f"{name:15} {state:8} {len(done):3}/{total}  correct {correct:3}  "
            f"capped {sum(end(s) == 'capped' for s in done):2}  looped {sum(end(s) == 'looped' for s in done):2}  "
            f"credit without ANSWER line {blind}")
    # ETA from samples finished in the last 6 hours, so the September samples do not skew the rate
    now = datetime.now(timezone.utc)
    recent = [s for s in done if s.completed_at and (now - datetime.fromisoformat(str(s.completed_at))).total_seconds() < 6 * 3600]
    eta = None
    if state == "running" and len(recent) >= 2:
        first = min(datetime.fromisoformat(str(s.completed_at)) for s in recent)
        per = (now - first).total_seconds() / (len(recent) - 1)
        eta = per * (total - len(done)) / 3600
    return line, eta


def main():
    print(datetime.now().strftime("AIME run  %a %d %b %H:%M"), "\n")
    for name in STAGES:
        line, eta = stage_line(name)
        print(line + (f"  ~{eta:.1f} h left in stage" if eta is not None else ""))
    alive = subprocess.run(["pgrep", "-f", "inspect_aime/run_4060[.]sh"], capture_output=True).returncode == 0
    print("\nrunner:", "alive" if alive else "NOT RUNNING")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    print("GPU:   ", gpu)


if __name__ == "__main__":
    main()
