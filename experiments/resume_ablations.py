"""Resume the suspended v2 ablation runs once the five main v2 runs have finished (memory relief)."""
import os, time, psutil
ROOT = os.path.join(os.path.dirname(__file__), "..")
logs = [os.path.join(ROOT, "results", f"rl_v2_s{s}.log") for s in range(5)]
while True:
    done = sum(1 for p in logs if os.path.exists(p) and ("done in" in open(p, errors="ignore").read() or "Traceback" in open(p, errors="ignore").read()))
    if done >= 5:
        break
    time.sleep(300)
n = 0
for p in psutil.process_iter(["pid", "cmdline"]):
    cl = " ".join(p.info["cmdline"] or [])
    if "train_rl_v2.py" in cl and ("--no-pair" in cl or "--no-shape" in cl) and "bash" not in cl:
        try:
            p.resume(); n += 1
        except Exception as e:
            print("could not resume", p.pid, e)
with open(os.path.join(ROOT, "results", "queue_log.txt"), "a") as f:
    f.write(f"resumed {n} v2 ablation processes at {time.ctime()}\n")
print("resumed", n)
