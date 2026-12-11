# -*- coding: utf-8 -*-
"""第 14 章整套實驗（Colab T4 一次跑完，每步各自存檔，前一步失敗不影響後一步）。
    colab_sim.sh start sim/loop_plan.py
輸出：bench/  ablation_R*/  main_3b/  main_1.5b/  各含 loop_result.json、loop_log.txt、scenes/"""
import os, subprocess, sys, time, json
HERE = os.path.dirname(os.path.abspath(__file__))
PY = [sys.executable, "-u", os.path.join(HERE, "tangle_loop.py")]
STEPS = [
    ("bench", ["bench", "--sizes", "1000,4000,10000", "--out", "bench.json"]),
    ("ablation_R1", ["run", "--fake-llm", "--modes", "oracle", "--sizes", "1000", "--regions", "1", "--seconds", "15", "--cut-at", "7"]),
    ("ablation_R4", ["run", "--fake-llm", "--modes", "oracle", "--sizes", "1000", "--regions", "4", "--seconds", "15", "--cut-at", "7"]),
    ("ablation_R96", ["run", "--fake-llm", "--modes", "oracle", "--sizes", "1000", "--regions", "96", "--seconds", "15", "--cut-at", "7"]),
    ("main_3b", ["run", "--model", "Qwen/Qwen2.5-3B-Instruct", "--modes", "oracle,open,closed,none",
                 "--sizes", "1000,4000,10000", "--regions", "24", "--seconds", "15", "--cut-at", "7"]),
    ("main_1.5b", ["run", "--model", "Qwen/Qwen2.5-1.5B-Instruct", "--modes", "closed,open",
                   "--sizes", "1000", "--regions", "24", "--seconds", "15", "--cut-at", "7", "--record", "none"]),
    # 第 14.5 節：推理模型（思考模式），逐 token 記錄推理段與輸出段，網頁同步顯示。只在明確指定時跑：python loop_plan.py think_4b
    ("think_4b", ["run", "--model", "Qwen/Qwen3-4B", "--think", "--modes", "closed",
                  "--sizes", "1000", "--regions", "24", "--seconds", "15", "--cut-at", "7", "--record", "rectangle,beacons,hold"]),
]
OPT_IN = {"think_4b"}
only = sys.argv[1:]
status = {}
for name, args in STEPS:
    if (only and name not in only) or (not only and name in OPT_IN):
        continue
    os.makedirs(name, exist_ok=True)
    t0 = time.time()
    print(f"=== {name} ===", flush=True)
    r = subprocess.run(PY + args, cwd=name)
    status[name] = dict(rc=r.returncode, s=round(time.time() - t0, 1))
    print(f"=== {name} rc={r.returncode} {status[name]['s']}s ===", flush=True)
    json.dump(status, open("plan_status.json", "w"), indent=1)
