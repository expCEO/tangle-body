# -*- coding: utf-8 -*-
"""整理第 14 章（tangle_loop.py / loop_plan.py）的輸出：python analyze_loop.py <run_dir> [out_prefix]
讀 bench/、ablation_R*/、main_*/ 底下的 loop_result.json，輸出 <out>.json（網頁用）和 <out>.md（報告用）。
缺的步驟就跳過，所以跑到一半也能用。"""
import glob, json, os, sys
import numpy as np


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def track_series(ep):
    """每 100 ms：末端到「當時的指令目標」的距離（mm）。"""
    tip = np.asarray(ep["tip"]); tg = np.asarray(ep["target"])
    k = np.minimum(np.arange(len(tip)) // 10, len(tg) - 1)
    return np.linalg.norm(tip - tg[k], axis=-1)


def polyline_pts(W, k=40):
    W = np.asarray(W, float)
    if len(W) == 1:
        return W
    return np.concatenate([W[i] + np.linspace(0, 1, k, endpoint=False)[:, None] * (W[i + 1] - W[i]) for i in range(len(W) - 1)] + [W[-1:]])


def chamfer(ep, task_wp, skip=10):
    """形狀誤差（比路點分數嚴格）：末端軌跡（第 1 s 之後）到理想折線的平均距離 + 理想折線到軌跡的平均距離，再除以 2。
    多走、亂走、漏走都會被罰；只在每個路點附近「擦過」不夠。"""
    P = np.asarray(ep["tip"])[skip:]; Q = polyline_pts(task_wp)
    D = np.linalg.norm(P[:, None] - Q[None], axis=-1)
    return float(0.5 * (D.min(1).mean() + D.min(0).mean()))


def llm_behaviour(ep, task_wp):
    """閉環 LLM：它給的目標偏離任務航點多少（= 主動補償的幅度），以及是否宣告完成。"""
    tg = [n["target"] for n in ep["llm"] if "target" in n]
    if not tg:
        return None
    W = np.asarray(task_wp); T = np.asarray(tg)
    dev = np.min(np.linalg.norm(T[:, None] - W[None], axis=-1), 1)
    return dict(turns=len(tg), mean_dev_from_waypoints_mm=round(float(dev.mean()), 2),
                frac_off_waypoint=round(float(np.mean(dev > 0.5)), 3),
                declared_done=any(n.get("done") for n in ep["llm"]),
                distinct_targets=len({tuple(t) for t in tg}),
                template_parroting=round(float(np.mean([n.get("note", "") == "<=12 words" for n in ep["llm"] if "target" in n])), 3))


def summarise_main(res, label):
    eps = res["episodes"]; cut_at = res["cut_at"]
    tasks = {}
    for b in res["bodies"]:
        for t in b.get("tasks", []):
            tasks[(b["n_muscles"], t["id"])] = t["waypoints"]
    sizes = sorted({e["n"] for e in eps}); modes = res["modes"]
    table = []
    for n in sizes:
        for md in modes:
            for dmg in (False, True):
                E = [e for e in eps if e["n"] == n and e["mode"] == md and e["damaged"] == dmg]
                if not E:
                    continue
                ch = [chamfer(e, tasks.get((n, e["task"]), [[0, 0, 0]])) for e in E]
                sc = [e["scale_mm"] for e in E]
                row = dict(n=n, mode=md, damaged=dmg, rel=round(float(np.mean([e["rel"] for e in E])), 3),
                           shape_mm=round(float(np.mean(ch)), 2), shape_rel=round(float(np.mean(np.array(ch) / np.array(sc))), 3),
                           shape_per_task={e["task"]: round(c / s_, 3) for e, c, s_ in zip(E, ch, sc)},
                           score_mm=round(float(np.mean([e["score_mm"] for e in E])), 2),
                           per_task={e["task"]: e["rel"] for e in E})
                tr = np.stack([track_series(e) for e in E])
                c = cut_at * 10
                row["track_before_cut_mm"] = round(float(tr[:, c - 10:c].mean()), 2)
                row["track_after_cut_1s_mm"] = round(float(tr[:, c:c + 10].mean()), 2)
                row["track_last_3s_mm"] = round(float(tr[:, -30:].mean()), 2)
                row["track_series_mm"] = tr.mean(0).round(2).tolist()
                if md == "closed":
                    beh = [llm_behaviour(e, tasks.get((n, e["task"]), [[0, 0, 0]])) for e in E]
                    beh = [b for b in beh if b]
                    if beh:
                        row["llm"] = dict(mean_dev_from_waypoints_mm=round(float(np.mean([b["mean_dev_from_waypoints_mm"] for b in beh])), 2),
                                          frac_off_waypoint=round(float(np.mean([b["frac_off_waypoint"] for b in beh])), 3),
                                          declared_done=round(float(np.mean([b["declared_done"] for b in beh])), 2),
                                          template_parroting=round(float(np.mean([b["template_parroting"] for b in beh])), 3))
                table.append(row)
    bodies = []
    for b in res["bodies"]:
        t = b.get("timing", {})
        sim_seconds = res["seconds"]
        bodies.append(dict(n=b["n_muscles"], regions=b["regions"], forward_err_mm=b["forward_err_mm"],
                           forward_spread_mm=b["forward_spread_mm"], workspace_mm=b["workspace_mm"],
                           batch=t.get("batch"), llm_s=t.get("llm_s"), sim_s=t.get("sim_s"), parse_ok=t.get("parse_ok"),
                           sim_realtime_x=round(sim_seconds * (t.get("batch") or 1) / max(1e-6, t.get("sim_s") or 1e-6), 2),
                           loop_realtime_x=round(sim_seconds / max(1e-6, (t.get("sim_s") or 0) + (t.get("llm_s") or 0)), 3)))
    return dict(label=label, model=res["model"], seconds=res["seconds"], cut_at=cut_at, cut=res["cut"],
                bodies=bodies, table=table, scenes=res.get("scenes", []))


def main(run, out):
    S = dict(run=os.path.basename(os.path.abspath(run)))
    st = load(os.path.join(run, "plan_status.json"))
    if st:
        S["plan_status"] = st
    b = load(os.path.join(run, "bench", "bench.json"))
    if b:
        S["bench"] = b
    abl = []
    for d in sorted(glob.glob(os.path.join(run, "ablation_R*"))) + glob.glob(os.path.join(run, "main_3b")):
        r = load(os.path.join(d, "loop_result.json"))
        if not r:
            continue
        for body in r["bodies"]:
            R = body["regions"]; n = body["n_muscles"]
            for dmg in (False, True):
                E = [e for e in r["episodes"] if e["mode"] == "oracle" and e["damaged"] == dmg and e["n"] == n]
                if E:
                    tr = np.stack([track_series(e) for e in E])
                    tk = {t["id"]: t["waypoints"] for t in body.get("tasks", [])}
                    shp = float(np.mean([chamfer(e, tk[e["task"]]) / e["scale_mm"] for e in E]))
                    abl.append(dict(n=n, regions=R, damaged=dmg, forward_err_mm=body["forward_err_mm"], shape_rel=round(shp, 3),
                                    forward_spread_mm=body["forward_spread_mm"],
                                    rel=round(float(np.mean([e["rel"] for e in E])), 3),
                                    track_last_3s_mm=round(float(tr[:, -30:].mean()), 2)))
    if abl:
        S["regions_ablation"] = sorted(abl, key=lambda a: (a["n"], a["regions"], a["damaged"]))
    for d in sorted(glob.glob(os.path.join(run, "main_*"))):
        r = load(os.path.join(d, "loop_result.json"))
        if r and r.get("episodes"):
            S[os.path.basename(d)] = summarise_main(r, os.path.basename(d))
    json.dump(S, open(out + ".json", "w"), ensure_ascii=False, indent=1)
    # markdown
    L = [f"# 第 14 章結果摘要（run {S['run']}）", ""]
    if "bench" in S:
        L += ["## 吞吐（小腦 + 反射 + 身體，每 100 ms 腦步）", "", "| 肌肉 | 並行身體 | 牆鐘/100 ms | 合計即時倍率 | 肌肉·子步/秒 |", "|---|---|---|---|---|"]
        L += [f"| {x['n']:,} | {x['batch']} | {x['wall_per_100ms']} s | {x['realtime_x']}× | {x['muscle_steps_per_s']:.3g} |" for x in S["bench"]]
        L.append("")
    if "regions_ablation" in S:
        L += ["## 分區數消融（oracle 指令，1,000 條肌肉）", "", "| 肌肉 | 區數 R | 身體 | 前向模型誤差 / 位移幅度 mm | 路點相對誤差 | 形狀相對誤差 | 最後 3 s 跟隨誤差 mm |", "|---|---|---|---|---|---|---|"]
        L += [f"| {a['n']:,} | {a['regions']} | {'剪斷' if a['damaged'] else '完好'} | {a['forward_err_mm']} / {a['forward_spread_mm']} | {a['rel']} | {a['shape_rel']} | {a['track_last_3s_mm']} |" for a in S["regions_ablation"]]
        L.append("")
    for k in [k for k in S if k.startswith("main_")]:
        M = S[k]
        L += [f"## {k}（{M['model']}，{M['seconds']} s，第 {M['cut_at']} s 剪斷 {int(M['cut'] * 100)}%）", "",
              "| 肌肉 | 區 | 前向誤差/幅度 mm | 可達範圍 x / y / z mm | 並行身體 | 模擬 s | LLM s | 迴路即時倍率 | JSON 解析成功 |", "|---|---|---|---|---|---|---|---|---|"]
        for b in M["bodies"]:
            ws = " / ".join(f"{lo}…{hi}" for lo, hi in b["workspace_mm"])
            L.append(f"| {b['n']:,} | {b['regions']} | {b['forward_err_mm']} / {b['forward_spread_mm']} | {ws} | {b['batch']} | {b['sim_s']} | {b['llm_s']} | {b['loop_realtime_x']}× | {b['parse_ok']} |")
        L += ["", "| 肌肉 | 指令來源 | 身體 | 路點相對誤差 | 形狀相對誤差 | 剪斷前 1 s 跟隨 | 剪斷後 1 s | 最後 3 s | LLM 偏離航點 mm | LLM 照抄模板 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in M["table"]:
            L.append(f"| {r['n']:,} | {r['mode']} | {'剪斷' if r['damaged'] else '完好'} | {r['rel']} | {r['shape_rel']} | {r['track_before_cut_mm']} | "
                     f"{r['track_after_cut_1s_mm']} | {r['track_last_3s_mm']} | {r.get('llm', {}).get('mean_dev_from_waypoints_mm', '')} | {r.get('llm', {}).get('template_parroting', '')} |")
        L.append("")
    open(out + ".md", "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(sys.argv[1], "summary"))
