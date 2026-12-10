# -*- coding: utf-8 -*-
"""
第 15.2 節：複雜化尺度 —— 把人造狗的每個力學部件做細 10 倍，再用 10 個小部件組成原來的部件
================================================================================
  骨  每節大腿/小腿 → 10 節小骨，用彈性關節（兩軸鉸鏈 + 扭簧）串起來：骨頭本身會彎、會吸震。
  線  每根魚線 → 10 根細纖維（各 1/10 剛度、1/10 拉力、各自一個小捲線馬達），
      出線口與附著點在 ±6 mm 範圍內散開，所以每根纖維的力臂都略有不同（像肌束）。
  控制器不變（同一個 14 參數的 CPG + 線長映射 + 反射），只是映射矩陣從 16 行變成 160 行。
  問題：同樣的狗，部件做成「10 個小的組成一個大的」以後，走路、受傷、被推的表現怎麼變？

用法：
  python dog_fine.py check --n 10
  python dog_fine.py all --n 10 --coarse-result dog_out/dog_result.json --gens 80 --T 8 --out fine_out
"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np
import mujoco
import dog
from dog import LEGS, SIGN, STAND, TORSO, HIP_X, HIP_Y, HIP_Z, L1, L2, R_LEG, R_FOOT, SPLAY, KA


def mjcf_fine(n=10, line_k=3000.0, f_max=40.0, joint_k=(8.0, 2.5, 2.5), bone_k=150.0, spread=0.006, floor_rough=False, seed=0, het=0.0):
    """het：每個小部件各自的參數離散度（質量、骨關節剛度、纖維剛度與拉力各乘 1+het·N(0,1)，截在 ±2σ）。
    重整化：骨關節剛度隨 n 等比放大（n 個串聯關節，整根骨的宏觀彎曲剛度與 n=10 時相同）。"""
    rng = np.random.default_rng(seed)
    hr = np.random.default_rng(seed + 1)
    jit = lambda: float(np.clip(1 + het * hr.standard_normal(), 1 - 2 * het, 1 + 2 * het)) if het > 0 else 1.0
    bone_k = bone_k * n / 10.0
    hx, hy, hz = TORSO
    legs, tendons, acts, excl = [], [], [], []
    seg1, seg2 = L1 / n, L2 / n

    def where(seg, z):            # 骨上的 z（≤0）落在第幾節、節內座標
        i = min(n - 1, int(-z / seg + 1e-9)); return i, z + i * seg

    for li, L in enumerate(LEGS):
        fx, sy = SIGN[L]; fr = "F" if fx > 0 else "R"
        q_h, q_k = STAND[fr]; kdir = 1 if fr == "F" else -1
        px, py = fx * HIP_X, sy * HIP_Y
        bit = 1 << (li + 1); others = 1 | sum(1 << (j + 1) for j in range(len(LEGS)) if j != li)
        col = f'contype="{bit}" conaffinity="{others}"'
        # 纖維的散開偏移：每根線 n 根纖維，在 y（左右）與 x（前後）上散開
        offs = {m: [(rng.uniform(-spread, spread) * 0.5, (f - (n - 1) / 2) / max(1, n - 1) * 2 * spread) if n > 1 else (0.0, 0.0)
                    for f in range(n)] for m in dog.MUSCLES}
        thigh_sites = {}   # 節 index -> [site xml]
        shank_sites = {}
        def add(dct, seg, name, x, y, z):
            i, zl = where(seg, z); dct.setdefault(i, []).append(f'<site name="{name}" pos="{x:.4f} {y:.4f} {zl:.4f}" size=".003"/>')
        for f in range(n):
            for m, (sx, base_z, side) in {"hip_flex": (0.022, -0.035, 1), "hip_ext": (-0.022, -0.035, -1)}.items():
                ox, oy = offs[m][f]; add(thigh_sites, seg1, f"{L}_{m}_a{f}", sx + ox, oy, base_z)
            for m, sgn in (("knee_a", 1), ("knee_b", -1)):
                ox, oy = offs[m][f]
                add(thigh_sites, seg1, f"{L}_{m}_h{f}", 0.0, oy, -1e-4)                 # 髖軸心導孔
                add(thigh_sites, seg1, f"{L}_{m}_g{f}", sgn * KA + ox, oy, -L1 + 0.012)  # 膝導輪
                add(shank_sites, seg2, f"{L}_{m}_s{f}", sgn * KA * 0.85 + ox, oy, -0.03)
        # 大腿鏈
        def chain(prefix, seg, nlinks, mass, radius, rgba, first_joints, sites, tail):
            xml_open, xml_close = "", ""
            for i in range(nlinks):
                pos = "0 0 0" if i == 0 else f"0 0 {-seg:.5f}"
                js = first_joints if i == 0 else (
                    f'<joint name="{prefix}_by{i}" type="hinge" axis="0 1 0" stiffness="{bone_k * jit():.2f}" damping="{0.02 * n / 10:.4f}" armature="{0.0002 * n / 10:.5f}"/>'
                    f'<joint name="{prefix}_bx{i}" type="hinge" axis="1 0 0" stiffness="{bone_k * jit():.2f}" damping="0.02" armature="{0.0002 * n / 10:.5f}"/>')
                g = f'<geom name="{prefix}_g{i}" type="capsule" fromto="0 0 0 0 0 {-seg:.5f}" size="{radius}" mass="{mass / nlinks * jit():.6f}" rgba="{rgba}" {col}/>'
                body_pos = f"{px} {py} {HIP_Z}" if (prefix.endswith("thigh") and i == 0) else pos
                xml_open += f'\n      <body name="{prefix}{"" if i == 0 else i}" pos="{body_pos}">{js}{g}{"".join(sites.get(i, []))}'
                if i == nlinks - 1:
                    xml_open += tail
                xml_close += "</body>"
            return xml_open + xml_close
        shank = chain(f"{L}_shank", seg2, n, 0.06, R_LEG * 0.85, ".95 .75 .55 1",
                      f'<joint name="{L}_knee" type="hinge" axis="0 1 0" range="{"0 2.2" if kdir > 0 else "-2.2 0"}" stiffness="{joint_k[2]}" springref="{q_k}" damping="0.02" armature="0.001"/>',
                      shank_sites, f'<geom name="{L}_foot" type="sphere" pos="0 0 {-seg2:.5f}" size="{R_FOOT}" mass="0.02" rgba=".22 .84 .91 1" friction="1.0 0.02 0.002" {col}/>')
        shank = shank.replace(f'<body name="{L}_shank" pos="0 0 0">', f'<body name="{L}_shank" pos="0 0 {-seg1:.5f}">', 1)
        thigh = chain(f"{L}_thigh", seg1, n, 0.12, R_LEG, ".85 .55 .40 1",
                      f'<joint name="{L}_abd" type="hinge" axis="1 0 0" range="-0.35 0.35" stiffness="{joint_k[0]}" springref="{sy * SPLAY}" damping="0.05" armature="0.002"/>'
                      f'<joint name="{L}_hip" type="hinge" axis="0 1 0" range="-1.2 1.2" stiffness="{joint_k[1]}" springref="{q_h}" damping="0.03" armature="0.002"/>',
                      thigh_sites, shank)
        # 軀幹上的出線口（每根纖維一個小捲線輪，散開排列）
        spools = ""
        for m, (dx, dz) in {"hip_flex": (0.07, 0.03), "hip_ext": (-0.07, 0.03), "knee_a": (0.02, 0.035), "knee_b": (-0.02, 0.035)}.items():
            for f in range(n):
                ox, oy = offs[m][f]
                spools += f'<site name="{L}_{m}_sp{f}" pos="{px + dx + ox:.4f} {py + oy:.4f} {HIP_Z + dz}" size=".004"/>'
        legs.append(spools + thigh)
        # 大腿上段若干小節在軀幹盒子裡（髖在盒底上方），與軀幹的接觸要排除；節數隨尺度變多
        n_in = min(n, int(np.ceil(0.035 / seg1)) + 1)
        for i in range(n_in):
            excl.append(f'<exclude body1="torso" body2="{L}_thigh{"" if i == 0 else i}"/>')
        for m in dog.MUSCLES:
            for f in range(n):
                tn = f"{L}_{m}" + (f"_{f}" if n > 1 else "")
                path = [f"{L}_{m}_sp{f}", f"{L}_{m}_a{f}"] if m.startswith("hip") else \
                       [f"{L}_{m}_sp{f}", f"{L}_{m}_h{f}", f"{L}_{m}_g{f}", f"{L}_{m}_s{f}"]
                tendons.append(f'<spatial name="{tn}" width="0.0008">' + "".join(f'<site site="{s}"/>' for s in path) + "</spatial>")
                j = jit(); acts.append(f'<position name="{tn}" tendon="{tn}" kp="{line_k / n * j:.3f}" dampratio="0" ctrllimited="false" forcelimited="true" forcerange="{-f_max / n * j:.4f} 0"/>')
    floor = '<geom name="floor" type="plane" size="20 3 .1" friction="1.0 0.02 0.002"/>'
    if floor_rough:
        r2 = np.random.default_rng(3)
        floor += "".join(f'<geom name="bump{i}" type="box" pos="{0.5 + 0.18 * i:.3f} {r2.uniform(-.25, .25):.3f} 0" size="0.06 0.3 {r2.uniform(.006, .018):.4f}" rgba=".3 .35 .42 1"/>' for i in range(24))
    return f"""<mujoco model="tendon_dog_fine{n}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{0.002 if n <= 10 else 0.001}" integrator="implicitfast" cone="elliptic"/>
  <default><geom contype="1" conaffinity="1" condim="3" solref="0.004 1" solimp="0.9 0.95 0.001"/></default>
  <worldbody>
    {floor}
    <body name="torso" pos="0 0 0.30">
      <freejoint name="root"/>
      <geom name="torso_g" type="box" size="{hx} {hy} {hz}" mass="2.2" rgba=".55 .62 .72 1"/>
      <geom name="head" type="sphere" pos="{hx + 0.05} 0 0.03" size="0.045" mass="0.3" rgba=".55 .62 .72 1"/>
      {''.join(legs)}
    </body>
  </worldbody>
  <contact>{''.join(excl)}</contact>
  <tendon>{''.join(tendons)}</tendon>
  <actuator>{''.join(acts)}</actuator>
</mujoco>"""


def fibers_of(line_idx, n):
    """第 line_idx 根「線」（0..15，腿×4+肌）對應的纖維/致動器 index。"""
    return list(range(line_idx * n, (line_idx + 1) * n))


def _ep(job):
    """一個回合（給 Pool 用）：(層名, n, het, 參數, 情境名, 情境參數, 是否錄影, 輸出路徑)"""
    lvl, n, het, p, sn, kw, rec_on, path = job
    m, d = dog.build(line_k=3000.0, fine=n, het=het, floor_rough=kw.get("rough", False)) if n > 1 else \
        dog.build(line_k=3000.0, floor_rough=kw.get("rough", False))
    rk = {k: v for k, v in kw.items() if k != "rough"}
    every = int(round(0.02 / m.opt.timestep)) if rec_on else 0
    t0 = time.time()
    dist, fell, rec, tf = dog.rollout(m, d, np.asarray(p), T=8.0, record_every=every, **rk)
    if rec:
        dog.write_scene(path, m, sn, lvl, 3000.0, p, rk, rec)
    return dict(level=lvl, n=n, het=het, scenario=sn, dist_m=round(dist, 3), speed_m_s=round(dist / 8.0, 3), fell=fell,
                t_fall_s=round(tf, 2) if fell else None, n_bodies=int(m.nbody - 1), n_fibers=int(m.ntendon), wall_s=round(time.time() - t0, 1))


def levels(a, log):
    """重整化實驗：第 1 層（×10）演化出的 14 個宏觀參數，原封不動往下搬到第 2 層（×100，每個小部件參數各自離散 ±15%）。"""
    from multiprocessing import Pool
    fr = json.load(open(a.coarse_result))          # 這裡傳入第 1 層的 fine_result.json
    p1 = fr["fine_params"]
    rng = np.random.default_rng(7)
    jobs = []
    for lvl, n, het in (("L1_x10", 10, 0.0), ("L2_x100", 100, 0.15)):
        c30 = tuple(sorted(rng.choice(16 * n, int(0.3 * 16 * n), replace=False).tolist()))
        for sn, kw in [("intact", {}), ("cut_FL_hip_ext", dict(cut=tuple(fibers_of(1, n)), cut_at=2.0)),
                       ("cut_RR_knee", dict(cut=tuple(fibers_of(14, n) + fibers_of(15, n)), cut_at=2.0)),
                       ("cut_30pct", dict(cut=c30, cut_at=2.0)), ("push_20N", dict(push=(2.0, 20.0, 0.15))), ("rough", dict(rough=True))]:
            jobs.append((lvl, n, het, p1, sn, kw, True, os.path.join(a.out, f"scene_{lvl}_{sn}.json")))
    jobs.sort(key=lambda j: -j[1])                 # 大的先跑
    res = dict(params_from="L1 evolved", p=p1, runs=[])
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(_ep, jobs):
            res["runs"].append(r); log(json.dumps(r))
            json.dump(res, open(os.path.join(a.out, "levels_result.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "all", "levels"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--coarse-result", default="dog_out/dog_result.json")
    ap.add_argument("--gens", type=int, default=80); ap.add_argument("--pop", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--T", type=float, default=8.0)
    ap.add_argument("--out", default="fine_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "fine_log.txt"), "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    if a.mode == "check":
        for n in (1, a.n):
            m, d = dog.build(fine=n)
            L0 = dog.set_stand(m, d)
            dist, fell, _, _ = dog.rollout(m, d, dog.P0 * np.r_[1, np.zeros(10), 1, 1, 1], T=2.0)
            log(f"n={n}: nbody {m.nbody} njnt {m.njnt} nv {m.nv} ntendon {m.ntendon} nu {m.nu} mass {sum(m.body_mass):.2f}  stand 2 s: dx {dist:+.3f} fell {fell} z {d.qpos[2]:.3f}")
        return

    if a.mode == "levels":
        return levels(a, log)
    n = a.n
    coarse = json.load(open(a.coarse_result))
    p_coarse = np.array(coarse["params"]["nylon"]["p"])
    rng = np.random.default_rng(7)
    # 同樣「30% 損傷」：粗模型 = 隨機剪 5/16 根整線；細模型 = 隨機剪 30% 的纖維（散在各處）
    cut30_coarse = tuple(sorted(rng.choice(16, 5, replace=False).tolist()))
    cut30_fine = tuple(sorted(rng.choice(16 * n, int(0.3 * 16 * n), replace=False).tolist()))
    res = dict(n=n, coarse_params=p_coarse.tolist(), cut30_coarse=list(cut30_coarse), runs=[])
    log(f"[fine] n={n}: training nylon gait on the fine body ...")
    p_fine, fit = dog.train(dict(line_k=3000.0, fine=n), gens=a.gens, pop=a.pop, workers=a.workers, T=a.T, log=log)
    res["fine_params"] = p_fine.tolist(); res["fine_fit"] = fit
    json.dump(res, open(os.path.join(a.out, "fine_result.json"), "w"), indent=1)
    scen = lambda nn, c30: [("intact", {}), ("cut_FL_hip_ext", dict(cut=tuple(fibers_of(1, nn)), cut_at=2.0)),
                            ("cut_RR_knee", dict(cut=tuple(fibers_of(14, nn) + fibers_of(15, nn)), cut_at=2.0)),
                            ("cut_30pct", dict(cut=c30, cut_at=2.0)),
                            ("push_20N", dict(push=(2.0, 20.0, 0.15))), ("rough", dict(rough=True))]
    bodies = [("coarse", 1, p_coarse, cut30_coarse), ("fine_transfer", n, p_coarse, cut30_fine), ("fine_evolved", n, p_fine, cut30_fine)]
    for bname, nn, p, c30 in bodies:
        for sn, kw in scen(nn, c30):
            m, d = dog.build(line_k=3000.0, fine=nn, floor_rough=kw.get("rough", False))
            rk = {k: v for k, v in kw.items() if k != "rough"}
            dist, fell, rec, tf = dog.rollout(m, d, p, T=8.0, record_every=10 if bname != "fine_transfer" else 0, **rk)
            r = dict(body=bname, n=nn, scenario=sn, dist_m=round(dist, 3), speed_m_s=round(dist / 8.0, 3), fell=fell,
                     t_fall_s=round(tf, 2) if fell else None)
            res["runs"].append(r); log(json.dumps(r))
            if rec:
                dog.write_scene(os.path.join(a.out, f"scene_{bname}_{sn}.json"), m, sn, f"{bname}", 3000.0, p, rk, rec)
            json.dump(res, open(os.path.join(a.out, "fine_result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
