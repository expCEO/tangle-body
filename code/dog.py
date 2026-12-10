# -*- coding: utf-8 -*-
"""
第 15 章：腱驅動四足「人造狗」—— 捲線馬達 + 魚線，真實的彈性與碰撞（MuJoCo）
==========================================================================
靈感：靈巧手（dexterous hand）常見的做法，馬達放在手掌/前臂，只負責「捲線」，
一根根魚線穿過骨頭上的導孔拉動遠端關節。這裡把同一套極簡結構放到四條腿上：

  骨架      軀幹（盒子）+ 每腿 大腿/小腿（膠囊）+ 足（球）；關節：髖外展、髖屈伸、膝。
  彈性      每個關節有被動扭簧（回到站姿）；每根魚線是「串聯彈簧」：捲線馬達把線收到目標長度，
            線本身有剛度 k（尼龍釣魚線約 3 kN/m）；線只能拉、不能推（鬆弛時力為 0）。
  碰撞      足 / 小腿 / 軀幹與地面、腿與腿之間都有接觸與摩擦（MuJoCo 軟接觸）。
  驅動      每腿 4 根線：髖屈、髖伸、膝屈、膝伸（拮抗成對），共 16 個捲線馬達，全部裝在軀幹上，
            腿上沒有任何馬達（腿很輕）。膝線沿大腿上的導孔走線，經過髖軸心，盡量不帶動髖。
  控制      中央模式產生器（CPG）：每腿一個相位振盪器，對角步態相位；線的目標收縮量
            u = 偏置 + 振幅·sin(相位 + 延遲)。前後腿各一組參數（12 個數），用演化策略優化前進距離。
            另有局部「牽張反射」：每根線依自己關節的速度加一點阻尼（只看本地信號）。

模式：
  check     建模、自檢（站立、各線拉動方向）
  train     ES 優化步態（CPU，多行程）
  eval      評估：線剛度（軟/尼龍/大力馬）× 剪斷一根線 × 側推；存回放
  all       train + eval
"""
from __future__ import annotations
import argparse, json, math, os, time
import numpy as np
import mujoco

# ----------------------------------------------------------------------------
# 1. 模型（MJCF 由程式生成，方便改參數）
# ----------------------------------------------------------------------------
TORSO = (0.20, 0.08, 0.04)          # 半尺寸 (m)：長 40 cm、寬 16 cm、高 8 cm
HIP_X, HIP_Y, HIP_Z = 0.16, 0.075, -0.03
L1, L2, R_LEG, R_FOOT = 0.14, 0.14, 0.012, 0.018
LEGS = ["FL", "FR", "RL", "RR"]
SIGN = {"FL": (1, 1), "FR": (1, -1), "RL": (-1, 1), "RR": (-1, -1)}   # (前後, 左右)
STAND = {"F": (-0.35, 0.75), "R": (0.35, -0.75)}                     # 站姿 (髖, 膝) rad；前膝向後彎、後膝向前彎（"><" 型）
SPLAY = 0.12         # 腿向外張的角度（rad），加寬支撐面
KA = 0.028           # 膝部導輪半徑（力臂）
MUSCLES = ["hip_flex", "hip_ext", "knee_a", "knee_b"]


def mjcf(line_k=3000.0, f_max=40.0, joint_k=(8.0, 2.5, 2.5), floor_rough=False):
    """line_k：魚線剛度 N/m；f_max：捲線馬達最大拉力 N；joint_k：髖外展/髖屈伸/膝 被動扭簧 N·m/rad。"""
    hx, hy, hz = TORSO
    legs, tendons, acts, sens = [], [], [], []
    for L in LEGS:
        fx, sy = SIGN[L]; fr = "F" if fx > 0 else "R"
        q_h, q_k = STAND[fr]
        kdir = 1 if fr == "F" else -1          # 膝彎曲方向
        px, py = fx * HIP_X, sy * HIP_Y
        legs.append(f"""
    <body name="{L}_thigh" pos="{px} {py} {HIP_Z}">
      <joint name="{L}_abd" type="hinge" axis="1 0 0" range="-0.35 0.35" stiffness="{joint_k[0]}" springref="{sy*SPLAY}" damping="0.05" armature="0.002"/>
      <joint name="{L}_hip" type="hinge" axis="0 1 0" range="-1.2 1.2" stiffness="{joint_k[1]}" springref="{q_h}" damping="0.03" armature="0.002"/>
      <geom name="{L}_thigh_g" type="capsule" fromto="0 0 0 0 0 {-L1}" size="{R_LEG}" mass="0.12" rgba=".85 .55 .40 1"/>
      <site name="{L}_hipc" pos="0 {sy*0.0} 0" size=".004"/>
      <site name="{L}_th_f" pos="0.022 0 -0.035" size=".004"/>
      <site name="{L}_th_b" pos="-0.022 0 -0.035" size=".004"/>
      <site name="{L}_kg_f" pos="{KA} 0 {-L1+0.012}" size=".004"/>
      <site name="{L}_kg_b" pos="{-KA} 0 {-L1+0.012}" size=".004"/>
      <body name="{L}_shank" pos="0 0 {-L1}">
        <joint name="{L}_knee" type="hinge" axis="0 1 0" range="{'0 2.2' if kdir > 0 else '-2.2 0'}" stiffness="{joint_k[2]}" springref="{q_k}" damping="0.02" armature="0.001"/>
        <geom name="{L}_shank_g" type="capsule" fromto="0 0 0 0 0 {-L2}" size="{R_LEG*0.85}" mass="0.06" rgba=".95 .75 .55 1"/>
        <geom name="{L}_foot" type="sphere" pos="0 0 {-L2}" size="{R_FOOT}" mass="0.02" rgba=".22 .84 .91 1" friction="1.0 0.02 0.002"/>
        <site name="{L}_sh_f" pos="{KA*0.85} 0 -0.03" size=".004"/>
        <site name="{L}_sh_b" pos="{-KA*0.85} 0 -0.03" size=".004"/>
      </body>
    </body>""")
        # 捲線馬達（軀幹上的出線口）：髖屈在髖前上方，髖伸在後上方；膝線從髖正上方出線，經過髖軸心導孔
        legs_spools = f"""
    <site name="{L}_sp_hf" pos="{px + 0.07} {py} {HIP_Z + 0.03}" size=".006" rgba="1 .85 .4 1"/>
    <site name="{L}_sp_he" pos="{px - 0.07} {py} {HIP_Z + 0.03}" size=".006" rgba="1 .85 .4 1"/>
    <site name="{L}_sp_ka" pos="{px + 0.02} {py} {HIP_Z + 0.035}" size=".006" rgba="1 .85 .4 1"/>
    <site name="{L}_sp_kb" pos="{px - 0.02} {py} {HIP_Z + 0.035}" size=".006" rgba="1 .85 .4 1"/>"""
        legs[-1] = legs_spools + legs[-1]
        # 線：hip_flex（腿往前擺）、hip_ext（往後擺）、knee_a/knee_b（膝兩側，拮抗）
        routes = {
            "hip_flex": [f"{L}_sp_hf", f"{L}_th_f"],
            "hip_ext": [f"{L}_sp_he", f"{L}_th_b"],
            "knee_a": [f"{L}_sp_ka", f"{L}_hipc", f"{L}_kg_f", f"{L}_sh_f"],
            "knee_b": [f"{L}_sp_kb", f"{L}_hipc", f"{L}_kg_b", f"{L}_sh_b"],
        }
        for m, sites in routes.items():
            tn = f"{L}_{m}"
            tendons.append(f'<spatial name="{tn}" width="0.0015" rgba="1 .85 .4 1">' + "".join(f'<site site="{s}"/>' for s in sites) + "</spatial>")
            # 位置伺服 = 捲線馬達把線收到目標長度，kp = 線剛度；力只允許為負（只能拉）
            acts.append(f'<position name="{tn}" tendon="{tn}" kp="{line_k}" dampratio="0" ctrllimited="false" forcelimited="true" forcerange="{-f_max} 0"/>')
            sens.append(f'<tendonpos name="{tn}_len" tendon="{tn}"/>')
    floor = '<geom name="floor" type="plane" size="20 3 .1" material="grid" friction="1.0 0.02 0.002"/>'
    if floor_rough:
        rng = np.random.default_rng(3)
        floor += "".join(f'<geom name="bump{i}" type="box" pos="{0.5 + 0.18 * i:.3f} {rng.uniform(-.25, .25):.3f} 0" size="0.06 0.3 {rng.uniform(.006, .018):.4f}" rgba=".3 .35 .42 1"/>' for i in range(24))
    return f"""<mujoco model="tendon_dog">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic"/>
  <default><geom contype="1" conaffinity="1" condim="3" solref="0.004 1" solimp="0.9 0.95 0.001"/></default>
  <asset><texture name="g" type="2d" builtin="checker" rgb1=".12 .14 .18" rgb2=".09 .11 .14" width="64" height="64"/>
    <material name="grid" texture="g" texrepeat="20 3"/></asset>
  <worldbody>
    {floor}
    <body name="torso" pos="0 0 0.30">
      <freejoint name="root"/>
      <geom name="torso_g" type="box" size="{hx} {hy} {hz}" mass="2.2" rgba=".55 .62 .72 1"/>
      <geom name="head" type="sphere" pos="{hx + 0.05} 0 0.03" size="0.045" mass="0.3" rgba=".55 .62 .72 1"/>
      <site name="imu" pos="0 0 0"/>
      {''.join(legs)}
    </body>
  </worldbody>
  <contact>
    {''.join(f'<exclude body1="torso" body2="{L}_thigh"/><exclude body1="{L}_thigh" body2="{L}_shank"/>' for L in LEGS)}
  </contact>
  <tendon>{''.join(tendons)}</tendon>
  <actuator>{''.join(acts)}</actuator>
  <sensor>{''.join(sens)}<framepos name="torso_pos" objtype="body" objname="torso"/></sensor>
</mujoco>"""


def build(fine=1, **kw):
    """fine > 1：複雜化尺度版本（每節骨 = fine 節小骨，每根線 = fine 根纖維），見 dog_fine.py。"""
    if fine and fine > 1:
        import dog_fine
        m = mujoco.MjModel.from_xml_string(dog_fine.mjcf_fine(n=fine, **kw))
    else:
        m = mujoco.MjModel.from_xml_string(mjcf(**kw))
    d = mujoco.MjData(m)
    return m, d


def set_stand(m, d, z=0.0):
    """把關節設到站姿，算出各線的「站姿長度」，並讓軀幹剛好讓腳著地。"""
    mujoco.mj_resetData(m, d)
    for L in LEGS:
        fr = "F" if SIGN[L][0] > 0 else "R"
        d.joint(f"{L}_abd").qpos = SIGN[L][1] * SPLAY; d.joint(f"{L}_hip").qpos = STAND[fr][0]; d.joint(f"{L}_knee").qpos = STAND[fr][1]
    mujoco.mj_forward(m, d)
    foot_z = min(d.geom(f"{L}_foot").xpos[2] for L in LEGS) - R_FOOT
    d.qpos[2] -= foot_z - 0.001 - z
    mujoco.mj_forward(m, d)
    return d.ten_length.copy()

# ----------------------------------------------------------------------------
# 2. 控制：CPG（關節空間）→ 線長（幾何映射）+ 前庭反射
# ----------------------------------------------------------------------------
# 先在關節空間產生步態：髖前後擺 + 擺動相抬腳（屈膝），再用「線長–關節角」的幾何關係
#（力臂矩陣 J = dL/dq，在站姿數值求出）換成 16 個捲線目標長度。每根線再多收 tone·STROKE，
# 拮抗兩根同時繃緊 = 關節剛度（共收縮），剛度來源就是魚線本身的彈性。
# 參數（前、後各一組）：頻率 f；髖振幅 ah、髖偏置 bh；抬腳幅度 ak、膝偏置 bk、抬腳相位 pk（rad）
# 另加兩個「前庭反射」增益：每條腿只看軀幹的俯仰/側傾（像內耳），低的那一側伸膝撐起。
PNAMES = ["f", "ah_F", "bh_F", "ak_F", "bk_F", "pk_F", "ah_R", "bh_R", "ak_R", "bk_R", "pk_R", "tone", "k_pitch", "k_roll"]
P0 = np.array([2.5, 0.3, 0.0, 0.3, 0.0, -0.8, 0.3, 0.0, 0.3, 0.0, -0.8, 0.3, 1.0, 1.0])   # 粗掃描找到的可走起點
LO = np.array([0.8, 0.0, -0.4, 0.0, -0.4, -3.2, 0.0, -0.4, 0.0, -0.4, -3.2, 0.0, 0.0, 0.0])
HI = np.array([4.0, 0.6, 0.4, 1.0, 0.4, 3.2, 0.6, 0.4, 1.0, 0.4, 3.2, 1.0, 3.0, 3.0])
PHASE = {"FL": 0.0, "RR": 0.0, "FR": math.pi, "RL": math.pi}   # 對角小跑（trot）
STROKE = 0.03          # 共收縮的最大收線量 (m)
_J = {}


def moment_arms(m):
    """數值求 dL/dq：16 根線 × 每腿 (髖, 膝)。只依幾何，與線剛度無關。"""
    key = (m.ntendon, m.nbody, m.nu, round(float(m.body_mass.sum()), 6), round(float(m.tendon_lengthspring.sum()), 6))
    if key not in _J:
        d = mujoco.MjData(m); set_stand(m, d); L0 = d.ten_length.copy()
        J = np.zeros((m.ntendon, 2 * len(LEGS)))
        for li, L in enumerate(LEGS):
            for j, jn in enumerate(("hip", "knee")):
                adr = m.jnt_qposadr[m.joint(f"{L}_{jn}").id]
                d.qpos[adr] += 1e-4; mujoco.mj_fwdPosition(m, d)
                J[:, 2 * li + j] = (d.ten_length - L0) / 1e-4
                d.qpos[adr] -= 1e-4
        mujoco.mj_fwdPosition(m, d)
        _J[key] = J
    return _J[key]


def joint_targets(p, t, tilt=(0.0, 0.0)):
    """回傳每腿 (Δ髖, Δ膝)（相對站姿，rad）。tilt = (軀幹前端 z 分量, 左側 z 分量)，負 = 那側低。"""
    f = p[0]; dq = np.zeros(2 * len(LEGS))
    nose_z, left_z = tilt
    for li, L in enumerate(LEGS):
        fx, sy = SIGN[L]
        o = 1 if fx > 0 else 6
        kdir = 1 if fx > 0 else -1                       # 屈膝方向（前腿 +、後腿 −）
        ph = 2 * math.pi * f * t + PHASE[L]
        fwd = p[o + 1] + p[o] * math.sin(ph) - 0.5 * p[12] * nose_z   # 腳往前的量（rad）；往前栽時四腳都往前伸去接
        lift = p[o + 2] * max(0.0, math.cos(ph + p[o + 4]))   # 往前擺時抬腳
        ext = -p[12] * fx * nose_z - p[13] * sy * left_z  # 前庭反射：這側低了 -> 伸膝
        dq[2 * li] = -fwd                                 # 髖關節 + = 腳往後
        dq[2 * li + 1] = kdir * (p[o + 3] + lift - ext)
    return dq


def controls(p, t, L0, J, cut=(), tilt=(0.0, 0.0)):
    ctrl = L0 + J @ joint_targets(p, t, tilt) - STROKE * p[11]
    for i in cut:
        ctrl[i] = L0[i] + 0.2       # 斷線：目標長度遠大於實際長度 -> 永遠鬆弛（力 = 0）
    return ctrl


def rollout(m, d, p, T=5.0, cut=(), cut_at=None, push=None, record_every=0, settle=0.5, stop_on_fall=False):
    """回傳 (前進距離 m, 是否跌倒, 記錄, 跌倒時刻 s)。push=(t, F_y N, 時長 s) 側推。"""
    J = moment_arms(m)
    L0 = set_stand(m, d)
    n = int(T / m.opt.timestep); nset = int(settle / m.opt.timestep)
    rec = []; fell = False; t_fall = T; x0 = d.qpos[0]
    tid = m.body("torso").id
    body_geoms = {m.geom("torso_g").id, m.geom("head").id}
    for k in range(nset + n):
        t = max(0.0, (k - nset) * m.opt.timestep)
        active_cut = cut if (cut_at is None or t >= cut_at) else ()
        if k < nset:
            d.ctrl[:] = L0 - STROKE * p[11]          # 先站穩
        else:
            d.ctrl[:] = controls(p, t, L0, J, active_cut, tilt=(d.xmat[tid][6], d.xmat[tid][7]))
        d.xfrc_applied[tid] = 0
        if push is not None and k >= nset and push[0] <= t < push[0] + push[2]:
            d.xfrc_applied[tid, 1] = push[1]
        mujoco.mj_step(m, d)
        if k == nset:
            x0 = d.qpos[0]
        if d.xmat[tid][8] < 0.5 or d.qpos[2] < 0.12 or any((d.contact[i].geom1 in body_geoms and m.geom_bodyid[d.contact[i].geom2] == 0) or (d.contact[i].geom2 in body_geoms and m.geom_bodyid[d.contact[i].geom1] == 0) for i in range(d.ncon)):
            if not fell:
                t_fall = t
            fell = True                                   # 軀幹傾斜 >60°、貼地，或軀幹/頭碰到地面（不算碰到自己的腿）= 跌倒
            if stop_on_fall:
                break
        if record_every and k % record_every == 0:
            rec.append(snapshot(m, d, t, k >= nset))
    return float(d.qpos[0] - x0), fell, rec, t_fall


def snapshot(m, d, t, walking):
    return dict(t=round(t, 3), xpos=d.xpos[1:].round(4).tolist(), xquat=d.xquat[1:].round(4).tolist(),
                ten=[d.wrap_xpos.reshape(-1, 3)[d.ten_wrapadr[i]:d.ten_wrapadr[i] + d.ten_wrapnum[i]].round(4).tolist() for i in range(m.ntendon)],
                force=(-d.actuator_force).round(2).tolist(),
                contact=[d.contact[i].pos.round(4).tolist() for i in range(d.ncon)])


# ----------------------------------------------------------------------------
# 3. 優化與實驗
# ----------------------------------------------------------------------------
_M = {}


def _fit(args):
    p, kw, T, seed = args
    key = json.dumps(kw, sort_keys=True)
    if key not in _M:
        _M[key] = build(**kw)
    m, d = _M[key]
    dist, _, _, tf = rollout(m, d, p, T=T, stop_on_fall=True)
    # 第二個情境：側推（15 N × 0.15 s，約 0.7 m/s 的側向衝量），獎勵不怕推
    dist2, _, _, tf2 = rollout(m, d, p, T=T, push=(1.5, 15.0 * (1 if seed % 2 else -1), 0.15), stop_on_fall=True)
    # 前進距離 − 跌倒懲罰（越早跌罰越重；連續值讓演化有梯度）
    return 0.5 * (dist + dist2) - 1.0 * ((1 - tf / T) + (1 - tf2 / T))


def train(kw, gens=40, pop=24, sigma=0.08, lr=0.25, T=4.0, seed=0, workers=4, log=print):
    from multiprocessing import Pool
    rng = np.random.default_rng(seed)
    span = HI - LO
    th = (P0 - LO) / span
    best = (-1e9, th.copy())
    with Pool(workers) as pool:
        for g in range(gens):
            eps = rng.normal(0, 1, (pop // 2, th.size)); eps = np.concatenate([eps, -eps])
            cand = np.clip(th + sigma * eps, 0, 1)
            f = np.array(pool.map(_fit, [(LO + c * span, kw, T, g) for c in cand]))
            r = (np.argsort(np.argsort(f)) / (pop - 1) - 0.5)
            th = np.clip(th + lr / (pop * sigma) * (r @ eps) * sigma, 0, 1)
            i = int(np.argmax(f))
            if f[i] > best[0]:
                best = (float(f[i]), cand[i].copy())
            log(f"[train {kw.get('line_k')}] gen {g+1:3d}  best-of-gen {f[i]:+.3f}  mean {f.mean():+.3f}  best {best[0]:+.3f}")
        # 最後挑選：「單次最佳樣本」可能只是運氣好，與 ES 的均值一起在 8 個種子上重新評估，取平均較高者
        finals = [best[1], th]
        scores = [float(np.mean(pool.map(_fit, [(LO + c * span, kw, T, s) for s in range(100, 108)]))) for c in finals]
    log(f"[train {kw.get('line_k')}] re-eval best-sample {scores[0]:+.3f}  es-mean {scores[1]:+.3f}")
    j = int(np.argmax(scores))
    return LO + finals[j] * span, scores[j]


def write_scene(path, m, scenario, line, line_k, p, rk, rec):
    json.dump(dict(scenario=scenario, line=line, line_k=line_k, params=np.asarray(p).tolist(), dt=0.02,
                   bodies=[m.body(i).name for i in range(1, m.nbody)],
                   geoms=[dict(name=m.geom(i).name, body=int(m.geom_bodyid[i]) - 1, type=int(m.geom_type[i]), size=m.geom_size[i].round(4).tolist(),
                               pos=m.geom_pos[i].round(4).tolist(), quat=m.geom_quat[i].round(4).tolist(), rgba=m.geom_rgba[i].round(3).tolist())
                          for i in range(m.ngeom)],
                   tendons=[m.tendon(i).name for i in range(m.ntendon)], cut=list(rk.get("cut", ())), cut_at=rk.get("cut_at"),
                   push=rk.get("push"), f_max=float(-m.actuator_forcerange[0][0]), frames=rec),
              open(path, "w"), separators=(",", ":"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "train", "eval", "all"])
    ap.add_argument("--gens", type=int, default=40); ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--out", default="dog_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "dog_log.txt"), "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    if a.mode == "check":
        m, d = build()
        L0 = set_stand(m, d)
        log(f"nbody {m.nbody} njnt {m.njnt} ntendon {m.ntendon} nu {m.nu} mass {sum(m.body_mass):.2f} kg  stand tendon len {np.round(L0[:4], 4)}")
        dist, fell, _, _ = rollout(m, d, P0 * np.r_[1, np.zeros(10), 1, 1, 1], T=2.0)
        log(f"stand still 2 s: dx {dist:+.3f} m fell {fell} torso z {d.qpos[2]:.3f}")
        for i in range(4):
            set_stand(m, d); q0 = np.array([d.joint(f"FL_{j}").qpos[0] for j in ("hip", "knee")])
            d.ctrl[:] = L0; d.ctrl[i] = L0[i] - 0.02
            d.qpos[2] += 0.2; m.opt.gravity[2] = 0
            for _ in range(300): mujoco.mj_step(m, d)
            m.opt.gravity[2] = -9.81
            q1 = np.array([d.joint(f"FL_{j}").qpos[0] for j in ("hip", "knee")])
            log(f"pull FL {MUSCLES[i]:8s}: d(hip, knee) = {np.round(q1 - q0, 3)}  force {-d.actuator_force[i]:.1f} N")
        return
    lines = {"soft": 300.0, "nylon": 3000.0, "dyneema": 30000.0}
    res = dict(params={}, eval=[])
    if a.mode in ("train", "all"):
        for nm, k in lines.items():
            p, fbest = train(dict(line_k=k), gens=a.gens, pop=a.pop, workers=a.workers, T=a.T, log=log)
            res["params"][nm] = dict(p=p.round(4).tolist(), fit=fbest)
            json.dump(res, open(os.path.join(a.out, "dog_result.json"), "w"), indent=1)
    else:
        res = json.load(open(os.path.join(a.out, "dog_result.json"))); res["eval"] = []
    # 評估：每種線剛度用自己優化出的步態；剪斷 FL 髖伸線 / RR 膝線；側推；崎嶇地面
    scen = [("intact", {}), ("cut_FL_hip_ext", dict(cut=(1,), cut_at=2.0)), ("cut_RR_knee", dict(cut=(14, 15), cut_at=2.0)),
            ("push_20N", dict(push=(2.0, 20.0, 0.15))), ("push_40N", dict(push=(2.0, 40.0, 0.15))), ("rough", dict(rough=True))]
    for nm, k in lines.items():
        p = np.array(res["params"][nm]["p"])
        for sn, kw in scen:
            m, d = build(line_k=k, floor_rough=kw.get("rough", False))
            rk = {kk: v for kk, v in kw.items() if kk != "rough"}
            dist, fell, rec, tf = rollout(m, d, p, T=8.0, record_every=10, **rk)
            res["eval"].append(dict(line=nm, line_k=k, scenario=sn, dist_m=round(dist, 3), speed_m_s=round(dist / 8.0, 3), fell=fell, t_fall_s=round(tf, 2) if fell else None,
                                    mean_tension_N=round(float(np.mean([np.mean(r["force"]) for r in rec[-200:]])), 2)))
            log(json.dumps(res["eval"][-1]))
            write_scene(os.path.join(a.out, f"scene_{nm}_{sn}.json"), m, sn, nm, k, p, rk, rec)
            json.dump(res, open(os.path.join(a.out, "dog_result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
