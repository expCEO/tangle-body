# -*- coding: utf-8 -*-
"""
第 14 章：LLM 在迴路中，即時驅動大規模纏繞體（closed-loop LLM × scaled tangle bodies）
==================================================================================
第 13 章的瓶頸是小腦：一個 437 參數、靠 ES 進化的 MLP，就算拿到完美航點，方向餘弦也只有 0.55；
而且 8 維意圖經過固定隨機編碼廣播給所有肌肉（單一全局通道），到 1,000 條肌肉就學不動。
這裡換成三個改動，都跟肌肉數無關、可以直接放大到 1,000–10,000 條：

  L1 局部反射（1 kHz）  每條肌肉：u = clip(d_區 + k_s·(應變 − 靜息應變), 0, 1)
                       —— 牽張反射（myotatic reflex），只用自己的長度，沒有可學參數。
  D2′ 分區調制          把肌肉按空間位置分成 R 區（k-means），上層對每區輸出一個驅動 d_r ∈ [0,1]。
                       取代第 13 章「一個 8 維向量經隨機碼廣播給全部肌肉」。
  L2 小腦 = 內部模型    1) 運動牙牙學語（motor babbling）：隨機區驅動 → 量末端位移，擬合前向模型
                          Δ = Θᵀ φ(d)（隨機特徵 + 線性 + 平方項，閉式嶺回歸）。
                       2) 10 Hz 控制：在 d ∈ [0,1]^R 上做投影梯度，求 f(d) ≈ 目標指令，
                          再加積分器吃掉模型誤差（Kawato 的 feedback-error learning 思路）。
                       3) 線上可塑性：每 100 ms 用實際觀測到的 (d, Δ) 對 Θ 做遞迴最小平方（RLS，遺忘因子），
                          身體被剪斷後，內部模型自己跟著改。
  L3 LLM（~1 Hz）      看任務文字 + 當前末端位置/誤差/身體狀態（純文字），輸出下一個航點 JSON。
                       同一個 T4 上一次批次服務 B 具身體的 B 段對話。

模式：
  babble   在一具身體上牙牙學語，報告可達工作空間和前向模型精度
  bench    批次身體吞吐（含小腦），1k / 4k / 10k 肌肉
  run      主實驗：任務 × 指令來源（oracle / 開環 LLM / 閉環 LLM）× 身體規模 × 中途損傷，
           存逐幀末端軌跡、LLM 對話紀錄、指標；挑幾段存全身節點軌跡給 3D 回放
本地沒有 GPU / LLM 時加 --fake-llm（規則式規劃器代替 LLM）跑通流程。
"""
from __future__ import annotations
import argparse, base64, json, math, os, re, time
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # 與 PyTorch（LLM）共用同一張 T4
import numpy as np
import jax, jax.numpy as jnp
from tangle_sim2 import Rates, build_body, phys_step, edge_forces

RATES = Rates()
N_PHYS = RATES.n_phys            # 10  物理子步 / 反射步
N_REFLEX = RATES.n_reflex        # 100 反射步 / 腦步
K_STRETCH = float(os.environ.get("K_STRETCH", 0.5))  # 牽張反射增益
FRAME_EVERY = 10                 # 3D 回放：每 10 ms 一幀


# ----------------------------------------------------------------------------
# 1. 身體 + 分區
# ----------------------------------------------------------------------------

def kmeans(X, k, iters=30, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
        for j in range(k):
            if np.any(lab == j):
                C[j] = X[lab == j].mean(0)
    return lab


def make_body(n, R, seed=0, settle_T=1.5):
    body = build_body(n, seed)
    m = body["mi"].shape[0]
    # 靜息：肌肉全放鬆，重力下垂
    alive = jnp.ones((m,)); act = jnp.zeros((m,))
    st = jax.jit(lambda c: jax.lax.scan(lambda c, _: (phys_step(c, act, alive, body, RATES.dt_phys), None), c, None,
                                        length=int(settle_T / RATES.dt_phys))[0])
    x, _ = st((body["pos0"], jnp.zeros_like(body["pos0"])))
    body = dict(body); body["pos0"] = x
    _, l, _ = edge_forces(x, body["mi"], body["mj"], body["ml0"], 0.0)
    body["strain0"] = l / body["ml0"] - 1
    mid = np.asarray(0.5 * (x[body["mi"]] + x[body["mj"]]))
    body["region"] = jnp.asarray(kmeans(mid, R, seed=seed))
    body["R"] = R
    body["home"] = x[body["end"]].mean(0)
    return body


def tip(x, body):
    e = body["end"][:, None]
    return jnp.sum(x * e, 0) / jnp.sum(body["end"])


def run_drive(body, state, d, alive, record=False):
    """把區驅動 d (R,) 保持 100 ms：100 個反射步 × 10 個物理子步。state=(x, v, act)。"""
    act_decay = 1 - jnp.exp(-RATES.dt_phys / RATES.tau_act)
    dm = d[body["region"]]

    def reflex(c, _):
        x, v, act = c
        _, l, _ = edge_forces(x, body["mi"], body["mj"], body["ml0"], 0.0)
        u = jnp.clip(dm + K_STRETCH * (l / body["ml0"] - 1 - body["strain0"]), 0.0, 1.0) * alive

        def phys(c2, _):
            x, v, act = c2
            act = act + act_decay * (u - act)
            x, v = phys_step((x, v), act, alive, body, RATES.dt_phys)
            return (x, v, act), None
        (x, v, act), _ = jax.lax.scan(phys, (x, v, act), None, length=N_PHYS)
        return (x, v, act), ((x, act) if record else None)
    state, rec = jax.lax.scan(reflex, state, None, length=N_REFLEX)
    if record:
        xs, acts = rec
        return state, (xs[FRAME_EVERY - 1::FRAME_EVERY], acts[FRAME_EVERY - 1::FRAME_EVERY])
    return state, None


def init_state(body):
    m = body["mi"].shape[0]
    return (body["pos0"], jnp.zeros_like(body["pos0"]), jnp.zeros((m,)))


# ----------------------------------------------------------------------------
# 2. 小腦：前向模型 + 逆解 + 積分器 + RLS 線上可塑性
# ----------------------------------------------------------------------------
NF = 96   # 隨機特徵數


def feat_params(R, seed=0):
    rng = np.random.default_rng(seed + 11)
    return dict(W=jnp.asarray(rng.normal(0, 2.0 / math.sqrt(R), (NF, R)), jnp.float32),
                b=jnp.asarray(rng.uniform(-1, 1, NF), jnp.float32))


def phi(d, fp):
    return jnp.concatenate([jnp.ones((1,)), d, d * d, jnp.tanh(fp["W"] @ (2 * d - 1) + fp["b"])])


def babble(body, n_samples=256, hold=4, seed=0, batch=64):
    """隨機區驅動，保持 hold×100 ms，記錄末端相對靜息的位移（mm）。回傳 D (N,R), Y (N,3)。"""
    R = body["R"]; m = body["mi"].shape[0]
    alive = jnp.ones((m,))
    rng = np.random.default_rng(seed)
    # 稀疏 + 稠密混合：一半樣本只開幾個區，一半全區隨機
    D = rng.uniform(0, 1, (n_samples, R)) * (rng.uniform(0, 1, (n_samples, R)) < rng.choice([0.15, 0.4, 1.0], (n_samples, 1)))
    D = D.astype(np.float32)

    def one(d):
        s = init_state(body)
        def k(s, _):
            s, _ = run_drive(body, s, d, alive); return s, tip(s[0], body)
        s, tips = jax.lax.scan(k, s, None, length=hold)
        return (tips[-1] - body["home"]) * 1000, jnp.linalg.norm(s[1][body["end"]], axis=-1).mean() * 1000
    f = jax.jit(jax.vmap(one))
    Y, V = [], []
    for i in range(0, n_samples, batch):
        y, v = f(jnp.asarray(D[i:i + batch])); Y.append(np.asarray(y)); V.append(np.asarray(v))
    return D, np.concatenate(Y), np.concatenate(V)


def fit_forward(D, Y, fp, lam=1e-2):
    P = np.asarray(jax.vmap(lambda d: phi(d, fp))(jnp.asarray(D)))
    A = P.T @ P + lam * len(P) * np.eye(P.shape[1]); A[0, 0] -= lam * len(P)
    Theta = np.linalg.solve(A, P.T @ Y)
    Pinv = np.linalg.inv(A)                       # RLS 初始協方差（未縮放）
    return jnp.asarray(Theta, jnp.float32), jnp.asarray(Pinv, jnp.float32)


def inverse(Theta, fp, goal_mm, d0, steps=25, lr=0.05, effort=2e-3):
    """投影梯度：min ||f(d) - goal||² + effort·||d||²，d ∈ [0,1]^R，從上一步的 d 熱啟動。"""
    def loss(d):
        return jnp.sum((phi(d, fp) @ Theta - goal_mm) ** 2) + effort * jnp.sum(d * d) * 100
    g = jax.grad(loss)

    def step(d, _):
        gd = g(d)
        return jnp.clip(d - lr * gd / (jnp.linalg.norm(gd) + 1e-6), 0.0, 1.0), None
    d, _ = jax.lax.scan(step, d0, None, length=steps)
    return d


def rls_update(Theta, P, x, y, lam=0.995):
    Px = P @ x
    k = Px / (lam + x @ Px)
    Theta = Theta + jnp.outer(k, y - x @ Theta)
    P = (P - jnp.outer(k, Px)) / lam
    return Theta, P


def cereb_step(body, fp, carry, goal_mm, alive, ki=0.35, adapt=True, record=False):
    """一個 100 ms 腦步：小腦算 d，身體跑 100 ms，觀測後更新積分器與 RLS。goal_mm：相對靜息的目標（mm）。"""
    state, d_prev, integ, Theta, P = carry
    cmd = goal_mm + integ                               # 給逆模型的指令 = 目標 + 積分補償
    d = inverse(Theta, fp, cmd, d_prev)
    state, rec = run_drive(body, state, d, alive, record)
    p = (tip(state[0], body) - body["home"]) * 1000
    err = goal_mm - p
    integ = jnp.clip(integ + ki * err, -25.0, 25.0)
    if adapt:
        Theta, P = rls_update(Theta, P, phi(d, fp), p)
    return (state, d, integ, Theta, P), p, d, rec


# ----------------------------------------------------------------------------
# 3. 任務：自然語言 + 腳本化的真值航點
# ----------------------------------------------------------------------------

def tasks_for(ws):
    """ws: 工作空間每軸 (lo, hi)（mm，babbling 的 5–95 百分位）。纏繞體掛在架子上，上下可達範圍遠大於左右前後，
    所以任務按各軸自己的範圍縮放。回傳 list(dict(id, text, waypoints))。"""
    c = [(lo + hi) / 2 for lo, hi in ws]
    h = [0.3 * (hi - lo) for lo, hi in ws]          # 各軸半幅
    cx, cy, cz = c; hx, hy, hz = h
    r = lambda v: round(float(v), 1)
    T = []
    rect = [(cx - hx, cy, cz - hz), (cx + hx, cy, cz - hz), (cx + hx, cy, cz + hz), (cx - hx, cy, cz + hz), (cx - hx, cy, cz - hz)]
    T.append(dict(id="rectangle", text=f"Trace a rectangle in the vertical x-z plane at y = {r(cy)}: corners "
                  + ", ".join(f"({r(p[0])}, {r(p[1])}, {r(p[2])})" for p in rect[:4])
                  + ". Start at the first corner, visit them in order, and return to the first corner to close it.", waypoints=rect))
    tri = [(cx, cy + hy, cz), (cx + hx, cy - hy, cz), (cx - hx, cy - hy, cz), (cx, cy + hy, cz)]
    T.append(dict(id="triangle", text=f"Draw a triangle in the horizontal plane at height z = {r(cz)}: front apex "
                  f"({r(cx)}, {r(cy + hy)}, {r(cz)}), then back-right ({r(cx + hx)}, {r(cy - hy)}, {r(cz)}), then back-left "
                  f"({r(cx - hx)}, {r(cy - hy)}, {r(cz)}), then back to the apex.", waypoints=tri))
    bea = [(cx + hx, cy, cz + hz), (cx, cy + hy, cz - hz), (cx - hx, cy - hy, cz)]
    T.append(dict(id="beacons", text="Touch three beacons in order, then return to rest (0, 0, 0): "
                  + "; ".join(f"beacon {i + 1} at ({r(p[0])}, {r(p[1])}, {r(p[2])})" for i, p in enumerate(bea)) + ".",
                  waypoints=bea + [(0.0, 0.0, 0.0)]))
    zig = [(cx - hx + i * hx / 2, cy, cz + (hz if i % 2 else -hz)) for i in range(5)]
    T.append(dict(id="zigzag", text=f"Make a zig-zag through 5 points from left to right in the x-z plane: "
                  + ", ".join(f"({r(p[0])}, {r(p[1])}, {r(p[2])})" for p in zig) + ".", waypoints=zig))
    T.append(dict(id="hold", text=f"Go to ({r(cx + hx)}, {r(cy)}, {r(cz + hz)}) and hold that position as steadily as you can, "
                  f"correcting any drift, until the end.", waypoints=[(cx + hx, cy, cz + hz)] * 5))
    for t in T:
        t["waypoints"] = [list(map(float, w)) for w in t["waypoints"]]
    return T


# ----------------------------------------------------------------------------
# 4. LLM 規劃器（批次，多段對話）
# ----------------------------------------------------------------------------
SYS = ("You are the cortex of a soft robot made of {n} tangled artificial muscles hanging from a frame. A cerebellum "
       "below you turns a 3D target point into muscle commands. You only choose target points for the tip. "
       "Coordinates are millimetres relative to the tip's rest position: x right(+)/left(-), y forward(+)/back(-), "
       "z up(+)/down(-). Reachable box: x {x0:.0f}..{x1:.0f}, y {y0:.0f}..{y1:.0f}, z {z0:.0f}..{z1:.0f}. "
       "The cerebellum is imperfect: the tip often stops short or drifts, and muscles can be cut. "
       "Each turn you get the tip position after the last second. Reply with ONE JSON object and nothing else: "
       '{{"target":[x,y,z],"done":false,"note":"<=12 words"}}. Set done=true only when the whole task is finished.')


def obs_text(t, task, p, tgt, alive_frac, hist):
    s = (f"t={t:.0f}s. Tip at ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}). ")
    if tgt is not None:
        e = np.linalg.norm(np.asarray(p) - np.asarray(tgt))
        s += f"Your last target was ({tgt[0]:.0f}, {tgt[1]:.0f}, {tgt[2]:.0f}); miss {e:.1f} mm. "
    if alive_frac < 0.999:
        s += f"WARNING: only {alive_frac * 100:.0f}% of muscles still work. "
    return s + "Next target?"


def parse_json(s, fallback):
    m = re.search(r"\{.*?\}", s, re.S)
    try:
        j = json.loads(m.group(0))
        t = [float(v) for v in j["target"]][:3]
        assert len(t) == 3 and all(np.isfinite(t))
        return t, bool(j.get("done", False)), str(j.get("note", ""))[:80], True
    except Exception:
        nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", s)][:3]
        if len(nums) == 3:
            return nums, False, "", False
        return list(fallback), False, "", False


class LLM:
    """批次生成，並逐 token 記錄（推理段 <think>…</think> 與輸出段分開，每個 token 的生成時刻）。"""
    def __init__(self, name, think=False):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessor
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name); self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).cuda().eval()
        self.name = name; self.think = think; self.last_trace = []

        class Clock(LogitsProcessor):
            def __init__(s2): s2.t = []
            def __call__(s2, ids, scores):
                s2.t.append(time.time()); return scores
        self.Clock = Clock

    def chat(self, convs, max_new=60):
        kw = dict(enable_thinking=self.think) if "qwen3" in self.name.lower() else {}
        txt = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, **kw) for c in convs]
        e = self.tok(txt, return_tensors="pt", padding=True).to("cuda")
        clk = self.Clock(); t0 = time.time()
        with self.torch.no_grad():
            g = self.model.generate(**e, max_new_tokens=max_new + (640 if self.think else 0), do_sample=False,
                                    logits_processor=[clk])
        clk.t.append(time.time())
        gen = g[:, e["input_ids"].shape[1]:]
        outs, self.last_trace = [], []
        stop = {self.tok.pad_token_id, self.tok.eos_token_id}
        for row in gen.tolist():
            toks, inside = [], False
            for k, tid in enumerate(row):
                if tid in stop:
                    break
                piece = self.tok.decode([tid], skip_special_tokens=False)
                # 第 k 個 token 在第 k+1 次 logits 呼叫（或結束）時已經生成
                ms = round((clk.t[min(k + 1, len(clk.t) - 1)] - t0) * 1000)
                if "<think>" in piece:
                    inside = True; continue
                if "</think>" in piece:
                    inside = False; continue
                toks.append([piece, ms, 1 if inside else 0])
            think = "".join(p for p, _, th in toks if th).strip()
            ans = "".join(p for p, _, th in toks if not th).strip()
            outs.append(ans)
            self.last_trace.append(dict(think=think, answer=ans, tokens=toks, n_think=sum(th for *_, th in toks),
                                        n_answer=sum(1 - th for *_, th in toks), latency_ms=round((clk.t[-1] - t0) * 1000)))
        return outs


class FakeLLM:
    """規則式規劃器（本地除錯用）：從任務文字裡抽出座標，順序執行；閉環時過衝補償。"""
    name = "fake-rule"

    def chat(self, convs, max_new=60):
        out = []
        for c in convs:
            task = c[1]["content"].split(" t=0s.")[0]
            pts = [tuple(map(float, m)) for m in re.findall(r"\((-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\)", task)]
            turn = sum(1 for x in c if x["role"] == "assistant")
            p = pts[min(turn, len(pts) - 1)] if pts else (0, 0, 0)
            out.append(json.dumps(dict(target=list(p), done=turn >= len(pts), note="fake")))
        th = "The tip missed the target a bit, so I keep going to the next waypoint."
        self.last_trace = [dict(think=th, answer=o, tokens=[[w + " ", 20 * k, 1] for k, w in enumerate(th.split())] +
                                [[o, 400, 0]], n_think=len(th.split()), n_answer=1, latency_ms=420) for o in out]
        return out


# ----------------------------------------------------------------------------
# 5. 主實驗
# ----------------------------------------------------------------------------

def b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def prepare_body(n, R, seed, n_babble, log):
    t0 = time.time()
    body = make_body(n, R, seed)
    D, Y, V = babble(body, n_babble, seed=seed)
    fp = feat_params(R, seed)
    ntr = int(0.8 * len(D))
    Th, _ = fit_forward(D[:ntr], Y[:ntr], fp)
    pred = np.asarray(jax.vmap(lambda d: phi(d, fp) @ Th)(jnp.asarray(D[ntr:])))
    err = float(np.linalg.norm(pred - Y[ntr:], axis=-1).mean())
    spread = float(np.linalg.norm(Y[ntr:] - Y[ntr:].mean(0), axis=-1).mean())
    Theta, P = fit_forward(D, Y, fp)
    lo, hi = np.percentile(Y, 5, 0), np.percentile(Y, 95, 0)
    ws = [(float(lo[i]), float(hi[i])) for i in range(3)]
    info = dict(n_muscles=n, regions=R, babble_samples=len(D), forward_err_mm=round(err, 2),
                forward_spread_mm=round(spread, 2), workspace_mm=[[round(a, 1), round(b, 1)] for a, b in ws],
                residual_tip_speed_mm_s=round(float(np.median(V)), 2), prep_s=round(time.time() - t0, 1))
    log(f"[body n={n}] {json.dumps(info)}")
    return body, fp, Theta, P, ws, info


def run_batch(bodyinfo, tasks, modes, llm, seconds, cut_at, cut_frac, seed, record_ids, log):
    """B = len(tasks)×len(modes)×(完好/損傷) 段平行回合，同一具身體。每 1 s（10 個腦步）LLM 決策一次。"""
    body, fp, Theta0, P0, ws, binfo = bodyinfo
    n = int(body["mi"].shape[0])
    eps = [(t, md, dmg) for dmg in (False, True) for t in tasks for md in modes]
    B = len(eps)
    alive_full = jnp.ones((n,))
    cutmask = (jax.random.uniform(jax.random.PRNGKey(seed + 7), (n,)) > cut_frac).astype(jnp.float32)
    st0 = init_state(body)
    carry = (jax.tree_util.tree_map(lambda a: jnp.broadcast_to(a, (B,) + a.shape), st0),
             jnp.zeros((B, body["R"])), jnp.zeros((B, 3)),
             jnp.broadcast_to(Theta0, (B,) + Theta0.shape), jnp.broadcast_to(P0, (B,) + P0.shape))

    def second(carry, goal, alive):
        def k(c, _):
            c, p, d, _ = cereb_step(body, fp, c, goal, alive)
            return c, (p, d)
        return jax.lax.scan(k, carry, None, length=10)
    sec = jax.jit(jax.vmap(second, in_axes=(0, 0, 0)))

    def second_rec(carry, goal, alive):
        def k(c, _):
            c, p, d, rec = cereb_step(body, fp, c, goal, alive, record=True)
            return c, (p, d, rec)
        return jax.lax.scan(k, carry, None, length=10)
    sec_rec = jax.jit(second_rec)
    rec_idx = [i for i, (t, md, dmg) in enumerate(eps) if (t["id"], md, dmg) in record_ids]
    frames = {i: ([], []) for i in rec_idx}

    # 對話初始化
    x0, x1 = ws[0]; y0, y1 = ws[1]; z0, z1 = ws[2]
    sysmsg = SYS.format(n=n, x0=x0, x1=x1, y0=y0, y1=y1, z0=z0, z1=z1)
    convs = [[dict(role="system", content=sysmsg), dict(role="user", content="TASK: " + t["text"] + " " +
              obs_text(0, t, [0, 0, 0], None, 1.0, []))] for t, md, dmg in eps]
    goals = np.zeros((B, 3), np.float32)
    plan_open = {}
    traj = [[] for _ in range(B)]; tgts = [[] for _ in range(B)]; notes = [[] for _ in range(B)]
    done = np.zeros(B, bool); llm_time = 0.0; sim_time = 0.0; parse_ok = []
    step_of = np.zeros(B, int)
    for sec_i in range(seconds):
        # --- 決策 ---
        need = [i for i, (t, md, dmg) in enumerate(eps) if md == "closed" and not done[i]]
        need_open = [i for i, (t, md, dmg) in enumerate(eps) if md == "open" and sec_i == 0]
        if llm is not None and (need or need_open):
            t0 = time.time()
            if need_open:
                # 開環：一次給出全部航點
                oc = [[convs[i][0], dict(role="user", content="TASK: " + eps[i][0]["text"] +
                       " Plan the whole task now as a JSON list of target points [[x,y,z],...] (at most 10). Output only the list.")]
                      for i in need_open]
                outs = llm.chat(oc, max_new=160) if not isinstance(llm, FakeLLM) else \
                    [json.dumps(eps[i][0]["waypoints"]) for i in need_open]
                for i, s in zip(need_open, outs):
                    nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", s)]
                    pts = [nums[j:j + 3] for j in range(0, len(nums) - 2, 3)][:10] or [[0, 0, 0]]
                    plan_open[i] = pts; notes[i].append(dict(t=0, raw=s.strip()[:400]))
                    parse_ok.append(len(nums) >= 3 and len(nums) % 3 == 0)
            if need:
                outs = llm.chat([convs[i] for i in need])
                trace = getattr(llm, "last_trace", None) or [None] * len(outs)
                for i, s, tr in zip(need, outs, trace):
                    tg, dn, note, ok = parse_json(s, goals[i]); parse_ok.append(ok)
                    prompt = convs[i][-1]["content"]
                    convs[i].append(dict(role="assistant", content=s.strip()))
                    goals[i] = np.clip(tg, -60, 60)
                    nt = dict(t=sec_i, target=[round(v, 1) for v in goals[i].tolist()], note=note, done=dn)
                    if tr is not None:   # 完整記錄：這一輪看到的觀測、推理、輸出、逐 token 時刻
                        nt.update(prompt=prompt, **tr)
                    notes[i].append(nt)
                    if dn:
                        done[i] = True
            llm_time += time.time() - t0
        for i, (t, md, dmg) in enumerate(eps):
            if md == "oracle":
                goals[i] = t["waypoints"][min(sec_i, len(t["waypoints"]) - 1)]
            elif md == "open":
                pl = plan_open.get(i, [[0, 0, 0]]); goals[i] = pl[min(sec_i, len(pl) - 1)]
            elif md == "none":
                goals[i] = 0
        # --- 身體 1 s ---
        alive = jnp.stack([cutmask if (dmg and sec_i >= cut_at) else alive_full for (t, md, dmg) in eps])
        t0 = time.time()
        carry, (ps, ds) = sec(carry, jnp.asarray(goals), alive)
        ps = np.asarray(ps)
        for i in rec_idx:   # 回放用：同一秒用帶錄影的版本重跑一次那一段（從 carry 前的狀態）——為簡單起見另存
            pass
        sim_time += time.time() - t0
        for i in range(B):
            traj[i] += ps[i].round(2).tolist(); tgts[i] += [goals[i].round(2).tolist()] * 10
        # --- 觀測回饋給閉環 LLM ---
        for i, (t, md, dmg) in enumerate(eps):
            if md == "closed" and not done[i]:
                af = float(np.mean(np.asarray(cutmask))) if (dmg and sec_i + 1 >= cut_at) else 1.0
                convs[i].append(dict(role="user", content=obs_text(sec_i + 1, t, ps[i, -1], goals[i], af, None)))
                if len(convs[i]) > 2 + 2 * 6:       # 只保留最近 6 輪，避免上下文變長
                    convs[i] = convs[i][:2] + convs[i][-12:]
        log(f"  sec {sec_i + 1}/{seconds}  llm {llm_time:.1f}s  sim {sim_time:.1f}s")
    return eps, traj, tgts, notes, dict(llm_s=round(llm_time, 2), sim_s=round(sim_time, 2), batch=B,
                                       parse_ok=round(float(np.mean(parse_ok)) if parse_ok else 1.0, 3))


def score(task, traj):
    """任務分數：每個真值航點，在整條軌跡上最近一次經過的距離（依序、單調）；平均。"""
    P = np.asarray(traj); W = np.asarray(task["waypoints"]); j0 = 0; ds = []
    for w in W:
        d = np.linalg.norm(P[j0:] - w, axis=-1)
        if len(d) == 0:
            ds.append(float(np.linalg.norm(P[-1] - w))); continue
        k = int(np.argmin(d)); ds.append(float(d[k])); j0 = j0 + k + 1
    return float(np.mean(ds))


def record_episode(bodyinfo, goals_seq, dmg, cut_at, cut_frac, seed):
    """用同一串 1 s 目標重放一段，存全身節點（每 10 ms）。"""
    body, fp, Theta0, P0, ws, _ = bodyinfo
    n = int(body["mi"].shape[0])
    cutmask = (jax.random.uniform(jax.random.PRNGKey(seed + 7), (n,)) > cut_frac).astype(jnp.float32)
    carry = (init_state(body), jnp.zeros((body["R"],)), jnp.zeros((3,)), Theta0, P0)
    step = jax.jit(lambda c, g, a: cereb_step(body, fp, c, g, a, record=True))
    X, A = [], []
    for s, g in enumerate(goals_seq):
        a = cutmask if (dmg and s // 10 >= cut_at) else jnp.ones((n,))
        carry, p, d, (xs, acts) = step(carry, jnp.asarray(g, jnp.float32), a)
        X.append(np.asarray(xs)); A.append(np.asarray(acts))
    return np.concatenate(X), np.concatenate(A), np.asarray(cutmask)


def write_scene(outdir, name, desc, body, xs, acts, alive_after, cut_frame, tip_mm, tgt_mm, notes, frame_step=1, waypoints=None):
    """全身回放存成兩個檔：<name>.json（拓撲 + 末端軌跡 + LLM 紀錄）和 <name>.bin（int16 座標 0.1 mm + uint8 激活）。"""
    os.makedirs(outdir, exist_ok=True)
    home = np.asarray(body["home"])
    xs = xs[::frame_step]; acts = acts[::frame_step]
    q = np.round((xs - home) * 1000 * 10).clip(-32767, 32767).astype("<i2")
    a8 = np.round(acts * 255).clip(0, 255).astype("u1")
    with open(os.path.join(outdir, name + ".bin"), "wb") as f:
        f.write(q.tobytes()); f.write(a8.tobytes())
    meta = dict(name=name, desc=desc, n_nodes=int(xs.shape[1]), n_muscles=int(body["mi"].shape[0]),
                frames=int(xs.shape[0]), dt_ms=10.0 * frame_step, mi=np.asarray(body["mi"]).tolist(), mj=np.asarray(body["mj"]).tolist(),
                pi=np.asarray(body["pi"]).tolist(), pj=np.asarray(body["pj"]).tolist(),
                region=np.asarray(body["region"]).tolist(), anchored=np.asarray(body["anchored"]).astype(int).tolist(),
                end=np.asarray(body["end"]).astype(int).tolist(), alive_after=np.asarray(alive_after).astype(int).tolist(),
                cut_frame=cut_frame, tip=tip_mm, target=tgt_mm, notes=notes, waypoints=waypoints)
    json.dump(meta, open(os.path.join(outdir, name + ".json"), "w"))
    return dict(name=name, frames=meta["frames"], bytes=int(q.nbytes + a8.nbytes))


def metrics(task, traj, tgt10):
    """score_mm：依序經過每個真值航點時的最近距離（平均）；scale_mm：航點之間的平均間距（用來做相對誤差）；
    final_mm：最後 1 s 末端到最後一個真值航點的平均距離。"""
    W = np.asarray(task["waypoints"]); P = np.asarray(traj)
    seg = np.linalg.norm(np.diff(np.concatenate([[[0, 0, 0]], W]), axis=0), axis=-1)
    sc = score(task, traj)
    return dict(score_mm=round(sc, 2), scale_mm=round(float(seg.mean()), 2), rel=round(sc / (seg.mean() + 1e-6), 3),
                final_mm=round(float(np.linalg.norm(P[-10:] - W[-1], axis=-1).mean()), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["babble", "run", "bench"])
    ap.add_argument("--sizes", default="1000")
    ap.add_argument("--regions", type=int, default=24)
    ap.add_argument("--babble", type=int, default=384)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--fake-llm", action="store_true")
    ap.add_argument("--think", action="store_true", help="推理模型（如 Qwen3）開啟思考模式，記錄推理 token")
    ap.add_argument("--seconds", type=int, default=12)
    ap.add_argument("--cut-at", type=int, default=5)
    ap.add_argument("--cut", type=float, default=0.3)
    ap.add_argument("--modes", default="oracle,open,closed")
    ap.add_argument("--record", default="rectangle,beacons", help="逗號分隔；> 2,000 肌肉時只錄最後一個")
    ap.add_argument("--out", default="loop_result.json")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t_start = time.time()
    logf = open("loop_log.txt", "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    sizes = [int(s) for s in a.sizes.split(",")]
    log(f"devices {jax.devices()}  sizes {sizes}")
    if a.mode == "babble":
        res = [prepare_body(n, a.regions, a.seed, a.babble, log)[-1] for n in sizes]
        json.dump(res, open(a.out, "w"), indent=1); return
    if a.mode == "bench":
        res = []
        for n in sizes:
            body = make_body(n, a.regions, 0); fp = feat_params(a.regions)
            Th = jnp.zeros((1 + 2 * a.regions + NF, 3)); P = jnp.eye(1 + 2 * a.regions + NF)
            for B in (1, 8, 32):
                c = (jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (B,) + x.shape), init_state(body)),
                     jnp.zeros((B, a.regions)), jnp.zeros((B, 3)), jnp.broadcast_to(Th, (B,) + Th.shape), jnp.broadcast_to(P, (B,) + P.shape))
                f = jax.jit(jax.vmap(lambda c, g, al: cereb_step(body, fp, c, g, al)[:2], in_axes=(0, 0, None)))
                g = jnp.zeros((B, 3)); al = jnp.ones((n,))
                c2, _ = f(c, g, al); jax.block_until_ready(c2)
                t0 = time.time()
                for _ in range(5):
                    c, _ = f(c, g, al)
                jax.block_until_ready(c); dt = (time.time() - t0) / 5
                r = dict(n=n, batch=B, wall_per_100ms=round(dt, 4), realtime_x=round(0.1 / dt * B, 2),
                         muscle_steps_per_s=float(f"{n * B * 1000 / dt:.3g}"))
                log(json.dumps(r)); res.append(r)
                if dt > 2: break
        json.dump(res, open(a.out, "w"), indent=1); return

    llm = FakeLLM() if a.fake_llm else LLM(a.model, think=a.think)
    modes = a.modes.split(",")
    rec_tasks = a.record.split(",")
    out = dict(model=llm.name, modes=modes, seconds=a.seconds, cut_at=a.cut_at, cut=a.cut, bodies=[], episodes=[], scenes=[])
    for n in sizes:
        bi = prepare_body(n, a.regions, a.seed, a.babble, log)
        tasks = tasks_for(bi[4])
        eps, traj, tgts, notes, timing = run_batch(bi, tasks, modes, llm, a.seconds, a.cut_at, a.cut, a.seed,
                                                    set(), log)
        bi[5].update(timing=timing, tasks=tasks)
        out["bodies"].append(bi[5])
        for i, (t, md, dmg) in enumerate(eps):
            mt = metrics(t, traj[i], tgts[i])
            out["episodes"].append(dict(n=n, regions=a.regions, task=t["id"], mode=md, damaged=dmg, **mt,
                                        tip=traj[i], target=tgts[i][::10], llm=notes[i]))
            log(f"  n={n} {t['id']:9s} {md:7s} {'cut' if dmg else 'ok ':3s} {json.dumps(mt)}")
        # 3D 回放：每個規模挑幾段
        for i, (t, md, dmg) in enumerate(eps):
            if md == "closed" and t["id"] in rec_tasks and (n <= 2000 or t["id"] == rec_tasks[-1]):
                xs, acts, cm = record_episode(bi, [g for g in tgts[i]], dmg, a.cut_at, a.cut, a.seed)
                fs = 2 if n <= 2000 else (4 if n <= 5000 else 6)
                out["scenes"].append(write_scene("scenes", f"{t['id']}-{n}-{md}-{'cut' if dmg else 'ok'}", t["text"], bi[0], xs, acts,
                                                 cm if dmg else np.ones(n), (a.cut_at * 100) // fs if dmg else -1,
                                                 traj[i], tgts[i], notes[i], frame_step=fs, waypoints=t["waypoints"]))
                log(f"  recorded scene {json.dumps(out['scenes'][-1])}")
        json.dump(out, open(a.out, "w"))          # 每個規模結束就存檔
    out["wall_s"] = round(time.time() - t_start, 1)
    json.dump(out, open(a.out, "w"))
    log(f"done in {out['wall_s']}s")


if __name__ == "__main__":
    main()
