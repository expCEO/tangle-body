# -*- coding: utf-8 -*-
"""
缠绕体·数字原型（Tangle Body, digital prototype）
=================================================

一个可在 Google Colab（CPU / T4 / L4 / A100 / H100）直接运行的最小原型，
用来检验第 12 章提出的多速率分层控制：

  L3 意图层   10 Hz    "大脑"（这里用一个很小的线性策略代替大模型）
  L1 反射层    1 kHz   每条肌肉一个连续时间神经元（CTRNN），所有肌肉共享同一套局部规则
  L0 身体层   10 kHz   随机缠绕的质点—弹簧—肌肉网络（半隐式欧拉）
  肌肉激活     连续     一阶动力学，用精确指数积分，任何步长下都稳定

各层之间用零阶保持（ZOH）传递信号：慢层的输出在快层的若干步内保持不变，
快层的连续状态（神经元、肌肉激活、身体）在自己的步长上积分。

用法（Colab）：
    !python tangle_sim2.py bench                 # 吞吐基准：10 / 100 / 1,000 / 10,000 执行单元
    !python tangle_sim2.py train --n 200         # 进化策略训练 + 随机剪断后的恢复
    !python tangle_sim2.py recover --n 100       # 局部可塑性 vs 共享规则 vs 上限对照
    !python tangle_sim2.py transfer --n 100      # 小身体上进化的规则直接迁移到大 10–100 倍的新身体

只依赖 jax、numpy（scipy 可选）。
"""
from __future__ import annotations

import argparse
import functools
import json
import time
from dataclasses import dataclass

import numpy as np
import jax
import jax.numpy as jnp

# ----------------------------------------------------------------------------
# 1. 时间尺度
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Rates:
    dt_phys: float = 1e-4      # 身体力学步长 0.1 ms（10 kHz）
    dt_reflex: float = 1e-3    # 反射层 1 kHz
    dt_brain: float = 1e-1     # 意图层 10 Hz
    tau_act: float = 0.03      # 肌肉激活时间常数 30 ms（HASEL 约 10 ms，TCP 约 500 ms）
    tau_neuron: float = 0.02   # 反射神经元时间常数 20 ms

    @property
    def n_phys(self) -> int:
        return int(round(self.dt_reflex / self.dt_phys))

    @property
    def n_reflex(self) -> int:
        return int(round(self.dt_brain / self.dt_reflex))


# ----------------------------------------------------------------------------
# 2. 随机缠绕的身体
# ----------------------------------------------------------------------------


def build_body(n_muscles: int, seed: int = 0, passive_per_node: int = 3):
    """生成一团随机缠绕体。节点数约等于肌肉数；顶部 10% 节点固定在“桩”上。"""
    rng = np.random.default_rng(seed)
    n_nodes = max(6, n_muscles)
    size = 0.1 * (n_nodes / 100) ** (1 / 3)  # 保持密度大致不变
    pos = rng.uniform(0, size, (n_nodes, 3)).astype(np.float32)

    # 近邻连接：被动弹性绳
    try:
        from scipy.spatial import cKDTree
        _, nn = cKDTree(pos).query(pos, k=passive_per_node + 1)
    except Exception:  # 无 scipy 时分块暴力搜索
        nn = np.zeros((n_nodes, passive_per_node + 1), dtype=np.int64)
        for s in range(0, n_nodes, 1024):
            d = ((pos[s:s + 1024, None] - pos[None]) ** 2).sum(-1)
            nn[s:s + 1024] = np.argsort(d, axis=1)[:, :passive_per_node + 1]
    pi = np.repeat(np.arange(n_nodes), passive_per_node)
    pj = nn[:, 1:].reshape(-1)

    # 肌肉：随机连接到 2–3 倍近邻距离内的节点（“缠绕”）
    try:
        _, nn2 = cKDTree(pos).query(pos, k=min(12, n_nodes))
    except Exception:
        nn2 = nn
    mi = rng.integers(0, n_nodes, n_muscles)
    mj = nn2[mi, rng.integers(1, nn2.shape[1], n_muscles)]

    anchored = pos[:, 2] > np.quantile(pos[:, 2], 0.9)
    end = pos[:, 2] < np.quantile(pos[:, 2], 0.05)      # 末端 = 底部 5%

    def rest(i, j):
        return np.linalg.norm(pos[i] - pos[j], axis=1).astype(np.float32)

    # 每条肌肉一个固定的随机“协同编码” e_m（意图 z 通过它广播给局部节点）
    k_intent = 8
    code = rng.normal(0, 1 / np.sqrt(k_intent), (n_muscles, k_intent)).astype(np.float32)

    body = dict(
        pos0=jnp.asarray(pos), pi=jnp.asarray(pi), pj=jnp.asarray(pj), pl0=jnp.asarray(rest(pi, pj)),
        mi=jnp.asarray(mi), mj=jnp.asarray(mj), ml0=jnp.asarray(rest(mi, mj)),
        anchored=jnp.asarray(anchored), end=jnp.asarray(end), code=jnp.asarray(code),
    )
    return body


# 物理常数（刻意选得“软”，使显式积分在 0.1 ms 下稳定；见报告 12.3 节关于刚性的讨论）
MASS = 2e-3       # kg / 节点
K_PASSIVE = 40.0  # N/m
K_MUSCLE = 20.0   # 肌肉被动刚度
F_MAX = 0.4       # N，单条肌肉最大主动力
DAMP = 0.08       # N·s/m
G = jnp.array([0.0, 0.0, -9.81])


def edge_forces(x, i, j, l0, k):
    d = x[j] - x[i]
    l = jnp.linalg.norm(d, axis=-1) + 1e-9
    u = d / l[:, None]
    f = (k * (l - l0))[:, None] * u      # 拉伸为正：把 i 拉向 j
    return f, l, u


def phys_step(state, act, alive, body, dt):
    """一个 0.1 ms 的力学子步（半隐式欧拉）。"""
    x, v = state
    n = x.shape[0]
    fp, _, _ = edge_forces(x, body["pi"], body["pj"], body["pl0"], K_PASSIVE)
    fm, _, um = edge_forces(x, body["mi"], body["mj"], body["ml0"], K_MUSCLE)
    fm = (fm + (F_MAX * act * alive)[:, None] * um) * alive[:, None]   # 主动收缩
    f = (jax.ops.segment_sum(fp, body["pi"], n) - jax.ops.segment_sum(fp, body["pj"], n)
         + jax.ops.segment_sum(fm, body["mi"], n) - jax.ops.segment_sum(fm, body["mj"], n))
    f = f + MASS * G - DAMP * v
    v = v + dt * f / MASS
    v = jnp.where(body["anchored"][:, None], 0.0, v)
    x = x + dt * v
    return (x, v)


# ----------------------------------------------------------------------------
# 3. 反射层：共享局部规则（参数与肌肉数无关）
# ----------------------------------------------------------------------------
H = 4  # 每条肌肉的神经元维度


def init_params(key, k_intent=8):
    ks = jax.random.split(key, 6)
    s = 0.3
    return dict(
        W_hh=s * jax.random.normal(ks[0], (H, H)),
        W_in=s * jax.random.normal(ks[1], (H, 4)),   # [应变, 应变率, 激活, 邻居平均输出]
        W_z=s * jax.random.normal(ks[2], (H,)),     # 来自意图的广播
        b=jnp.zeros((H,)),
        w_out=s * jax.random.normal(ks[3], (H,)),
        b_out=jnp.array(-1.0),
        # 意图层（大模型的替身）：目标误差与末端速度 -> k 维意图
        W_brain=s * jax.random.normal(ks[4], (k_intent, 6)),
    )


def n_params(p):
    return int(sum(np.prod(a.shape) for a in jax.tree_util.tree_leaves(p)))


def reflex_step(h, act, strain, strain_rate, z, alive, params, body, rates, c=0.0, g=1.0):
    n_nodes = body["pos0"].shape[0]
    y = jax.nn.sigmoid(h @ params["w_out"] + params["b_out"] + c) * alive
    # 只与相邻肌肉交换信号：先汇总到节点，再读回
    s = jax.ops.segment_sum(y, body["mi"], n_nodes) + jax.ops.segment_sum(y, body["mj"], n_nodes)
    cnt = (jax.ops.segment_sum(alive, body["mi"], n_nodes)
           + jax.ops.segment_sum(alive, body["mj"], n_nodes) + 1e-6)
    nb = 0.5 * (s[body["mi"]] / cnt[body["mi"]] + s[body["mj"]] / cnt[body["mj"]])
    drive = g * (body["code"] @ z)                             # 意图经协同编码到达局部（g：每条肌肉的可塑增益）
    inp = jnp.stack([strain, strain_rate, act, nb], -1)
    pre = h @ params["W_hh"].T + inp @ params["W_in"].T + drive[:, None] * params["W_z"] + params["b"]
    a = 1 - jnp.exp(-rates.dt_reflex / rates.tau_neuron)       # 指数积分：连续时间神经元
    h = h + a * (jnp.tanh(pre) - h)
    u = jax.nn.sigmoid(h @ params["w_out"] + params["b_out"] + c) * alive
    return h, u


# ----------------------------------------------------------------------------
# 4. 多速率回合
# ----------------------------------------------------------------------------


def rollout(params, body, alive, target, rates: Rates, T: float = 2.0):
    n_nodes = body["pos0"].shape[0]
    m = body["mi"].shape[0]
    n_brain = int(round(T / rates.dt_brain))
    act_decay = 1 - jnp.exp(-rates.dt_phys / rates.tau_act)

    def end_state(x, v):
        e = body["end"][:, None]
        cnt = jnp.sum(body["end"])
        return jnp.sum(x * e, 0) / cnt, jnp.sum(v * e, 0) / cnt

    def brain_step(carry, _):
        x, v, h, act = carry
        p, pv = end_state(x, v)
        z = jnp.tanh(params["W_brain"] @ jnp.concatenate([(target - p) * 10, pv]))  # 10 Hz 意图

        def reflex_loop(c, _):
            x, v, h, act = c
            _, l, _ = edge_forces(x, body["mi"], body["mj"], body["ml0"], 0.0)
            strain = l / body["ml0"] - 1
            # 应变率由一个物理子步前后的差分估计（本体感觉）
            h, u = reflex_step(h, act, strain, jnp.zeros_like(strain), z, alive, params, body, rates)

            def phys_loop(c2, _):
                x, v, act = c2
                act = act + act_decay * (u - act)                   # 肌肉激活：连续一阶动力学
                x, v = phys_step((x, v), act, alive, body, rates.dt_phys)
                return (x, v, act), None

            (x, v, act), _ = jax.lax.scan(phys_loop, (x, v, act), None, length=rates.n_phys)
            return (x, v, h, act), None

        (x, v, h, act), _ = jax.lax.scan(reflex_loop, (x, v, h, act), None, length=rates.n_reflex)
        p2, _ = end_state(x, v)
        return (x, v, h, act), (jnp.sum(act), jnp.linalg.norm(p2 - target))

    init = (body["pos0"], jnp.zeros((n_nodes, 3)), jnp.zeros((m, H)), jnp.zeros((m,)))
    (x, v, _, _), (effort, ds) = jax.lax.scan(brain_step, init, None, length=n_brain)
    p, _ = end_state(x, v)
    dist = jnp.mean(ds[-max(1, n_brain // 3):])      # 后 1/3 时间的平均距离：要求“到达并保持”
    return dist, jnp.mean(effort) / m, p



# ----------------------------------------------------------------------------
import os
PL_SIGMA = float(os.environ.get('PL_SIGMA', 0.5))
PL_ETA = float(os.environ.get('PL_ETA', 0.5))
# 4b. 局部可塑性：三因子规则（节点扰动 + 全局奖励广播）
# ----------------------------------------------------------------------------
# 每条肌肉有两个“私有”的可塑变量：偏置 c_m 和意图增益 g_m（跨回合保留，相当于终生学习）。
# 每个意图步（100 ms），每条肌肉自己产生一个小扰动 xi_m，并维护资格迹 e_m（局部信号）；
# 身体只广播一个全局标量：本步奖励相对于“同一时刻历史平均”的差值 delta（类似多巴胺）。
# 更新：c_m += eta * delta * e_m。信用分配完全在局部完成，代价与肌肉数无关。

def rollout_plastic(params, body, alive, target, plastic, key, rates: Rates, T: float = 1.5,
                    sigma=None, eta=None, lam=0.7, learn=True):
    sigma = PL_SIGMA if sigma is None else sigma
    eta = PL_ETA if eta is None else eta
    n_nodes = body["pos0"].shape[0]
    m = body["mi"].shape[0]
    n_brain = int(round(T / rates.dt_brain))
    act_decay = 1 - jnp.exp(-rates.dt_phys / rates.tau_act)
    c, g, base = plastic["c"], plastic["g"], plastic["base"]
    warm = (plastic["n"] > 0).astype(jnp.float32)   # 第一回合只记录基线，不更新（否则基线为 0 会造成一次巨大的错误更新）

    def end_state(x, v):
        e = body["end"][:, None]
        cnt = jnp.sum(body["end"])
        return jnp.sum(x * e, 0) / cnt, jnp.sum(v * e, 0) / cnt

    def brain_step(carry, t):
        x, v, h, act, c, g, ec, eg, key = carry
        key, k1, k2 = jax.random.split(key, 3)
        xi_c = sigma * jax.random.normal(k1, (m,)) * alive * learn
        xi_g = 0.5 * sigma * jax.random.normal(k2, (m,)) * alive * learn
        p, pv = end_state(x, v)
        z = jnp.tanh(params["W_brain"] @ jnp.concatenate([(target - p) * 10, pv]))
        cc, gg = c + xi_c, g + xi_g

        def reflex_loop(cr, _):
            x, v, h, act = cr
            _, l, _ = edge_forces(x, body["mi"], body["mj"], body["ml0"], 0.0)
            strain = l / body["ml0"] - 1
            h, u = reflex_step(h, act, strain, jnp.zeros_like(strain), z, alive, params, body, rates, cc, gg)

            def phys_loop(c2, _):
                x, v, act = c2
                act = act + act_decay * (u - act)
                x, v = phys_step((x, v), act, alive, body, rates.dt_phys)
                return (x, v, act), None

            (x, v, act), _ = jax.lax.scan(phys_loop, (x, v, act), None, length=rates.n_phys)
            return (x, v, h, act), None

        (x, v, h, act), _ = jax.lax.scan(reflex_loop, (x, v, h, act), None, length=rates.n_reflex)
        p2, _ = end_state(x, v)
        r = -jnp.linalg.norm(p2 - target) * 100          # 奖励：负距离（cm）
        delta = r - base[t]                              # 全局调制信号（第三因子）
        ec = lam * ec + xi_c                             # 局部资格迹
        eg = lam * eg + xi_g
        c = c + learn * warm * eta * delta * ec
        g = g + learn * warm * 0.5 * eta * delta * eg
        c = jnp.clip(c, -4, 4); g = jnp.clip(g, -3, 3)
        return (x, v, h, act, c, g, ec, eg, key), r

    init = (body["pos0"], jnp.zeros((n_nodes, 3)), jnp.zeros((m, H)), jnp.zeros((m,)),
            c, g, jnp.zeros((m,)), jnp.zeros((m,)), key)
    (x, v, _, _, c, g, _, _, _), rs = jax.lax.scan(brain_step, init, jnp.arange(n_brain))
    base = jnp.where(plastic["n"] == 0, rs, base + 0.2 * (rs - base)) if learn else base   # 每个时刻的历史平均（跨回合）
    dist = -jnp.mean(rs[-max(1, n_brain // 3):]) / 100
    return dist, dict(c=c, g=g, base=base, n=plastic["n"] + 1)


def init_plastic(m, n_brain):
    return dict(c=jnp.zeros((m,)), g=jnp.ones((m,)), base=jnp.zeros((n_brain,)), n=jnp.array(0))


def recover_compare(n=100, pop=32, gens=40, episodes=200, cut=0.3, seeds=8, T=1.5, rates=Rates(),
                    es_lr=0.05, out_json=None):
    """同一个身体：先用 ES 进化共享规则；然后在 seeds 个不同的随机损伤上比较三种恢复方式：
       (A) 不恢复  (B) 只用 ES 继续进化共享规则（需要并行副本，现实中做不到）
       (C) 只用局部可塑性在单个身体上终生学习（现实中可以做到）。
       B 与 C 使用相同的回合预算。"""
    import jax.flatten_util
    body = build_body(n, 0)
    n_brain = int(round(T / rates.dt_brain))
    target = body["pos0"][body["end"]].mean(0) + jnp.array([0.02, 0.0, 0.01])
    params = init_params(jax.random.PRNGKey(0))
    flat, unravel = jax.flatten_util.ravel_pytree(params)
    sigma_es = 0.05

    def fit(theta, alive):
        d, e, _ = rollout(unravel(theta), body, alive, target, rates, T)
        return -d - 0.01 * e, d
    fit_b = jax.jit(jax.vmap(fit, in_axes=(0, None)))

    def es(theta, alive, gens, key, lr=None):
        # 精英保留：返回整个过程中评估过的最好个体，保证“继续进化”不会比起点更差
        lr = es_lr if lr is None else lr
        best_f, _ = fit_b(theta[None], alive); best_f, best = float(best_f[0]), theta
        for gi in range(gens):
            key, k = jax.random.split(key)
            eps = jax.random.normal(k, (pop // 2, theta.size)); eps = jnp.concatenate([eps, -eps])
            cand = theta + sigma_es * eps
            f, _ = fit_b(cand, alive)
            i = int(jnp.argmax(f))
            if float(f[i]) > best_f:
                best_f, best = float(f[i]), cand[i]
            r = jnp.argsort(jnp.argsort(f)) / (pop - 1) - 0.5
            theta = theta + lr / (pop * sigma_es) * (r @ eps)
        return best, key

    t0 = time.time()
    key = jax.random.PRNGKey(1)
    full = jnp.ones((n,))
    _, d0 = fit_b(flat[None], full)
    theta, key = es(flat, full, gens, key)
    _, d1 = fit_b(theta[None], full)
    print(f"[intact] untrained {float(d0[0])*1000:.1f} mm -> ES {gens} gens {float(d1[0])*1000:.1f} mm  ({time.time()-t0:.0f}s)")
    P = unravel(theta)

    # 损伤：每个 seed 一个不同的随机剪断模式
    masks = (jax.random.uniform(jax.random.PRNGKey(7), (seeds, n)) > cut).astype(jnp.float32)
    d_cut = jax.vmap(lambda a: rollout(P, body, a, target, rates, T)[0])(masks)

    # (C) 局部可塑性：每个损伤身体独立地、按顺序学习 episodes 个回合
    pl_step = jax.jit(jax.vmap(lambda a, pl, k: rollout_plastic(P, body, a, target, pl, k, rates, T)))
    pl_eval = jax.jit(jax.vmap(lambda a, pl, k: rollout_plastic(P, body, a, target, pl, k, rates, T, learn=False)[0]))
    pl = jax.vmap(lambda _: init_plastic(n, n_brain))(jnp.arange(seeds))
    curve = []
    t0 = time.time()
    for ep in range(episodes):
        keys = jax.random.split(jax.random.PRNGKey(100 + ep), seeds)
        _, pl = pl_step(masks, pl, keys)
        if ep % 20 == 0 or ep == episodes - 1:
            d = pl_eval(masks, pl, keys)
            curve.append((ep + 1, float(jnp.mean(d)) * 1000))
            print(f"[plastic] episode {ep+1:4d}  mean distance over {seeds} damaged bodies = {curve[-1][1]:.1f} mm")
    d_plastic = pl_eval(masks, pl, jax.random.split(jax.random.PRNGKey(999), seeds))
    t_pl = time.time() - t0

    # (B) 共享规则 ES，相同回合预算：episodes / pop 代
    t0 = time.time()
    d_es = []
    for s in range(seeds):
        th, _ = es(theta, masks[s], max(1, episodes // pop), jax.random.PRNGKey(200 + s))
        d_es.append(float(fit_b(th[None], masks[s])[1][0]))
    t_es = time.time() - t0

    # (D) 上限对照：在损伤身体上用 4 倍预算重新进化（估计“这个损伤身体物理上最好能做到多少”）
    t0 = time.time()
    d_or = []
    for s in range(seeds):
        th, _ = es(theta, masks[s], max(1, 4 * episodes // pop), jax.random.PRNGKey(300 + s), lr=0.02)
        d_or.append(float(fit_b(th[None], masks[s])[1][0]))
    t_or = time.time() - t0
    gap = float(jnp.mean(d_cut)) - float(np.mean(d_or))
    def frac(d):
        return round((float(jnp.mean(d_cut)) - d) / gap, 3) if gap > 1e-6 else None

    res = dict(muscles=n, cut=cut, seeds=seeds, episodes_budget=episodes,
               oracle_es_4x_mm=float(np.mean(d_or)) * 1000,
               recovery_fraction_es=frac(float(np.mean(d_es))),
               recovery_fraction_plastic=frac(float(jnp.mean(d_plastic))),
               intact_untrained_mm=float(d0[0]) * 1000, intact_trained_mm=float(d1[0]) * 1000,
               damaged_mm=float(jnp.mean(d_cut)) * 1000,
               recovered_es_shared_rule_mm=float(np.mean(d_es)) * 1000,
               recovered_local_plasticity_mm=float(jnp.mean(d_plastic)) * 1000,
               plastic_curve=curve, wall_s=dict(plastic=round(t_pl, 1), es=round(t_es, 1), oracle=round(t_or, 1)),
               device=str(jax.devices()[0]))
    print(json.dumps(res, ensure_ascii=False))
    if out_json:
        json.dump(res, open(out_json, "w"), ensure_ascii=False, indent=1)
    return res


def recover_spsa(n=100, pop=32, gens=40, episodes=480, cut=0.3, seeds=8, T=1.5, rates=Rates(),
                 sigma=0.3, lr=0.5):
    """局部可塑性 v2：每条肌肉自带一个随机符号 ±1，连续两个回合分别以 c+σξ 与 c−σξ 运行，
       身体只广播一个标量“两回合表现之差”（第三因子），每条肌肉用自己的 ξ 更新自己的 c。
       与 v1（回合内节点扰动）相比，它把信用分配放在回合尺度上，噪声小得多。"""
    import jax.flatten_util
    body = build_body(n, 0)
    n_brain = int(round(T / rates.dt_brain))
    target = body["pos0"][body["end"]].mean(0) + jnp.array([0.02, 0.0, 0.01])
    flat, unravel = jax.flatten_util.ravel_pytree(init_params(jax.random.PRNGKey(0)))
    fit_b = jax.jit(jax.vmap(lambda th: rollout(unravel(th), body, jnp.ones((n,)), target, rates, T)[0]))
    theta, key, sig, lr_es = flat, jax.random.PRNGKey(1), 0.05, 0.05
    for gi in range(gens):
        key, k = jax.random.split(key)
        eps = jax.random.normal(k, (pop // 2, theta.size)); eps = jnp.concatenate([eps, -eps])
        d = fit_b(theta + sig * eps)
        r = jnp.argsort(jnp.argsort(-d)) / (pop - 1) - 0.5
        theta = theta + lr_es / (pop * sig) * (r @ eps)
    P = unravel(theta)
    print(f"[intact] trained {float(fit_b(theta[None])[0])*1000:.1f} mm")
    masks = (jax.random.uniform(jax.random.PRNGKey(7), (seeds, n)) > cut).astype(jnp.float32)
    pl0 = init_plastic(n, n_brain)

    def run(a, c):
        pl = dict(pl0, c=c)
        return rollout_plastic(P, body, a, target, pl, jax.random.PRNGKey(0), rates, T, learn=False)[0]
    run_b = jax.jit(jax.vmap(run))
    c = jnp.zeros((seeds, n))
    d0 = run_b(masks, c)
    print(f"[damaged] {float(jnp.mean(d0))*1000:.1f} mm")
    curve = [(0, float(jnp.mean(d0)) * 1000)]
    for u in range(episodes // 2):
        key, k = jax.random.split(key)
        xi = jnp.sign(jax.random.normal(k, (seeds, n))) * masks
        dp, dm = run_b(masks, c + sigma * xi), run_b(masks, c - sigma * xi)
        delta = (dm - dp) * 100                       # 全局标量：哪一边更好（cm）
        c = jnp.clip(c + lr * delta[:, None] * xi, -4, 4)
        if (u + 1) % 40 == 0:
            d = run_b(masks, c); curve.append((2 * (u + 1), float(jnp.mean(d)) * 1000))
            print(f"[spsa] episode {2*(u+1):4d}  mean distance = {curve[-1][1]:.1f} mm")
    res = dict(muscles=n, cut=cut, seeds=seeds, damaged_mm=curve[0][1], spsa_mm=curve[-1][1], curve=curve,
               device=str(jax.devices()[0]))
    print(json.dumps(res))
    return res


def transfer(n_train=100, n_test=(100, 1000, 10000), pop=32, gens=40, T=1.5, rates=Rates(), seeds=4):
    """规模迁移：在 n_train 条肌肉的随机身体上进化共享规则，然后不经任何再训练，
       直接装进全新的、规模大 10–100 倍的随机身体，看规则是否仍然有效（检验 A2：规则与规模无关）。"""
    import jax.flatten_util
    body = build_body(n_train, 0)
    target_off = jnp.array([0.02, 0.0, 0.01])
    params = init_params(jax.random.PRNGKey(0))
    flat, unravel = jax.flatten_util.ravel_pytree(params)
    tgt = body["pos0"][body["end"]].mean(0) + target_off
    fit_b = jax.jit(jax.vmap(lambda th: rollout(unravel(th), body, jnp.ones((n_train,)), tgt, rates, T)[0]))
    theta, key, sig, lr = flat, jax.random.PRNGKey(1), 0.05, 0.05
    for gi in range(gens):
        key, k = jax.random.split(key)
        eps = jax.random.normal(k, (pop // 2, theta.size)); eps = jnp.concatenate([eps, -eps])
        d = fit_b(theta + sig * eps)
        r = jnp.argsort(jnp.argsort(-d)) / (pop - 1) - 0.5
        theta = theta + lr / (pop * sig) * (r @ eps)
    P_tr, P_0 = unravel(theta), unravel(flat)
    out = []
    for n in n_test:
        for s in range(seeds):
            b = build_body(n, 1000 + s)
            t = b["pos0"][b["end"]].mean(0) + target_off
            start = float(jnp.linalg.norm(b["pos0"][b["end"]].mean(0) - t))
            f = jax.jit(lambda P: rollout(P, b, jnp.ones((n,)), t, rates, T)[0])
            d_tr, d_0 = float(f(P_tr)), float(f(P_0))
            out.append(dict(muscles=n, seed=s, start_mm=start * 1000, untrained_rule_mm=d_0 * 1000, evolved_rule_mm=d_tr * 1000))
            print(json.dumps(out[-1]))
    return out

def degrade(n=100, pop=32, gens=40, T=1.5, rates=Rates(), seeds=8,
            cuts=(0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)):
    """功能保持率—损伤比例曲线（不再学习）：检验退化是“渐进”还是“断崖”。"""
    import jax.flatten_util
    body = build_body(n, 0)
    target = body["pos0"][body["end"]].mean(0) + jnp.array([0.02, 0.0, 0.01])
    flat, unravel = jax.flatten_util.ravel_pytree(init_params(jax.random.PRNGKey(0)))
    fit_b = jax.jit(jax.vmap(lambda th: rollout(unravel(th), body, jnp.ones((n,)), target, rates, T)[0]))
    theta, key, sig, lr = flat, jax.random.PRNGKey(1), 0.05, 0.05
    for gi in range(gens):
        key, k = jax.random.split(key)
        eps = jax.random.normal(k, (pop // 2, theta.size)); eps = jnp.concatenate([eps, -eps])
        d = fit_b(theta + sig * eps)
        r = jnp.argsort(jnp.argsort(-d)) / (pop - 1) - 0.5
        theta = theta + lr / (pop * sig) * (r @ eps)
    P_tr, P_0 = unravel(theta), unravel(flat)
    ev = jax.jit(jax.vmap(lambda P, a: rollout(P, body, a, target, rates, T)[0], in_axes=(None, 0)))
    start = float(jnp.linalg.norm(body["pos0"][body["end"]].mean(0) - target))
    out = []
    for cfrac in cuts:
        masks = (jax.random.uniform(jax.random.PRNGKey(int(cfrac * 1000) + 11), (seeds, n)) > cfrac).astype(jnp.float32)
        d_tr, d_0 = ev(P_tr, masks), ev(P_0, masks)
        row = dict(cut=cfrac, start_mm=start * 1000, trained_mm=float(jnp.mean(d_tr)) * 1000,
                   trained_sd_mm=float(jnp.std(d_tr)) * 1000, untrained_mm=float(jnp.mean(d_0)) * 1000)
        out.append(row); print(json.dumps(row))
    return out

# ----------------------------------------------------------------------------
# 5. 基准与训练
# ----------------------------------------------------------------------------


def bench(sizes=(10, 100, 1000, 10000), batch=(1, 16), T=0.5, rates=Rates()):
    out = []
    print(f"device = {jax.devices()[0]}  |  phys {1/rates.dt_phys:.0f} Hz, reflex {1/rates.dt_reflex:.0f} Hz, brain {1/rates.dt_brain:.0f} Hz")
    for n in sizes:
        body = build_body(n)
        for b in batch:
            keys = jax.random.split(jax.random.PRNGKey(0), b)
            P = jax.vmap(init_params)(keys)
            alive = jnp.ones((n,))
            target = body["pos0"].mean(0)
            f = jax.jit(jax.vmap(lambda p: rollout(p, body, alive, target, rates, T)[0]))
            t0 = time.time(); f(P).block_until_ready(); tc = time.time() - t0
            t0 = time.time(); f(P).block_until_ready(); tr = time.time() - t0
            rt = b * T / tr
            row = dict(muscles=n, batch=b, compile_s=round(tc, 2), wall_s=round(tr, 3),
                       realtime_factor_total=round(rt, 3), realtime_factor_per_body=round(T / tr, 3),
                       muscle_steps_per_s=float(f"{n * b * T / rates.dt_phys / tr:.3g}"))
            out.append(row)
            print(json.dumps(row, ensure_ascii=False))
    return out


def train(n=200, pop=32, gens=30, sigma=0.05, lr=0.03, T=1.5, cut=0.25, recover_gens=15, seed=0,
          rates=Rates()):
    """OpenAI-ES 进化共享规则参数；然后随机剪断 cut 比例的肌肉，再进化恢复。"""
    body = build_body(n, seed)
    key = jax.random.PRNGKey(seed)
    params = init_params(key)
    flat, unravel = jax.flatten_util.ravel_pytree(params)
    print(f"muscles={n}  shared rule params={flat.size}  (independent of muscle count)")
    target = body["pos0"][body["end"]].mean(0) + jnp.array([0.02, 0.0, 0.01])

    def fitness(theta, alive):
        d, e, _ = rollout(unravel(theta), body, alive, target, rates, T)
        return -d - 0.01 * e, d

    fit_b = jax.jit(jax.vmap(fitness, in_axes=(0, None)))

    def es(theta, alive, gens, key, tag):
        hist = []
        for g in range(gens):
            key, k = jax.random.split(key)
            eps = jax.random.normal(k, (pop // 2, theta.size))
            eps = jnp.concatenate([eps, -eps])
            f, d = fit_b(theta + sigma * eps, alive)
            r = (jnp.argsort(jnp.argsort(f)) / (pop - 1) - 0.5)  # 秩变换
            theta = theta + lr / (pop * sigma) * (r @ eps)
            _, d0 = fit_b(theta[None], alive)
            hist.append(float(d0[0]))
            if g % 5 == 0 or g == gens - 1:
                print(f"[{tag}] gen {g:3d}  end-effector distance to target = {hist[-1]*1000:.1f} mm")
        return theta, hist, key

    alive = jnp.ones((n,))
    _, d_init = fit_b(flat[None], alive)
    theta, h1, key = es(flat, alive, gens, key, "learn")
    key, k = jax.random.split(key)
    alive_cut = (jax.random.uniform(k, (n,)) > cut).astype(jnp.float32)
    _, d_cut = fit_b(theta[None], alive_cut)
    print(f"cut {int(n - alive_cut.sum())}/{n} muscles -> distance {float(d_cut[0])*1000:.1f} mm")
    theta2, h2, key = es(theta, alive_cut, recover_gens, key, "recover")
    res = dict(muscles=n, params=int(flat.size), d_untrained_mm=float(d_init[0]) * 1000,
               d_trained_mm=h1[-1] * 1000, d_after_cut_mm=float(d_cut[0]) * 1000,
               d_recovered_mm=h2[-1] * 1000)
    print(json.dumps(res, ensure_ascii=False))
    return res


if __name__ == "__main__":
    import jax.flatten_util  # noqa: F401
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bench", "train", "recover", "transfer", "degrade", "spsa"])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--cut", type=float, default=0.3)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--sizes", type=str, default="10,100,1000,10000")
    ap.add_argument("--batch", type=str, default="1,16")
    ap.add_argument("--T", type=float, default=0.5)
    ap.add_argument("--pop", type=int, default=32)
    ap.add_argument("--gens", type=int, default=30)
    a = ap.parse_args()
    if a.mode == "bench":
        bench(tuple(int(s) for s in a.sizes.split(",")), tuple(int(s) for s in a.batch.split(",")), a.T)
    elif a.mode == "train":
        train(n=a.n, pop=a.pop, gens=a.gens)
    elif a.mode == "recover":
        recover_compare(n=a.n, pop=a.pop, gens=a.gens, episodes=a.episodes, cut=a.cut, seeds=a.seeds, out_json=a.out)
    elif a.mode == "spsa":
        recover_spsa(n=a.n, pop=a.pop, gens=a.gens, episodes=a.episodes, cut=a.cut, seeds=a.seeds)
    elif a.mode == "degrade":
        degrade(n=a.n, pop=a.pop, gens=a.gens, seeds=a.seeds)
    else:
        transfer(n_train=a.n, n_test=tuple(int(x) for x in a.sizes.split(",")), pop=a.pop, gens=a.gens, seeds=a.seeds)
