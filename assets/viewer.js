// 纏繞體 3D 回放（three.js / WebGL）。資料：data/scenes/index.json + <name>.json + <name>.bin
// 座標系：模擬裡 x 右、y 前、z 上（mm，以靜息末端為原點）；three.js 裡 (x, z, -y)。
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';

const T = (zh, en) => (document.documentElement.lang.startsWith('en') ? en : zh);

export async function mountViewer(root, opts = {}) {
  const base = opts.base || 'data/scenes/';
  const idx = await (await fetch(base + 'index.json')).json();
  root.classList.add('tv');
  root.innerHTML = `
  <div class="tv-stage">
    <canvas class="tv-cv" aria-label="${T('纏繞體三維回放', '3D replay of the tangle body')}"></canvas>
    <div class="tv-hud"><span class="tv-scene"></span><b class="tv-err">–</b><span class="tv-errlab">${T('末端到 LLM 目標', 'tip to LLM target')}</span></div>
    <div class="tv-llm" aria-live="polite"></div>
    <svg class="tv-inset" viewBox="0 0 200 200" aria-label="${T('末端軌跡（正視圖 x–z）', 'tip path, front view x–z')}"></svg>
    <div class="tv-load">${T('載入中…', 'Loading…')}</div>
  </div>
  <div class="tv-ctl">
    <button type="button" class="tv-play">${T('暫停', 'Pause')}</button>
    <input type="range" class="tv-scrub" min="0" max="1" value="0" aria-label="${T('時間', 'time')}">
    <span class="tv-time">0.0 s</span>
    <button type="button" class="tv-speed">1×</button>
    <button type="button" class="tv-col">${T('著色：激活', 'Colour: activation')}</button>
    <button type="button" class="tv-reg" aria-pressed="false">${T('分區', 'Regions')}</button>
  </div>
  <div class="tv-mind" hidden>
    <div class="tv-mind-h"><b>${T('語言模型這一輪', 'LLM, this round')}</b><span class="tv-mind-stat"></span></div>
    <div class="tv-mind-obs"></div>
    <div class="tv-mind-think" aria-label="${T('推理', 'reasoning')}"></div>
    <div class="tv-mind-ans"></div>
  </div>
  <div class="tv-pick" role="group" aria-label="${T('場景', 'Scenes')}"></div>
  <p class="tv-desc"></p>`;
  const $ = s => root.querySelector(s);
  const cv = $('.tv-cv'), stage = $('.tv-stage');
  const renderer = new THREE.WebGLRenderer({ canvas: cv, antialias: true, preserveDrawingBuffer: !!opts.capture });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio || 1));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0b0e13);
  const cam = new THREE.PerspectiveCamera(38, 1, 0.1, 5000);
  const ctl = new OrbitControls(cam, cv);
  ctl.enableDamping = true; ctl.autoRotate = !!opts.autoRotate; ctl.autoRotateSpeed = 0.6;

  let S = null, frame = 0, playing = !matchMedia('(prefers-reduced-motion: reduce)').matches, speed = 1, colMode = 'act', showReg = false;
  const speeds = [1, 0.25, 4];
  const groups = new THREE.Group(); scene.add(groups);
  const regionPal = n => Array.from({ length: n }, (_, i) => new THREE.Color().setHSL((i * 0.618034) % 1, 0.65, 0.6));

  function ramp(t, out) { // 暗銅 → 珊瑚 → 暖白
    const a = t < 0.5 ? [0.30, 0.20, 0.15] : [1.0, 0.48, 0.35], b = t < 0.5 ? [1.0, 0.48, 0.35] : [1.0, 0.95, 0.80];
    const u = t < 0.5 ? t * 2 : (t - 0.5) * 2;
    out[0] = a[0] + (b[0] - a[0]) * u; out[1] = a[1] + (b[1] - a[1]) * u; out[2] = a[2] + (b[2] - a[2]) * u;
  }

  async function load(i) {
    $('.tv-load').style.display = '';
    const info = idx.scenes[i];
    const meta = await (await fetch(base + info.name + '.json')).json();
    const buf = await (await fetch(base + info.name + '.bin')).arrayBuffer();
    const n = meta.n_nodes, F = meta.frames, m = meta.n_muscles;
    meta.X = new Int16Array(buf, 0, F * n * 3);
    meta.A = new Uint8Array(buf, F * n * 3 * 2, F * m);
    meta.info = info;
    build(meta);
    $('.tv-load').style.display = 'none';
    [...$('.tv-pick').children].forEach((b, j) => b.setAttribute('aria-pressed', j === i));
    $('.tv-desc').textContent = (info.label ? T(info.label, info.label_en || info.label) + ' · ' + T(info.sub, info.sub_en || info.sub) + ' — ' : '') + meta.desc;
    $('.tv-scrub').max = F - 1; frame = 0;
  }

  function build(meta) {
    groups.clear(); S = meta;
    const n = meta.n_nodes, m = meta.n_muscles;
    const big = m > 3000;
    // 肌肉
    const mg = new THREE.BufferGeometry();
    mg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(m * 6), 3));
    mg.setAttribute('color', new THREE.BufferAttribute(new Float32Array(m * 6), 3));
    S.muscles = new THREE.LineSegments(mg, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: big ? 0.75 : 0.95 }));
    groups.add(S.muscles);
    // 被動彈性繩
    const np = meta.pi.length, pg = new THREE.BufferGeometry();
    pg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(np * 6), 3));
    S.tend = new THREE.LineSegments(pg, new THREE.LineBasicMaterial({ color: 0x4a5566, transparent: true, opacity: big ? 0.10 : 0.22 }));
    groups.add(S.tend);
    // 錨點
    const anc = meta.anchored.map((a, i) => a ? i : -1).filter(i => i >= 0);
    const ag = new THREE.BufferGeometry(); ag.setAttribute('position', new THREE.BufferAttribute(new Float32Array(anc.length * 3), 3));
    S.anc = anc; S.ancPts = new THREE.Points(ag, new THREE.PointsMaterial({ color: 0xf2f4f7, size: big ? 1.6 : 2.6, sizeAttenuation: false }));
    groups.add(S.ancPts);
    // 末端軌跡（mm，資料裡已是相對靜息末端）
    const tipN = meta.tip.length;
    const tg = new THREE.BufferGeometry(); const tp = new Float32Array(tipN * 3);
    meta.tip.forEach((p, k) => { tp[k * 3] = p[0]; tp[k * 3 + 1] = p[2]; tp[k * 3 + 2] = -p[1]; });
    tg.setAttribute('position', new THREE.BufferAttribute(tp, 3)); tg.setDrawRange(0, 1);
    S.trail = new THREE.Line(tg, new THREE.LineBasicMaterial({ color: 0x38d6e8 })); groups.add(S.trail);
    S.tipDot = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12), new THREE.MeshBasicMaterial({ color: 0x38d6e8 })); groups.add(S.tipDot);
    // LLM 目標
    S.tgt = new THREE.Mesh(new THREE.TorusGeometry(1.6, 0.18, 8, 32), new THREE.MeshBasicMaterial({ color: 0xffd166 })); groups.add(S.tgt);
    // 任務航點（真值）
    if (meta.waypoints) {
      const wg = new THREE.BufferGeometry(); const wp = new Float32Array(meta.waypoints.length * 3);
      meta.waypoints.forEach((p, k) => { wp[k * 3] = p[0]; wp[k * 3 + 1] = p[2]; wp[k * 3 + 2] = -p[1]; });
      wg.setAttribute('position', new THREE.BufferAttribute(wp, 3));
      groups.add(new THREE.Line(wg, new THREE.LineDashedMaterial({ color: 0x8892a0, dashSize: 1, gapSize: 0.8 })).computeLineDistances());
      groups.add(new THREE.Points(wg, new THREE.PointsMaterial({ color: 0xc9d1db, size: 6, sizeAttenuation: false })));
    }
    S.regCol = regionPal(Math.max(...meta.region) + 1);
    // 取景：用第 0 幀節點的範圍
    const X = meta.X; let lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { const v = X[i * 3 + k] / 10; lo[k] = Math.min(lo[k], v); hi[k] = Math.max(hi[k], v); }
    const c = new THREE.Vector3((lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2, -(lo[1] + hi[1]) / 2);
    const r = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2;
    S.tipDot.scale.setScalar(Math.max(0.6, r / 60)); S.tgt.scale.setScalar(Math.max(0.6, r / 50));
    ctl.target.copy(c); cam.position.set(c.x + r * 1.9, c.y + r * 0.5, c.z + r * 2.2); cam.near = r / 100; cam.far = r * 40; cam.updateProjectionMatrix();
    // 剪斷前的激活百分位，用於對比度
    const L0 = new Float32Array(m);
    for (let k = 0; k < m; k++) { const i = meta.mi[k], j = meta.mj[k]; L0[k] = Math.hypot(X[i * 3] - X[j * 3], X[i * 3 + 1] - X[j * 3 + 1], X[i * 3 + 2] - X[j * 3 + 2]) / 10 || 1; }
    S.L0 = L0;
    update();
  }

  const col = [0, 0, 0];
  function update() {
    if (!S) return;
    const n = S.n_nodes, m = S.n_muscles, X = S.X, off = frame * n * 3, A = S.A, ao = frame * m;
    const cut = S.cut_frame >= 0 && frame >= S.cut_frame;
    const P = S.muscles.geometry.attributes.position.array, C = S.muscles.geometry.attributes.color.array;
    const px = i => X[off + i * 3] / 10, py = i => X[off + i * 3 + 2] / 10, pz = i => -X[off + i * 3 + 1] / 10;
    for (let k = 0; k < m; k++) {
      const i = S.mi[k], j = S.mj[k], o = k * 6;
      P[o] = px(i); P[o + 1] = py(i); P[o + 2] = pz(i); P[o + 3] = px(j); P[o + 4] = py(j); P[o + 5] = pz(j);
      if (cut && !S.alive_after[k]) { col[0] = 0.55; col[1] = 0.12; col[2] = 0.18; }
      else if (showReg) { const c = S.regCol[S.region[k]]; const a = 0.35 + 0.65 * A[ao + k] / 255; col[0] = c.r * a; col[1] = c.g * a; col[2] = c.b * a; }
      else if (colMode === 'act') ramp(A[ao + k] / 255, col);
      else {
        const L = Math.hypot(P[o] - P[o + 3], P[o + 1] - P[o + 4], P[o + 2] - P[o + 5]); const st = L / S.L0[k] - 1;
        if (st > 0) { col[0] = 0.35; col[1] = 0.55; col[2] = 0.9; } else ramp(Math.min(1, -st / 0.25), col);
      }
      C[o] = C[o + 3] = col[0]; C[o + 1] = C[o + 4] = col[1]; C[o + 2] = C[o + 5] = col[2];
    }
    S.muscles.geometry.attributes.position.needsUpdate = true; S.muscles.geometry.attributes.color.needsUpdate = true;
    const TP = S.tend.geometry.attributes.position.array;
    for (let e = 0; e < S.pi.length; e++) {
      const i = S.pi[e], j = S.pj[e], o = e * 6;
      TP[o] = px(i); TP[o + 1] = py(i); TP[o + 2] = pz(i); TP[o + 3] = px(j); TP[o + 4] = py(j); TP[o + 5] = pz(j);
    }
    S.tend.geometry.attributes.position.needsUpdate = true;
    const AP = S.ancPts.geometry.attributes.position.array;
    S.anc.forEach((i, k) => { AP[k * 3] = px(i); AP[k * 3 + 1] = py(i); AP[k * 3 + 2] = pz(i); });
    S.ancPts.geometry.attributes.position.needsUpdate = true;
    // 末端 / 目標：tip 與 target 以 100 ms 為單位
    const step = Math.min(S.tip.length - 1, Math.floor((frame + 1) * S.dt_ms / 100));
    const tp = S.tip[step]; S.tipDot.position.set(tp[0], tp[2], -tp[1]);
    S.trail.geometry.setDrawRange(0, step + 1);
    const tg = S.target[Math.min(S.target.length - 1, step)]; S.tgt.position.set(tg[0], tg[2], -tg[1]); S.tgt.lookAt(cam.position);
    root.querySelector('.tv-err').textContent = Math.hypot(tp[0] - tg[0], tp[1] - tg[1], tp[2] - tg[2]).toFixed(1) + ' mm';
    root.querySelector('.tv-scene').textContent = `${S.n_muscles.toLocaleString()} ${T('條肌肉', 'muscles')}${cut ? T(' · 已剪斷 ', ' · cut ') + Math.round(100 * (1 - S.alive_after.reduce((a, b) => a + b, 0) / m)) + '%' : ''}`;
    const t = (frame + 1) * S.dt_ms / 1000;
    root.querySelector('.tv-time').textContent = t.toFixed(1) + ' / ' + (S.frames * S.dt_ms / 1000).toFixed(0) + ' s';
    root.querySelector('.tv-scrub').value = frame;
    drawInset(step, tg);
    // 最近一次 LLM 決策
    const sec = Math.floor(t + 1e-6);
    let last = null; for (const nt of S.notes || []) if (nt.t <= sec) last = nt;
    const box = root.querySelector('.tv-llm');
    if (last && last.target) {
      const s = `t=${last.t}s  → [${last.target.map(v => v.toFixed(1)).join(', ')}]${last.note ? '  “' + last.note + '”' : ''}${last.done ? '  ✓ done' : ''}`;
      if (box.textContent !== s) box.textContent = s;
    } else if (last && last.raw) box.textContent = T('開環計畫：', 'open-loop plan: ') + last.raw.slice(0, 120);
    drawMind(last, last ? t - last.t : 0);
  }

  // 推理與輸出 token：每一輪的觀測、推理段（灰）、輸出段（金），在這一秒內按真實生成順序逐 token 出現
  let mindKey = '';
  function drawMind(nt, u) {
    const el = root.querySelector('.tv-mind');
    const has = (S.notes || []).some(n => n.tokens);
    el.hidden = !has; if (!has || !nt || !nt.tokens) return;
    const N = nt.tokens.length, k = Math.min(N, Math.ceil(N * Math.min(1, u / 0.8)));
    const key = nt.t + ':' + k; if (key === mindKey) return; mindKey = key;
    const esc = x => x.replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]);
    let th = '', an = '';
    for (let i = 0; i < k; i++) { const [p, , isT] = nt.tokens[i]; const h = `<span class="tk">${esc(p)}</span>`; if (isT) th += h; else an += h; }
    root.querySelector('.tv-mind-obs').textContent = (nt.prompt || '').slice(0, 300);
    const thEl = root.querySelector('.tv-mind-think'); thEl.innerHTML = th || (nt.n_think ? '…' : T('（沒有推理段）', '(no reasoning)'));
    thEl.scrollTop = thEl.scrollHeight;
    root.querySelector('.tv-mind-ans').innerHTML = an;
    const ms = nt.tokens[k - 1] ? nt.tokens[k - 1][1] : 0;
    root.querySelector('.tv-mind-stat').textContent = T(`t=${nt.t}s · 推理 ${nt.n_think} tok · 輸出 ${nt.n_answer} tok · 已生成 ${k}/${N} · ${ms} ms（實際延遲 ${nt.latency_ms} ms）`,
      `t=${nt.t}s · reasoning ${nt.n_think} tok · output ${nt.n_answer} tok · ${k}/${N} generated · ${ms} ms (actual latency ${nt.latency_ms} ms)`);
  }

  // 右上角放大圖：末端在 x–z 平面的軌跡（正視圖），灰點為真值航點，金環為 LLM 目標
  function drawInset(step, tg) {
    const svg = root.querySelector('.tv-inset');
    if (!S.box) {
      const pts = S.tip.concat(S.target, S.waypoints || []);
      let x0 = 1e9, x1 = -1e9, z0 = 1e9, z1 = -1e9;
      for (const p of pts) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); z0 = Math.min(z0, p[2]); z1 = Math.max(z1, p[2]); }
      const span = Math.max(x1 - x0, z1 - z0, 4) * 1.15, cx = (x0 + x1) / 2, cz = (z0 + z1) / 2;
      S.box = { cx, cz, span };
    }
    const { cx, cz, span } = S.box;
    const X = v => 100 + (v - cx) / span * 180, Z = v => 100 - (v - cz) / span * 180;
    let g = `<rect x="0" y="0" width="200" height="200" rx="8" fill="rgba(11,14,19,.78)" stroke="#252d38"/>`;
    g += `<text x="8" y="16" font-size="11" fill="#9aa6b4">x–z ${T('正視圖', 'front view')} · ${span.toFixed(0)} mm</text>`;
    if (S.waypoints) {
      g += `<polyline fill="none" stroke="#8892a0" stroke-dasharray="3 3" points="${S.waypoints.map(p => X(p[0]).toFixed(1) + ',' + Z(p[2]).toFixed(1)).join(' ')}"/>`;
      g += S.waypoints.map(p => `<circle cx="${X(p[0]).toFixed(1)}" cy="${Z(p[2]).toFixed(1)}" r="3" fill="#c9d1db"/>`).join('');
    }
    g += `<polyline fill="none" stroke="#38d6e8" stroke-width="1.6" points="${S.tip.slice(0, step + 1).map(p => X(p[0]).toFixed(1) + ',' + Z(p[2]).toFixed(1)).join(' ')}"/>`;
    g += `<circle cx="${X(tg[0]).toFixed(1)}" cy="${Z(tg[2]).toFixed(1)}" r="6" fill="none" stroke="#ffd166" stroke-width="2"/>`;
    const tp = S.tip[step]; g += `<circle cx="${X(tp[0]).toFixed(1)}" cy="${Z(tp[2]).toFixed(1)}" r="3.5" fill="#38d6e8"/>`;
    svg.innerHTML = g;
  }

  function resize() {
    const w = stage.clientWidth, h = stage.clientHeight;
    renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(stage);

  // 控制
  $('.tv-play').textContent = playing ? T('暫停', 'Pause') : T('播放', 'Play');
  $('.tv-play').onclick = () => { playing = !playing; $('.tv-play').textContent = playing ? T('暫停', 'Pause') : T('播放', 'Play'); };
  $('.tv-scrub').oninput = e => { frame = +e.target.value; acc = 0; update(); };
  $('.tv-speed').onclick = () => { speed = speeds[(speeds.indexOf(speed) + 1) % speeds.length]; $('.tv-speed').textContent = speed + '×'; };
  $('.tv-col').onclick = () => { colMode = colMode === 'act' ? 'len' : 'act'; $('.tv-col').textContent = colMode === 'act' ? T('著色：激活', 'Colour: activation') : T('著色：收縮量', 'Colour: shortening'); update(); };
  $('.tv-reg').onclick = () => { showReg = !showReg; $('.tv-reg').setAttribute('aria-pressed', showReg); update(); };
  idx.scenes.forEach((s, i) => {
    const b = document.createElement('button'); b.type = 'button';
    b.innerHTML = `<b></b><span></span>`; b.querySelector('b').textContent = T(s.label, s.label_en || s.label) || s.name;
    b.querySelector('span').textContent = T(s.sub, s.sub_en || s.sub) || ''; b.onclick = () => load(i); $('.tv-pick').appendChild(b);
  });

  let last = performance.now(), acc = 0;
  const api = {
    setFrame(f) { frame = Math.max(0, Math.min(S.frames - 1, f)); update(); ctl.update(); renderer.render(scene, cam); },
    get frames() { return S ? S.frames : 0 }, get dtms() { return S ? S.dt_ms : 10 }, load, renderer, cam, ctl,
    setPlaying(p) { playing = p; },
    orbit(a) { const v = cam.position.clone().sub(ctl.target); v.applyAxisAngle(new THREE.Vector3(0, 1, 0), a); cam.position.copy(ctl.target).add(v); },
  };
  function tick(now) {
    const dt = Math.min(100, now - last); last = now;
    if (playing && S && !opts.capture) {
      acc += dt * speed;
      while (acc >= S.dt_ms) { acc -= S.dt_ms; frame++; if (frame >= S.frames) { frame = 0; } }
      update();
    }
    ctl.update(); renderer.render(scene, cam);
    if (!opts.capture) requestAnimationFrame(tick);
  }
  await load(opts.start ?? 0);
  resize();
  requestAnimationFrame(tick);
  return api;
}
