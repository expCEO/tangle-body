// 人造狗 3D 回放（three.js / WebGL）。資料：data/dog/index.json + scene_<line>_<scenario>.json（MuJoCo 逐幀剛體位姿 + 線的走線點 + 拉力 + 接觸點）
// MuJoCo 是 z 朝上；整隻狗放在一個繞 x 轉 −90° 的群組裡，內部直接用 MuJoCo 座標。
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';

const T = (zh, en) => (document.documentElement.lang.startsWith('en') ? en : zh);

export async function mountDog(root, opts = {}) {
  const base = opts.base || 'data/dog/';
  const idx = await (await fetch(base + 'index.json')).json();
  root.classList.add('tv');
  root.innerHTML = `
  <div class="tv-stage">
    <canvas class="tv-cv" aria-label="${T('腱驅動四足機器人三維回放', '3D replay of the tendon-driven quadruped')}"></canvas>
    <div class="tv-hud"><span class="tv-scene"></span><b class="tv-err">–</b><span class="tv-errlab">${T('前進距離', 'distance walked')}</span></div>
    <div class="tv-llm" aria-live="polite"></div>
    <div class="tv-load">${T('載入中…', 'Loading…')}</div>
  </div>
  <div class="tv-ctl">
    <button type="button" class="tv-play">${T('暫停', 'Pause')}</button>
    <input type="range" class="tv-scrub" min="0" max="1" value="0" aria-label="${T('時間', 'time')}">
    <span class="tv-time">0.0 s</span>
    <button type="button" class="tv-speed">1×</button>
    <button type="button" class="tv-follow" aria-pressed="true">${T('鏡頭跟隨', 'Follow')}</button>
  </div>
  <div class="tv-pick" role="group" aria-label="${T('場景', 'Scenes')}"></div>
  <p class="tv-desc"></p>`;
  const $ = s => root.querySelector(s);
  const cv = $('.tv-cv'), stage = $('.tv-stage');
  const renderer = new THREE.WebGLRenderer({ canvas: cv, antialias: true, preserveDrawingBuffer: !!opts.capture });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio || 1));
  renderer.shadowMap.enabled = true;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0b0e13);
  scene.fog = new THREE.Fog(0x0b0e13, 2.5, 7);
  const cam = new THREE.PerspectiveCamera(36, 1, 0.01, 50);
  const ctl = new OrbitControls(cam, cv);
  ctl.enableDamping = true; ctl.maxPolarAngle = Math.PI * 0.49;
  scene.add(new THREE.HemisphereLight(0xcfe3ff, 0x1a1410, 1.1));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(1.5, 3, 1.2); sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  Object.assign(sun.shadow.camera, { left: -1, right: 1, top: 1, bottom: -1, near: 0.1, far: 8 });
  scene.add(sun, sun.target);

  const world = new THREE.Group(); world.rotation.x = -Math.PI / 2; scene.add(world);
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(40, 6), new THREE.MeshStandardMaterial({ color: 0x10151c, roughness: 1 }));
  ground.receiveShadow = true; world.add(ground);
  const grid = new THREE.GridHelper(40, 400, 0x3a4757, 0x253040); grid.rotation.x = Math.PI / 2; grid.position.z = 0.0005; world.add(grid);

  let S = null, frame = 0, playing = !matchMedia('(prefers-reduced-motion: reduce)').matches, speed = 1, follow = true;
  const speeds = [1, 0.25, 2];
  let dyn = new THREE.Group(); world.add(dyn);

  function geomMesh(g) {
    const col = new THREE.Color(g.rgba[0], g.rgba[1], g.rgba[2]);
    const mat = new THREE.MeshStandardMaterial({ color: col, roughness: 0.55, metalness: 0.05, transparent: g.name === 'torso_g', opacity: g.name === 'torso_g' ? 0.55 : 1 });
    let geo;
    if (g.type === 2) geo = new THREE.SphereGeometry(g.size[0], 24, 16);
    else if (g.type === 3) { geo = new THREE.CapsuleGeometry(g.size[0], 2 * g.size[1], 6, 16); geo.rotateX(Math.PI / 2); }
    else if (g.type === 6) geo = new THREE.BoxGeometry(2 * g.size[0], 2 * g.size[1], 2 * g.size[2]);
    else return null;
    const m = new THREE.Mesh(geo, mat);
    m.position.set(...g.pos);
    m.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
    m.castShadow = true; m.receiveShadow = true;
    return m;
  }

  async function load(i) {
    $('.tv-load').style.display = '';
    const info = idx.scenes[i];
    const meta = await (await fetch(base + info.file)).json();
    meta.info = info;
    build(meta);
    $('.tv-load').style.display = 'none';
    root.querySelectorAll('.tv-pick button').forEach((b, k) => b.setAttribute('aria-pressed', k === i));
  }

  function build(meta) {
    world.remove(dyn); dyn = new THREE.Group(); world.add(dyn);
    S = meta; frame = 0;
    S.bodyGroups = S.bodies.map(() => { const g = new THREE.Group(); dyn.add(g); return g; });
    for (const g of S.geoms) {
      const m = geomMesh(g); if (!m) continue;
      if (g.body < 0) dyn.add(m); else S.bodyGroups[g.body].add(m);
    }
    // 線：每根一條 Line，顏色隨拉力；剪斷後變紅虛線並縮回捲線口
    // 每根線最多 7 段，每段一根細圓柱（3 mm 粗，比實物粗、為了看得見）；捲線馬達畫成金色小輪
    const segGeo = new THREE.CylinderGeometry(0.0016, 0.0016, 1, 6, 1, true); segGeo.translate(0, 0.5, 0);
    const spoolGeo = new THREE.CylinderGeometry(0.009, 0.009, 0.008, 16); spoolGeo.rotateX(Math.PI / 2);
    S.lines = S.tendons.map(() => {
      const mat = new THREE.MeshBasicMaterial({ color: 0xffd166 });
      const segs = Array.from({ length: 7 }, () => { const c = new THREE.Mesh(segGeo, mat); dyn.add(c); return c; });
      const spool = new THREE.Mesh(spoolGeo, new THREE.MeshStandardMaterial({ color: 0xffd166, metalness: 0.4, roughness: 0.4 }));
      dyn.add(spool);
      return { mat, segs, spool };
    });
    S.contacts = Array.from({ length: 8 }, () => {
      const m = new THREE.Mesh(new THREE.RingGeometry(0.012, 0.02, 20), new THREE.MeshBasicMaterial({ color: 0x38d6e8, transparent: true, opacity: 0.85, side: THREE.DoubleSide }));
      dyn.add(m); return m;
    });
    S.arrow = new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), new THREE.Vector3(), 0.25, 0xe0435a, 0.07, 0.05);
    S.arrow.visible = false; dyn.add(S.arrow);
    S.x0 = S.frames[0].xpos[0][0];
    $('.tv-scrub').max = S.frames.length - 1;
    $('.tv-scene').textContent = T(S.info.label, S.info.label_en);
    $('.tv-desc').textContent = T(S.info.sub, S.info.sub_en);
    const p = S.frames[0].xpos[0];
    ctl.target.set(p[0], p[2] * 0.6, -p[1]);
    cam.position.set(p[0] + 0.5, 0.5, 1.35);
    setFrame(0);
  }

  const tmpC = new THREE.Color(), vA = new THREE.Vector3(), vB = new THREE.Vector3(), vC = new THREE.Vector3(), vD = new THREE.Vector3(), UP = new THREE.Vector3(0, 1, 0);
  function setFrame(f) {
    if (!S) return;
    frame = Math.max(0, Math.min(S.frames.length - 1, f | 0));
    const F = S.frames[frame];
    for (let b = 0; b < S.bodyGroups.length; b++) {
      const g = S.bodyGroups[b], p = F.xpos[b], q = F.xquat[b];
      g.position.set(p[0], p[1], p[2]); g.quaternion.set(q[1], q[2], q[3], q[0]);
    }
    const cutNow = S.cut && S.cut.length && (S.cut_at == null || F.t >= S.cut_at);
    for (let i = 0; i < S.lines.length; i++) {
      const l = S.lines[i], pts = F.ten[i];
      const isCut = cutNow && S.cut.includes(i);
      l.spool.position.set(pts[0][0], pts[0][1], pts[0][2]);
      for (let k = 0; k < l.segs.length; k++) {
        const c = l.segs[k];
        if (k + 1 >= pts.length || (isCut && k > 0)) { c.visible = false; continue; }
        const A = vA.set(...pts[k]);
        let B = vB.set(...pts[k + 1]);
        if (isCut) B = vB.lerp(A, 0.75).add(vC.set(0, 0, -0.015));   // 斷線：縮回一小段、垂下
        const len = vD.subVectors(B, A).length();
        c.visible = len > 1e-5; c.position.copy(A); c.scale.set(1, len, 1);
        c.quaternion.setFromUnitVectors(UP, vD.normalize());
      }
      const fN = Math.min(1, Math.max(0, F.force[i]) / (S.f_max || 40));
      if (isCut) l.mat.color.set(0xe0435a);
      else l.mat.color.copy(tmpC.setRGB(0.55 + 0.45 * fN, 0.42 + 0.48 * fN, 0.22 + 0.5 * fN));
    }
    S.contacts.forEach((m, k) => {
      const c = F.contact[k];
      m.visible = !!c && c[2] < 0.03;
      if (m.visible) m.position.set(c[0], c[1], c[2] + 0.001);
    });
    const tp = F.xpos[0];
    const pushing = S.push && F.t >= S.push[0] && F.t < S.push[0] + S.push[2];
    S.arrow.visible = !!pushing;
    if (pushing) { const s = Math.sign(S.push[1]); S.arrow.setDirection(new THREE.Vector3(0, s, 0)); S.arrow.position.set(tp[0], tp[1] - s * 0.33, tp[2]); }
    const dist = tp[0] - S.x0;
    $('.tv-err').textContent = (dist * 100).toFixed(1) + ' cm';
    let ev = T(`線材：${S.info.line_zh}（k = ${S.line_k} N/m）`, `line: ${S.info.line_en} (k = ${S.line_k} N/m)`);
    if (cutNow) ev += T(' · 已剪斷：', ' · cut: ') + S.cut.map(i => S.tendons[i]).join(', ');
    if (pushing) ev += T(` · 側推 ${Math.abs(S.push[1])} N`, ` · side push ${Math.abs(S.push[1])} N`);
    $('.tv-llm').textContent = ev;
    $('.tv-time').textContent = F.t.toFixed(1) + ' s';
    $('.tv-scrub').value = frame;
    if (follow) {
      const tgt = new THREE.Vector3(tp[0], ctl.target.y, -tp[1]);
      const d = tgt.clone().sub(ctl.target); ctl.target.add(d); cam.position.add(d);
      sun.position.set(tgt.x + 1.5, 3, tgt.z + 1.2); sun.target.position.copy(tgt);
    }
  }

  function resize() {
    const w = stage.clientWidth, h = stage.clientHeight;
    renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(stage); resize();

  let last = performance.now(), acc = 0;
  function tick(now) {
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    if (S && playing && !opts.capture) {
      acc += dt * speed;
      const step = S.dt;
      while (acc >= step) { acc -= step; setFrame(frame + 1 >= S.frames.length ? 0 : frame + 1); }
    }
    ctl.update(); renderer.render(scene, cam);
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);

  $('.tv-play').onclick = e => { playing = !playing; e.target.textContent = playing ? T('暫停', 'Pause') : T('播放', 'Play'); };
  $('.tv-scrub').oninput = e => setFrame(+e.target.value);
  $('.tv-speed').onclick = e => { speed = speeds[(speeds.indexOf(speed) + 1) % speeds.length]; e.target.textContent = speed + '×'; };
  $('.tv-follow').onclick = e => { follow = !follow; e.target.setAttribute('aria-pressed', follow); };
  idx.scenes.forEach((s, i) => {
    const b = document.createElement('button'); b.type = 'button'; b.textContent = T(s.label, s.label_en);
    b.onclick = () => load(i); $('.tv-pick').appendChild(b);
  });
  const start = opts.start ?? +(new URLSearchParams(location.search).get('scene') || 0);
  await load(start);
  const api = {
    get frames() { return S ? S.frames.length : 0 }, get dtms() { return S ? S.dt * 1000 : 20 },
    setFrame: f => { setFrame(f); ctl.update(); renderer.render(scene, cam); },
    orbit: a => { const o = cam.position.clone().sub(ctl.target); o.applyAxisAngle(new THREE.Vector3(0, 1, 0), a); cam.position.copy(ctl.target).add(o); },
    load,
  };
  return api;
}
