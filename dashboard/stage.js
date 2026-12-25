// Three-dimensional shelves and products. Every liquid level is a real stock level.
// One renderer draws every scene and copies the result to each canvas, because browsers allow only a few 3D contexts per page.
// The drawing in data.flat stays on screen until 3D is ready, and for good where 3D is not available.
const LIBRARY = "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.min.js";
const still = matchMedia("(prefers-reduced-motion: reduce)");
const clamp = (v, a, b) => Math.min(Math.max(v, a), b);

// Outlines are [radius, height, corner rounding], spun around the middle
const SHAPES = {
  FOODS_1: { body: [[0, 0], [.43, 0, .12], [.43, .86, .16], [.33, .98, .04], [.33, 1.02], [0, 1.02]], cap: [[0, .98], [.4, .98, .04], [.4, 1.2, .07], [0, 1.2]] },
  FOODS_2: { body: [[0, 0], [.37, 0, .09], [.37, .66, .14], [.2, 1, .06], [.2, 1.08], [0, 1.08]], cap: [[0, 1.04], [.25, 1.04, .03], [.25, 1.23, .06], [0, 1.23]] },
  FOODS_3: { body: [[0, 0], [.36, 0, .12], [.36, .58, .22], [.12, .92, .1], [.12, 1.16], [0, 1.16]], cap: [[0, 1.12], [.165, 1.12, .02], [.165, 1.32, .05], [0, 1.32]] },
  HOUSEHOLD_1: { body: [[0, 0], [.36, 0, .12], [.36, .5, .18], [.15, .84, .08], [.15, .9], [0, .9]], cap: [[0, .86], [.19, .86, .03], [.19, .99, .03], [0, .99]], top: "spray" },
  HOUSEHOLD_2: { body: [[0, 0], [.38, 0, .12], [.38, .74, .17], [.17, .88, .05], [.17, .92], [0, .92]], cap: [[0, .9], [.21, .9, .03], [.21, 1.01, .03], [0, 1.01]], top: "pump" },
  HOBBIES_1: { body: [[0, 0], [.36, 0, .08], [.47, .84]], top: "bucket" },
  HOBBIES_2: { round: .47, top: "ball" },
};

function build(THREE) {
  const buffer = document.createElement("canvas");
  const renderer = new THREE.WebGLRenderer({ canvas: buffer, antialias: true, alpha: true, powerPreference: "high-performance" });
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.VSMShadowMap;
  renderer.setPixelRatio(1);
  renderer.setScissorTest(true);

  // A small photo studio to reflect: a big soft box, a side light and a pale floor
  const studio = new THREE.Scene();
  const panel = (w, h, x, y, z, power) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color().setScalar(power), side: THREE.DoubleSide }));
    m.position.set(x, y, z); m.lookAt(0, 0, 0); studio.add(m);
  };
  studio.background = new THREE.Color().setScalar(.62);
  panel(4, 6, -6, 4, 4, 7); panel(1.6, 7, 6, 2, 3, 5); panel(8, 8, 0, 8, -1, 2.4); panel(12, 12, 0, -7, 0, .9);
  const pmrem = new THREE.PMREMGenerator(renderer);
  const environment = pmrem.fromScene(studio, .03).texture;

  const memo = {};
  const once = (key, make) => (memo[key] ||= make());

  function outline(points) {
    const path = new THREE.Path().moveTo(points[0][0], points[0][1]);
    const V = (p) => new THREE.Vector2(p[0], p[1]);
    for (let i = 1; i < points.length; i++) {
      const p = V(points[i]), round = points[i][2];
      if (!round || i === points.length - 1) { path.lineTo(p.x, p.y); continue; }
      const a = V(points[i - 1]), b = V(points[i + 1]);
      const near = p.clone().add(a.sub(p).setLength(Math.min(round, a.length() * .5))), far = p.clone().add(b.sub(p).setLength(Math.min(round, b.length() * .5)));
      path.lineTo(near.x, near.y); path.quadraticCurveTo(p.x, p.y, far.x, far.y);
    }
    return path.getSpacedPoints(84);
  }
  const ringOf = (shape) => once(`ring_${shape}`, () => {
    const s = SHAPES[shape];
    if (s.round) return Array.from({ length: 85 }, (_, k) => { const a = -Math.PI / 2 + (k / 84) * Math.PI; return new THREE.Vector2(Math.cos(a) * s.round, s.round + Math.sin(a) * s.round); });
    return outline(s.body);
  });
  const lathe = (key, points, turns = 56) => once(key, () => new THREE.LatheGeometry(points(), turns));
  const topOf = (shape) => ringOf(shape)[84].y;
  const radiusAt = (shape, y) => {
    const ring = ringOf(shape);
    for (let k = 1; k < ring.length; k++) if (ring[k].y >= y && ring[k].x > 0.01) {
      const a = ring[k - 1], b = ring[k], t = b.y === a.y ? 1 : clamp((y - a.y) / (b.y - a.y), 0, 1);
      return a.x + (b.x - a.x) * t;
    }
    return ring[60].x;
  };
  const slab = (key, w, h, d, r) => once(key, () => {
    const s = new THREE.Shape(), x = w / 2 - r, y = h / 2 - r, e = Math.min(r, .03);
    s.moveTo(-x, -h / 2 + e).lineTo(x, -h / 2 + e).quadraticCurveTo(w / 2 - e, -h / 2 + e, w / 2 - e, -y).lineTo(w / 2 - e, y).quadraticCurveTo(w / 2 - e, h / 2 - e, x, h / 2 - e)
      .lineTo(-x, h / 2 - e).quadraticCurveTo(-w / 2 + e, h / 2 - e, -w / 2 + e, y).lineTo(-w / 2 + e, -y).quadraticCurveTo(-w / 2 + e, -h / 2 + e, -x, -h / 2 + e);
    const g = new THREE.ExtrudeGeometry(s, { depth: d - 2 * e, bevelEnabled: true, bevelSize: e, bevelThickness: e, bevelSegments: 4, curveSegments: 8 });
    return g.translate(0, 0, -d / 2 + e);
  });
  const sprayHead = () => once("sprayhead", () => {
    const s = new THREE.Shape();
    s.moveTo(-.1, .97).lineTo(-.12, 1.06).quadraticCurveTo(-.27, 1.1, -.25, 1.2).quadraticCurveTo(-.22, 1.3, -.06, 1.3).lineTo(.32, 1.27).quadraticCurveTo(.37, 1.26, .37, 1.2).quadraticCurveTo(.37, 1.14, .31, 1.14)
      .lineTo(.27, 1.13).quadraticCurveTo(.26, .98, .33, .86).lineTo(.27, .84).quadraticCurveTo(.17, .98, .18, 1.1).lineTo(.1, 1.08).lineTo(.1, .97);
    return new THREE.ExtrudeGeometry(s, { depth: .1, bevelEnabled: true, bevelSize: .025, bevelThickness: .03, bevelSegments: 4, curveSegments: 10 }).translate(0, 0, -.05);
  });

  const clay = (color, extra = {}) => once(`clay_${color}_${JSON.stringify(extra)}`, () => new THREE.MeshPhysicalMaterial({ color, roughness: .5, clearcoat: .35, clearcoatRoughness: .3, envMap: environment, envMapIntensity: .3, ...extra }));
  // Glass shows most at its edges
  const edged = (m, edge) => {
    m.onBeforeCompile = (s) => { s.fragmentShader = s.fragmentShader.replace("#include <opaque_fragment>", `
      diffuseColor.a = mix(diffuseColor.a, ${edge.toFixed(2)}, pow(1. - abs(dot(normalize(normal), normalize(vViewPosition))), 2.6));
      #include <opaque_fragment>`); };
    m.customProgramCacheKey = () => `edged${edge}`;
    return m;
  };
  const glass = () => once("glass", () => edged(new THREE.MeshPhysicalMaterial({
    color: "#ffffff", transparent: true, opacity: .14, roughness: .05, clearcoat: 1, clearcoatRoughness: .04, envMap: environment, envMapIntensity: 1, depthWrite: false }), .85));
  const ghost = () => once("ghost", () => edged(new THREE.MeshPhysicalMaterial({
    color: "#ffffff", transparent: true, opacity: .1, roughness: .08, clearcoat: 1, envMap: environment, envMapIntensity: .55, depthWrite: false }), .8));

  // The liquid is the whole body, with everything above the surface pressed down onto it. The surface can tilt.
  function liquid(color) {
    const u = { level: { value: 0 }, tilt: { value: new THREE.Vector2() }, radius: { value: .4 } };
    const m = new THREE.MeshPhysicalMaterial({ color, roughness: .3, clearcoat: .5, clearcoatRoughness: .12, envMap: environment, envMapIntensity: .26 });
    m.onBeforeCompile = (s) => {
      Object.assign(s.uniforms, { uLevel: u.level, uTilt: u.tilt, uRadius: u.radius });
      s.vertexShader = "uniform float uLevel; uniform vec2 uTilt; uniform float uRadius;\n" + s.vertexShader
        .replace("#include <beginnormal_vertex>", `#include <beginnormal_vertex>
          bool above = position.y > uLevel + dot(position.xz, uTilt);
          if (above) objectNormal = normalize(vec3(-uTilt.x, 1., -uTilt.y));`)
        .replace("#include <begin_vertex>", `#include <begin_vertex>
          if (above) { float far = length(transformed.xz); if (far > uRadius) transformed.xz *= uRadius / far; transformed.y = uLevel + dot(transformed.xz, uTilt); }`);
    };
    m.customProgramCacheKey = () => "liquid";
    return { m, u };
  }

  /** A glass container: fill it with set(level), and rock the surface with u.tilt. */
  function vessel(shape, deep, capColor) {
    const g = new THREE.Group(), s = SHAPES[shape], cap = clay(capColor), top = topOf(shape);
    const shell = new THREE.Mesh(lathe(`body_${shape}`, () => ringOf(shape)), glass());
    shell.renderOrder = 2; g.add(shell);
    const { m, u } = liquid(deep);
    const fill = new THREE.Mesh(lathe(`body_${shape}`, () => ringOf(shape)), m);
    fill.scale.set(.93, .97, .93); fill.position.y = .015; fill.castShadow = true; fill.userData.own = true; g.add(fill);
    const add = (geometry, place) => { const x = new THREE.Mesh(geometry, cap); x.castShadow = true; place && place(x); g.add(x); return x; };
    if (s.cap) add(lathe(`cap_${shape}`, () => outline(s.cap)));
    if (s.top === "spray") add(sprayHead());
    if (s.top === "pump") {
      add(once("stem", () => new THREE.CylinderGeometry(.045, .045, .2, 20)), (x) => (x.position.y = 1.08));
      add(slab("pumphead", .42, .11, .16, .05), (x) => x.position.set(.08, 1.2, 0));
    }
    if (s.top === "bucket") {
      add(once("rim", () => new THREE.TorusGeometry(.475, .038, 14, 64)), (x) => { x.position.y = .84; x.rotation.x = Math.PI / 2; });
      add(once("handle", () => new THREE.TorusGeometry(.47, .024, 12, 48, Math.PI)), (x) => { x.position.y = .85; x.scale.y = .92; x.rotation.x = -.14; });
    }
    if (s.top === "ball") for (const a of [.55, -.55]) add(once("seam", () => new THREE.TorusGeometry(.472, .012, 8, 72)), (x) => { x.position.y = s.round; x.rotation.set(.25, a, 0); });
    const usable = s.top === "ball" ? top : Math.min(top, s.top === "bucket" ? .8 : top * .86);      // the neck does not count
    return { g, u, set(level) { const y = .02 + clamp(level, 0, 1) * (usable - .02); u.level.value = y; u.radius.value = radiusAt(shape, y); fill.visible = level > .004; } };
  }

  const small = innerWidth < 760;
  function lit(size, shadow = 1024) {
    if (small) shadow /= 2;
    const scene = new THREE.Scene();
    scene.add(new THREE.HemisphereLight("#ffffff", "#c9d6cf", 1.15));
    const sun = new THREE.DirectionalLight("#fff6e6", 2.5);
    sun.position.set(-size * .42, size * .95, size * 1.7);
    sun.castShadow = true; sun.shadow.mapSize.set(shadow, shadow); sun.shadow.radius = 7; sun.shadow.blurSamples = small ? 8 : 16; sun.shadow.bias = -.0004; sun.shadow.normalBias = .03;
    Object.assign(sun.shadow.camera, { left: -size, right: size, top: size, bottom: -size, near: .1, far: size * 5 });
    scene.add(sun, sun.target);
    return { scene, sun };
  }
  /** Shapes and glass are shared between scenes, so only what belongs to one scene is freed. */
  const free = (part) => part.traverse((x) => { if (x.isLight) x.shadow?.dispose?.(); if (x.isInstancedMesh) x.dispose(); if (x.userData.own) x.material.dispose(); });
  const wall = (w, h, z, opacity) => { const x = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.ShadowMaterial({ color: "#0a2c27", opacity })); x.position.z = z; x.receiveShadow = true; return x; };

  // ---------------------------------------------------------------- scenes

  /** Departments on shelves. tags: one price tag for each, kept in place as the shelf turns. */
  function shelfScene(d) {
    const { scene, sun } = lit(4.2, 2048), root = new THREE.Group(); scene.add(root);
    const step = 1.72, rows = d.rows, width = 4.9, height = rows.length * step, items = [];
    rows.forEach((row, r) => {
      const y = (rows.length - 1 - r) * step;
      const board = new THREE.Mesh(slab(`board_${width}`, width, .13, 1.2, .06), clay("#0E4A43")); board.position.set(0, y - .065, 0); board.castShadow = board.receiveShadow = true; root.add(board);
      row.forEach((it, k) => {
        const v = vessel(it.shape, it.deep, "#12332E"), x = (k - (row.length - 1) / 2) * (row.length === 3 ? 1.55 : 2.05);
        v.g.position.set(x, y, .05); v.g.scale.setScalar(1.06); v.g.rotation.y = it.shape === "HOUSEHOLD_1" || it.shape === "HOUSEHOLD_2" ? -.35 : .3;
        root.add(v.g); items.push({ ...v, ...it, x, y, order: items.length, lift: 0, vlift: 0 });
      });
    });
    const back = wall(18, 18, -.66, .2); back.position.y = height / 2; root.add(back);
    root.position.y = -height / 2; sun.target.position.set(0, 0, 0);
    return { scene, root, items, box: [-width / 2, width / 2, small ? -.3 : -1.05, height - .22, -.6, .6], sway: 1, pose: [-.3, .15], dispose: () => free(scene), hit: true,
      anchor: (it) => new THREE.Vector3(it.x, it.y - .065, .64) };
  }

  /** 100 products standing for the whole portfolio. Glass ones will probably run out. */
  function wallScene(d) {
    const n = d.items.length, per = d.per_row, rows = Math.ceil(n / per), sx = 1.02, sy = per > 12 ? 1.55 : 1.42, { scene, sun } = lit(Math.max(per * sx, rows * sy) * .62, 2048);
    const root = new THREE.Group(), groups = {}; scene.add(root);
    const at = (k) => [((k % per) - (per - 1) / 2) * sx, (rows - 1 - Math.floor(k / per)) * sy];
    d.items.forEach(([shape, empty], k) => (groups[`${shape}|${empty ? 1 : 0}`] ||= []).push(k));
    const meshes = [];
    for (const key in groups) {
      const [shape, empty] = key.split("|"), s = SHAPES[shape], tint = d.tints[shape.split("_")[0]], full = empty === "0";
      const parts = [[lathe(`low_${shape}`, () => ringOf(shape).filter((_, i) => i % 3 === 0 || i > 81), 28), full ? clay(tint) : ghost(), full]];
      const cap = full ? clay(tint) : null;
      if (cap && s.cap) parts.push([lathe(`lowcap_${shape}`, () => outline(s.cap).filter((_, i) => i % 3 === 0), 24), cap, true]);
      if (cap && s.top === "spray") parts.push([sprayHead(), cap, true]);
      if (cap && s.top === "pump") parts.push([once("pumplow", () => slab("pumphead", .42, .11, .16, .05).clone().translate(.08, 1.12, 0)), cap, true]);
      if (s.top === "bucket") parts.push([once("rimlow", () => new THREE.TorusGeometry(.475, .038, 10, 32).rotateX(Math.PI / 2).translate(0, .84, 0)), cap || ghost(), full]);
      if (cap && s.top === "bucket") parts.push([once("handlelow", () => new THREE.TorusGeometry(.47, .026, 8, 24, Math.PI).translate(0, .85, 0)), cap, true]);
      for (const [geometry, material, shade] of parts) {
        const m = new THREE.InstancedMesh(geometry, material, groups[key].length); m.castShadow = shade; m.receiveShadow = shade; m.frustumCulled = false;
        root.add(m); meshes.push([m, groups[key]]);
      }
    }
    for (let r = 0; r < rows; r++) {
      const w = per * sx + .2, b = new THREE.Mesh(slab(`plank_${per}`, w, .1, 1.05, .05), clay("#3C8074")); b.position.set(0, r * sy - .05, 0); b.castShadow = b.receiveShadow = true; root.add(b);
    }
    const height = rows * sy, back = wall(per * sx * 3, height * 3, -.62, .3); back.position.y = height / 2; root.add(back);
    root.position.y = -height / 2 + .12; sun.target.position.set(0, 0, 0);
    const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), one = new THREE.Vector3(.92, .92, .92), p = new THREE.Vector3();
    return { scene, root, items: [], box: [-per * sx / 2 - .1, per * sx / 2 + .1, -.12, height - .3, -.5, .5], sway: per > 12 ? .4 : 1, pose: [per > 12 ? -.12 : -.24, .1], dispose: () => free(scene),
      place(t) {                                           // t runs from 0 to 1 while they land, one shelf after another
        for (const [mesh, list] of meshes) {
          list.forEach((k, i) => {
            const [x, y] = at(k), own = clamp((t * 1.7 - (k / n) * .7), 0, 1), drop = (1 - own) ** 3;
            p.set(x, y + drop * 1.1, 0); q.setFromAxisAngle(up, ((k * 37) % 11 - 5) * .06 + drop * 2);
            m4.compose(p, q, one.setScalar(.92 * Math.min(1, own * 4 + .001))); mesh.setMatrixAt(i, m4);
          });
          mesh.instanceMatrix.needsUpdate = true;
        }
      } };
  }

  /** One product, or a few side by side, standing on nothing but a shadow. */
  function productScene(d) {
    const { scene, sun } = once("product", () => lit(2.4, 1024)), root = new THREE.Group(), tagged = !!d.items[0].text, gap = tagged ? 1.5 : 1.12, items = [];
    d.items.forEach((it, k) => {
      const v = vessel(it.shape, it.deep, it.cap || "#12332E"); v.g.position.x = (k - (d.items.length - 1) / 2) * gap;
      v.g.rotation.y = it.shape.startsWith("HOUSEHOLD") ? -.3 : .25; root.add(v.g); items.push({ ...v, ...it, order: k, x: v.g.position.x, y: 0, lift: 0, vlift: 0 });
    });
    const floor = wall(9, 9, 0, .3); floor.rotation.x = -Math.PI / 2; floor.position.set(0, .001, 0); root.add(floor);
    root.position.y = -.66; root.visible = false; scene.add(root);
    return { scene, root, items, box: [-d.items.length * gap / 2, d.items.length * gap / 2, tagged ? -.42 : -.06, tagged ? 1.22 : 1.36, -.42, .42], sway: 1, pose: [tagged ? -.12 : -.25, .24], shared: true,
      anchor: tagged && ((it) => new THREE.Vector3(it.x, -.03, .45)),
      hang: 0, dispose() { scene.remove(root); free(root); }, sun };
  }

  // ---------------------------------------------------------------- views

  const views = new Set();
  let running = false, last = 0;
  const spring = (o, key, target, stiff, damp, dt) => { o[`v${key}`] += ((target - o[key]) * stiff - o[`v${key}`] * damp) * dt; o[key] += o[`v${key}`] * dt; return Math.abs(target - o[key]) + Math.abs(o[`v${key}`]) > .0015; };

  class View {
    constructor(host, d) {
      this.host = host;
      host.replaceChildren();
      this.canvas = host.appendChild(document.createElement("canvas")); this.canvas.className = "stage-canvas"; this.canvas.setAttribute("role", "img");
      this.tags = host.appendChild(document.createElement("div")); this.tags.className = "stage-tags";
      this.ctx = this.canvas.getContext("2d");
      this.camera = new THREE.PerspectiveCamera(24, 1, .1, 200);
      Object.assign(this, { yaw: 0, vyaw: 0, pitch: 0, vpitch: 0, aim: [0, 0], turn: 0, rock: 0, vrock: 0, roll: 0, vroll: 0, enter: still.matches ? 1 : 0, seen: false, over: null });
      this.listen();
      this.watch = new ResizeObserver(() => { this.fit(); this.draw(); }); this.watch.observe(this.canvas);
      this.eye = new IntersectionObserver(([e]) => { this.visible = e.isIntersecting; if (this.visible) { this.seen = true; this.draw(); wake(); } }, { rootMargin: "80px" }); this.eye.observe(this.canvas);
      this.update(d);
    }
    update(d) {
      const layout = JSON.stringify([d.kind, d.per_row, (d.items || d.rows).map((r) => (Array.isArray(r) ? r.map((i) => i.shape || i) : r.shape))]);
      this.canvas.setAttribute("aria-label", d.label);
      if (layout !== this.layout) {
        this.s?.dispose?.();
        this.layout = layout;
        this.s = d.kind === "shelf" ? shelfScene(d) : d.kind === "wall" ? wallScene(d) : productScene(d);
        [this.yaw, this.pitch] = this.s.pose;
        for (const it of this.s.items) { it.now = still.matches || this.kept ? it.level : 0; it.vnow = 0; }
        this.tags.replaceChildren(...(this.s.anchor ? this.s.items.map((it) => { const t = document.createElement("span"); t.innerHTML = "<i></i><b></b>"; t.firstChild.textContent = it.name; t.lastChild.textContent = it.text; it.tag = t; return t; }) : []));
        this.fit();
      } else (d.rows ? d.rows.flat() : d.kind === "product" ? d.items : []).forEach((it, k) => {
        if (!still.matches && Math.abs(this.s.items[k].level - it.level) > .001) this.vrock += .9;                        // pouring stirs it
        this.s.items[k].level = it.level;
        if (it.text) this.s.items[k].tag.lastChild.textContent = it.text;
        if (still.matches) this.s.items[k].now = it.level;
      });
      this.kept = true;
      this.draw(); wake();
    }
    fit() {
      const w = this.canvas.clientWidth, h = this.canvas.clientHeight; if (!w || !h) return;
      const ratio = Math.min(devicePixelRatio || 1, innerWidth < 760 ? 1.75 : 2);
      this.w = Math.round(w * ratio); this.h = Math.round(h * ratio);
      if (this.canvas.width !== this.w || this.canvas.height !== this.h) { this.canvas.width = this.w; this.canvas.height = this.h; }
      this.camera.aspect = w / h; this.camera.updateProjectionMatrix(); this.rest = this.frame(...this.s.pose)[2];
    }
    /** Where the camera must stand so that the whole box fits, however it is turned. */
    frame(yaw, pitch) {
      const [x0, x1, y0, y1, z0, z1] = this.s.box, up = this.s.root.position.y, ty = Math.tan((this.camera.fov * Math.PI) / 360) * .97, tx = ty * this.camera.aspect;
      const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch), far = [-1e9, -1e9, -1e9, -1e9];
      for (const x of [x0, x1]) for (const y of [y0, y1]) for (const z of [z0, z1]) {
        const X = x * cy + z * sy, Z1 = -x * sy + z * cy, Y = y * cp - Z1 * sp + up, Z = y * sp + Z1 * cp;
        [Z + X / tx, Z - X / tx, Z + Y / ty, Z - Y / ty].forEach((v, k) => { if (v > far[k]) far[k] = v; });
      }
      const [r, l, t, b] = far;
      return [tx * (r - l) / 2, ty * (t - b) / 2, Math.max((r + l) / 2, (t + b) / 2)];
    }
    listen() {
      const pin = this.host.closest('[class*="st-key-product_"], [class*="st-key-pin_"], [class*="st-key-land_"]') || this.host, on = (n, t, f, o) => t.addEventListener(n, f, o);
      let from = null;
      on("pointermove", pin, (e) => {
        if (!from && (still.matches || e.pointerType !== "mouse")) return;
        const b = pin.getBoundingClientRect(), x = clamp((e.clientX - b.left) / b.width - .5, -.5, .5), y = clamp((e.clientY - b.top) / b.height - .5, -.5, .5);
        if (from) { this.turn = clamp(from.turn + (e.clientX - from.x) * .007, -.7, .7) * this.s.sway; }
        this.aim = [x * .42 * this.s.sway, y * .16 * this.s.sway]; this.point = e; wake();
      });
      on("pointerleave", pin, () => { this.aim = [0, 0]; this.point = null; if (this.over) { this.over.tag?.classList.remove("on"); this.over = null; } wake(); });
      on("pointerdown", this.canvas, (e) => { this.point = e; from = { x: e.clientX, turn: this.turn }; this.canvas.setPointerCapture(e.pointerId); });
      const end = () => { from = null; this.turn = 0; if (still.matches) { this.aim = [0, 0]; [this.yaw, this.pitch] = this.s.pose; this.vyaw = this.vpitch = 0; this.draw(); } wake(); };
      on("pointerup", this.canvas, end); on("pointercancel", this.canvas, end);
    }
    pick() {
      if (!this.s.hit || !this.point) return;
      const b = this.canvas.getBoundingClientRect(), x = this.point.clientX - b.left, y = this.point.clientY - b.top; let best = null, near = 70;
      for (const it of this.s.items) { const d = Math.hypot(it.sx - x, (it.sy - y) * .7); if (d < near) { near = d; best = it; } }
      if (best !== this.over) { this.over?.tag.classList.remove("on"); best?.tag.classList.add("on"); this.over = best; if (best) best.vlift += .4; }
    }
    tick(dt) {
      const [py, pp] = this.s.pose, before = this.vyaw; let busy = false;
      if (this.enter < 1) { this.enter = Math.min(1, this.enter + dt / (this.s.place ? 1.5 : 1.1)); busy = true; }
      busy = spring(this, "yaw", py + this.aim[0] + this.turn, 70, 13, dt) | busy; busy = spring(this, "pitch", pp + this.aim[1], 70, 13, dt) | busy;
      this.vrock += (this.vyaw - before) * -.16; this.vroll += this.vpitch * dt * .8;
      if (this.s.items.length) { busy = spring(this, "rock", 0, 95, 3.4, dt) | busy; busy = spring(this, "roll", 0, 80, 3.4, dt) | busy; }
      this.pick();
      for (const it of this.s.items) {
        if (this.enter * 1.1 < it.order * .07) { busy = true; continue; }
        busy = spring(it, "now", it.level, 26, 7.5, dt) | busy; busy = spring(it, "lift", it === this.over ? .13 : 0, 160, 13, dt) | busy;
      }
      return busy;
    }
    draw() {
      if (!this.w || !this.seen || renderer.getContext().isContextLost()) return;
      const s = this.s, t = this.enter, rock = clamp(this.rock, -.3, .3), roll = clamp(this.roll, -.2, .2), v = new THREE.Vector3();
      s.root.rotation.set(this.pitch, this.yaw, 0);
      const [cx, cy, distance] = this.frame(this.yaw, this.pitch); this.camera.position.set(cx, cy, Math.max(distance, this.rest));
      s.place?.(t);
      for (const it of s.items) {
        it.set(clamp(it.now, 0, 1)); const turn = it.g.rotation.y;
        it.u.tilt.value.set(rock * Math.cos(turn) + roll * Math.sin(turn), roll * Math.cos(turn) - rock * Math.sin(turn));
        it.g.position.y = it.y + it.lift; it.g.rotation.z = -rock * .12;
      }
      const W = Math.max(buffer.width, this.w), H = Math.max(buffer.height, this.h);
      if (W !== buffer.width || H !== buffer.height) renderer.setSize(W, H, false);
      renderer.setViewport(0, H - this.h, this.w, this.h); renderer.setScissor(0, H - this.h, this.w, this.h);
      if (s.shared) s.root.visible = true;
      renderer.setClearColor(0, 0); renderer.clear(); renderer.render(s.scene, this.camera);
      if (s.shared) s.root.visible = false;
      this.ctx.clearRect(0, 0, this.w, this.h); this.ctx.drawImage(buffer, 0, 0, this.w, this.h, 0, 0, this.w, this.h);
      if (s.anchor) for (const it of s.items) {
        const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
        s.root.localToWorld(v.copy(s.anchor(it))).project(this.camera); it.tag.style.transform = `translate(-50%, ${s.hang ?? -50}%) translate(${((v.x + 1) / 2 * w).toFixed(1)}px, ${((1 - v.y) / 2 * h).toFixed(1)}px)`;
        s.root.localToWorld(v.set(it.x, it.y + .6, 0)).project(this.camera); it.sx = (v.x + 1) / 2 * w; it.sy = (1 - v.y) / 2 * h;
      }
      this.host.classList.add("ready");
    }
    stop() { this.watch.disconnect(); this.eye.disconnect(); this.s?.dispose?.(); views.delete(this); }
  }

  function wake() { if (!running) { running = true; last = performance.now(); requestAnimationFrame(loop); } }
  function loop(now) {
    const dt = clamp((now - last) / 1000, .001, .034); last = now; let busy = false;
    for (const v of views) {
      if (!v.host.isConnected) { v.stop(); continue; }
      if (v.visible && v.tick(dt)) { v.draw(); busy = true; }
    }
    if (busy) requestAnimationFrame(loop); else running = false;
  }
  buffer.addEventListener("webglcontextlost", (e) => e.preventDefault());
  buffer.addEventListener("webglcontextrestored", () => views.forEach((v) => v.draw()));

  return (host, d) => { if (host.__view) return host.__view.update(d); host.__view = new View(host, d); views.add(host.__view); };
}

// Pins lean towards the pointer. One listener serves every pin on the page.
function lean() {
  if (globalThis.__cognifyLean || !matchMedia("(hover: hover)").matches) return;
  globalThis.__cognifyLean = true;
  let now = null;
  const flat = () => { now?.style.removeProperty("--rx"); now?.style.removeProperty("--ry"); now = null; };
  document.addEventListener("pointermove", (e) => {
    const pin = still.matches ? null : e.target.closest?.('[class*="st-key-product_"], .st-key-board_questions [class*="st-key-pin_"]');
    if (pin !== now) { flat(); now = pin || null; }
    if (!now) return;
    const b = now.getBoundingClientRect();
    now.style.setProperty("--ry", `${(((e.clientX - b.left) / b.width) - .5) * 9}deg`); now.style.setProperty("--rx", `${-(((e.clientY - b.top) / b.height) - .5) * 7}deg`);
  }, { passive: true });
  document.addEventListener("pointerleave", flat);
}

/** data.html is our own markup, made in stage.py. Each [data-scene] in it gets the scene of that name. */
export default function ({ data, parentElement }) {
  const root = parentElement.querySelector(".stages");
  lean();
  if (root.__html !== data.html) { root.innerHTML = data.html; root.__html = data.html; }
  for (const host of root.querySelectorAll("[data-scene]")) {
    const d = data.scenes[host.dataset.scene];
    if (d.per_row > 10 && innerWidth < 560) Object.assign(d, { per_row: 10, shape: "by10" });
    host.classList.add("stage", d.kind); host.dataset.shape = d.shape || "";
    if (!host.__view && host.__want?.flat !== d.flat) host.innerHTML = d.flat;
    host.__want = d;
    (globalThis.__cognifyStage ||= import(LIBRARY).then(build)).then((show) => { if (host.isConnected) show(host, host.__want); })
      .catch((err) => console.warn("3D is not available here, so the flat drawing stays.", err));
  }
}
