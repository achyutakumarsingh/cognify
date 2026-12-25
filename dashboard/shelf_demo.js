// "100 ways the next ten days could go": a quantile dot plot with a stock line you can move.
const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}, text) => {
  const n = document.createElementNS(NS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (text !== undefined) n.textContent = text;
  return n;
};
const fmt = (x) => Math.round(x).toLocaleString("en-US");
const units = (x) => `${fmt(x)} unit${Math.round(x) === 1 ? "" : "s"}`;

// Each dot is shaded like a ball lit from the top left
const shades = () => {
  const defs = el("defs");
  for (const [id, stops] of [["ball", ["#6FD0C1", "#0E7A6C", "#0A4A43"]], ["glass", ["#FFFFFF", "#FFFFFF", "#F6E3E8"]]]) {
    const g = el("radialGradient", { id, cx: .36, cy: .3, r: .75 });
    stops.forEach((c, k) => g.append(el("stop", { offset: [0, .5, 1][k], "stop-color": c })));
    defs.append(g);
  }
  return defs;
};

export default function (component) {
  const { data, parentElement: root } = component;
  if (root.__stop) root.__stop();                       // Streamlit calls this again on every rerun
  const $ = (id) => root.querySelector(`[data-id="${id}"]`);
  const svg = $("plot"), slider = $("sure");
  const state = root.__state || (root.__state = { i: 0, level: data.start, shown: false, drop: true });
  slider.value = state.level;
  $("total").textContent = fmt(data.total);

  const PAD = { l: 14, r: 14, t: 50, b: 26 };
  let x, dots = [], line, lineText, lineTag, lastWidth = 0;

  const stock = () => data.cases[state.i].stock[state.level - data.first];

  function draw() {
    const c = data.cases[state.i];
    const W = Math.max(svg.clientWidth, 260), H = svg.clientHeight || 280;
    lastWidth = W;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.replaceChildren(shades());
    const top = Math.max(c.dots[99], c.stock[c.stock.length - 1], c.sold) * 1.06;
    x = (v) => PAD.l + (v / top) * (W - PAD.l - PAD.r);

    // The largest dot for which the tallest stack still fits.
    const room = H - PAD.t - PAD.b;
    let d = 26, bins;
    for (; d > 5; d -= 0.5) {
      bins = new Map();
      for (const v of c.dots) { const b = Math.floor((x(v) - PAD.l) / d); bins.set(b, (bins.get(b) || 0) + 1); }
      if (Math.max(...bins.values()) * d <= room) break;
    }

    const base = H - PAD.b;
    svg.append(el("line", { x1: PAD.l, x2: W - PAD.r, y1: base + 1, y2: base + 1, class: "axis" }));
    const step = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000].find((s) => top / s <= Math.max(4, W / 90)) || 5000;
    for (let v = 0; v <= top; v += step)
      svg.append(el("text", { x: x(v), y: H - 6, class: "tick", "text-anchor": v ? "middle" : "start" }, v ? fmt(v) : "0 units"));

    const filled = new Map();
    dots = c.dots.map((v, k) => {
      const b = Math.floor((x(v) - PAD.l) / d), n = filled.get(b) || 0;
      filled.set(b, n + 1);
      const dot = el("circle", { class: "dot", cx: PAD.l + (b + 0.5) * d, cy: base - (n + 0.5) * d, r: Math.max(d / 2 - 1.75, 1.5) });
      if (state.drop) { dot.classList.add("drop"); dot.style.animationDelay = `${b * 16 + n * 22}ms`; }
      svg.append(dot);
      return { dot, v };
    });
    if (state.drop) {                                    // never leave a dot waiting on an animation
      const falling = dots.map((d) => d.dot);
      setTimeout(() => falling.forEach((d) => d.classList.remove("drop")), 1600);
    }
    state.drop = false;

    line = el("g", { class: "stock" });
    lineTag = el("rect", { y: 4, height: 28, rx: 14 });
    lineText = el("text", { y: 23, "text-anchor": "middle" });
    line.append(el("line", { y1: 32, y2: base + 1 }), lineTag, lineText);
    svg.append(line);

    if (state.shown) {
      const sx = x(c.sold), right = c.sold > stock() ? sx < W - 80 : sx < 80;   // label on the side away from the stock line
      const g = el("g", { class: "sold" });
      g.append(el("line", { x1: sx, x2: sx, y1: PAD.t - 6, y2: base + 1 }),
               el("text", { x: sx + (right ? 7 : -7), y: PAD.t + 4, "text-anchor": right ? "start" : "end" }, `Sold ${fmt(c.sold)}`));
      svg.append(g);
    }
  }

  function update() {
    const c = data.cases[state.i], s = stock(), W = lastWidth;
    let covered = 0;
    for (const { dot, v } of dots) { const ok = v <= s; covered += ok; dot.classList.toggle("short", !ok); }
    const label = `Stock ${fmt(s)}`, w = label.length * 8 + 24, at = x(s) + 0.5;
    const mid = Math.min(Math.max(at, w / 2 + 1), W - w / 2 - 1);
    line.firstChild.setAttribute("x1", at); line.firstChild.setAttribute("x2", at);
    lineTag.setAttribute("x", mid - w / 2); lineTag.setAttribute("width", w);
    lineText.setAttribute("x", mid); lineText.textContent = label;

    $("name").textContent = `${c.item} in store ${c.store}`;
    $("when").textContent = `${c.kind}, ten days from ${c.date}`;
    $("level").textContent = `${state.level}%`;
    slider.style.setProperty("--fill", `${((state.level - data.first) / (slider.max - slider.min)) * 100}%`);
    slider.setAttribute("aria-valuetext", `${state.level} percent sure, stock ${units(s)}`);
    $("covers").textContent = `${units(s)} would last in ${covered} of these 100.`;
    svg.setAttribute("aria-label", `One hundred equally likely demand totals for ${c.item}, from ${fmt(c.dots[0])} to ${fmt(c.dots[99])} units. Stock of ${fmt(s)} covers ${covered}.`);

    const gap = s - c.sold;
    $("result").textContent = !state.shown ? "" :
      gap >= 0 ? `It sold ${fmt(c.sold)}. The stock lasted, with ${fmt(gap)} left.` : `It sold ${fmt(c.sold)}. The stock ran out, ${fmt(-gap)} short.`;
    $("reveal").textContent = state.shown ? "Hide what sold" : "Show what really sold";

    const kept = data.curve[state.level - data.first];
    [["ours", kept[0]], ["rival", kept[1]]].forEach(([k, v]) => {
      $(k).style.width = `${v * 100}%`;
      $(`${k}-n`).textContent = `${(v * 100).toFixed(1)}%`;
    });
    root.querySelectorAll(".goal").forEach((g) => { g.style.left = `${state.level}%`; });
  }

  const redraw = () => { draw(); update(); };
  slider.oninput = () => { state.level = Number(slider.value); state.shown ? redraw() : update(); };
  $("reveal").onclick = () => { state.shown = !state.shown; redraw(); };
  $("next").onclick = () => { state.i = (state.i + 1) % data.cases.length; state.shown = false; state.drop = true; redraw(); };

  // Dragging on the plot picks the nearest level whose stock matches.
  const pick = (e) => {
    const box = svg.getBoundingClientRect(), px = ((e.clientX - box.left) / box.width) * lastWidth;
    const all = data.cases[state.i].stock;
    let best = 0;
    all.forEach((s, k) => { if (Math.abs(x(s) - px) < Math.abs(x(all[best]) - px)) best = k; });
    state.level = data.first + best; slider.value = state.level; state.shown ? redraw() : update();
  };
  svg.onpointerdown = (e) => { svg.setPointerCapture(e.pointerId); pick(e); };
  svg.onpointermove = (e) => { if (svg.hasPointerCapture(e.pointerId)) pick(e); };

  redraw();
  const watch = new ResizeObserver(() => { if (Math.abs(svg.clientWidth - lastWidth) > 1) redraw(); });
  watch.observe(svg);
  root.__stop = () => watch.disconnect();
  return root.__stop;
}
