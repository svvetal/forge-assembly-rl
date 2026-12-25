{
const $ = (s) => document.querySelector(s);

/* ---------- distance kernel, the same formula as mdp/rewards.py ---------- */
const K = (a, b, d) => 1 / (Math.exp(-a * d) + b + Math.exp(a * d));          // d in metres

/* ---------- line chart ---------- */
function lineChart(el, o) {
  const box = $(el), tip = document.createElement('div');
  tip.className = 'tip';
  box.innerHTML = '<svg></svg>'; box.append(tip);
  const svg = box.firstChild;
  let X, Y, w, h = o.h || 300, m = { l: 44, r: 16, t: o.top || 14, b: 42 };
  const draw = () => {
    w = box.clientWidth; svg.setAttribute('viewBox', `0 0 ${w} ${h}`); svg.setAttribute('height', h);
    X = (v) => m.l + (v - o.x[0]) / (o.x[1] - o.x[0]) * (w - m.l - m.r);
    Y = (v) => h - m.b - (v - o.y[0]) / (o.y[1] - o.y[0]) * (h - m.t - m.b);
    let s = '';
    (o.bands || []).forEach((b, i) => {
      if (i % 2 === 0) s += `<rect x="${X(b.x0)}" y="${m.t}" width="${X(b.x1) - X(b.x0)}" height="${h - m.t - m.b}" fill="var(--soft)"/>`;
      const words = w < 620 ? [String(i + 1)] : b.t.split('|');
      words.forEach((t, k) => s += `<text x="${(X(b.x0) + X(b.x1)) / 2}" y="${m.t - 10 - (words.length - 1 - k) * 17}" text-anchor="middle">${t}</text>`);
    });
    o.yt.forEach((v) => s += `<line x1="${m.l}" x2="${w - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${m.l - 8}" y="${Y(v) + 5}" text-anchor="end">${o.yf(v)}</text>`);
    o.xt.forEach((v) => s += `<text x="${X(v)}" y="${h - m.b + 20}" text-anchor="middle">${v}</text>`);
    s += `<text x="${(m.l + w - m.r) / 2}" y="${h - 3}" text-anchor="middle">${o.xl}</text>`;
    o.series.forEach((r) => s += `<path d="${r.p.map((p, i) => (i && p !== null ? 'L' : 'M') + X(p[0]).toFixed(1) + ' ' + Y(p[1]).toFixed(1)).join('')}" fill="none" stroke="var(${r.c})" stroke-width="${r.w || 2}" stroke-linejoin="round"/>`);
    svg.innerHTML = s + `<line class="x" y1="${m.t}" y2="${h - m.b}" stroke="var(--mute)" visibility="hidden"/>`;
  };
  const off = () => { tip.style.display = 'none'; svg.querySelector('.x')?.setAttribute('visibility', 'hidden'); };
  box.addEventListener('pointermove', (e) => {
    const px = e.clientX - box.getBoundingClientRect().left, v = o.x[0] + (px - m.l) / (w - m.l - m.r) * (o.x[1] - o.x[0]);
    if (v < o.x[0] || v > o.x[1]) return off();
    const near = o.series.map((r) => [r, r.p.reduce((a, b) => Math.abs(b[0] - v) < Math.abs(a[0] - v) ? b : a)]).filter(([, p]) => Math.abs(p[0] - v) < o.snap);
    if (!near.length) return off();
    const at = near[0][1][0], l = svg.querySelector('.x');
    l.setAttribute('x1', X(at)); l.setAttribute('x2', X(at)); l.setAttribute('visibility', 'visible');
    tip.innerHTML = `${o.xn(at)}<br>` + near.map(([r, p]) => `${r.n}: ${o.vf(p[1])}`).join('<br>');
    tip.style.display = 'block'; tip.style.top = m.t + 6 + 'px';
    tip.style.left = Math.max(0, Math.min(w - tip.offsetWidth, X(at) + 12 + tip.offsetWidth > w ? X(at) - 12 - tip.offsetWidth : X(at) + 12)) + 'px';
  });
  box.addEventListener('pointerleave', off);
  new ResizeObserver(draw).observe(box);
}

const ds = Array.from({ length: 101 }, (_, i) => i / 2);
lineChart('#c-kernel', {
  x: [0, 50], y: [0, .5], xt: [0, 10, 20, 30, 40, 50], yt: [0, .1, .2, .3, .4, .5], yf: (v) => v.toFixed(1), xl: 'Distance from the seated pose, d (mm)', snap: 1,
  xn: (v) => `d = ${v} mm`, vf: (v) => v.toFixed(3),
  series: [['Baseline', 5, 4, '--metal'], ['Coarse', 50, 2, '--blue'], ['Fine', 100, 0, '--red']].map(([n, a, b, c]) => ({ n, c, p: ds.map((d) => [d, K(a, b, d / 1000)]) })),
});

/* Training history: each resumed run drops its first two iterations, when episodes have only just begun. */
const run = (k, start, skip) => RUNS[k].map((v, i) => [start + i, v]).slice(skip);
const pct = (v) => Math.round(v * 100) + '%';
lineChart('#c-train', {
  h: 380, top: 54, x: [0, 446], y: [0, .8], xt: [0, 100, 200, 300, 400], yt: [0, .2, .4, .6, .8], yf: pct, xl: 'Training iteration', snap: 4, xn: (v) => `Iteration ${v}`, vf: pct,
  bands: [{ x0: 0, x1: 198, t: 'Fixed reward' }, { x0: 198, x1: 297, t: 'Random controller|and friction' }, { x0: 297, x1: 446, t: '0.5 mm clearance,|random positions' }],
  series: [
    { n: 'After the reward fix', c: '--blue', p: [...run('fix', 0, 0), ...run('fix2', 49, 2), ...run('rand', 198, 2), ...run('hard', 297, 2)] },
    { n: 'First reward', c: '--red', w: 3, p: run('first', 0, 0) },
  ],
});

/* ---------- videos play only while visible ---------- */
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches, vids = document.querySelectorAll('video');
if (calm) vids.forEach((v) => { v.autoplay = false; v.pause(); });
else { const seen = new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting ? e.target.play().catch(() => {}) : e.target.pause()), { threshold: .4 }); vids.forEach((v) => seen.observe(v)); }
}
