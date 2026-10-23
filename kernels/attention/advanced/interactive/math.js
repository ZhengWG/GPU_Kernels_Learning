"use strict";

function partial(scores, values) {
  const m = scores.length ? Math.max(...scores) : -Infinity;
  let l = 0, u = 0;
  if (m !== -Infinity) {
    scores.forEach((s, i) => {
      const w = Math.exp(s - m);
      l += w;
      u += w * values[i];
    });
  }
  return {m, l, u};
}

function merge(states) {
  const valid = states.filter(s => s.l > 0);
  const m = valid.length ? Math.max(...valid.map(s => s.m)) : -Infinity;
  let l = 0, u = 0;
  valid.forEach(s => {
    const scale = Math.exp(s.m - m);
    l += scale * s.l;
    u += scale * s.u;
  });
  return {m, l, u, output: l ? u / l : 0};
}

globalThis.AttentionMath = {partial, merge};
