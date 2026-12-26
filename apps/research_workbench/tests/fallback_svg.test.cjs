const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

// Exercise the production renderer without requiring a browser or external CDN.
const source = fs.readFileSync(path.join(__dirname, "../app.js"), "utf8");
const start = source.indexOf("function renderFallbackSvg(");
const end = source.indexOf("\nfunction ", start + 1);
const context = vm.createContext({
  escapeHtml: value => String(value),
  axisTitle: (label, unit) => unit ? `${label} (${unit})` : label,
});
const styleStart = source.indexOf("function scientificSeriesStyle(");
vm.runInContext(source.slice(styleStart, start) + source.slice(start, end), context);
function render(series, chartType = "line", figureType) {
  const host = { innerHTML: "" };
  context.renderFallbackSvg(host, { title: "Test", series, chartType, figureType, xAxisLabel: "State", yAxisLabel: "Energy" });
  return host.innerHTML;
}

test("categorical gaps retain axis positions and do not fabricate zeros or join across missing values", () => {
  const svg = render([{ label: "A", points: [{ x: "A", y: 0 }, { x: "B", y: null }, { x: "C", y: -1 }] }]);
  assert.equal((svg.match(/<circle /g) || []).length, 2);
  assert.match(svg, /<circle cx="68.0"/);
  assert.match(svg, /<circle cx="700.0"/);
  assert.match(svg, /<path d="M 68.0 [\d.]+  M 700.0 [\d.]+"/);
  assert.match(svg, /<text x="384.0"[^>]*>B<\/text>/);
});

test("dense DOS uses raw continuous curves, bounded ticks, a Fermi reference and wrapped legends", () => {
  const series = Array.from({ length: 10 }, (_, i) => ({ label: `orbital-${i}`, points: Array.from({ length: 301 }, (_, j) => ({ x: j / 10 - 15, y: i + j / 100 })) }));
  const svg = render(series, "line", "dos");
  assert.equal((svg.match(/<circle /g) || []).length, 0);
  assert.equal((svg.match(/<path /g) || []).length, 10);
  assert.equal((svg.match(/font-size="10" fill="#5f5f59"/g) || []).length, 5);
  assert.match(svg, /stroke-dasharray="4 4"/);
  assert.match(svg, /orbital-9<\/text>/);
  assert.doesNotMatch(svg, /NaN|Infinity/);
});

test("shared category positions remain aligned when series arrive in different orders", () => {
  const svg = render([
    { label: "A", points: [{ x: "first", y: 1 }, { x: "last", y: 2 }] },
    { label: "B", points: [{ x: "last", y: 3 }] },
  ]);
  assert.equal((svg.match(/<circle cx="700.0"/g) || []).length, 2);
});

test("scatter points remain unconnected and unavailable numeric samples are omitted", () => {
  const svg = render([{ label: "A", points: [{ x: 0, y: 1 }, { x: 1, y: null }, { x: 2, y: 2 }] }], "scatter");
  assert.equal((svg.match(/<circle /g) || []).length, 2);
  assert.doesNotMatch(svg, /<path /);
  assert.match(svg, /<circle cx="700.0"/);
});


test("spin partners share an orbital color and use different line styles without changing data", () => {
  const up = context.scientificSeriesStyle("dos", { label: "Fe d ↑" }, 4);
  const down = context.scientificSeriesStyle("dos", { label: "Fe d ↓" }, 5);
  assert.equal(up.color, down.color);
  assert.equal(up.dash, "solid");
  assert.equal(down.dash, "dash");
  const svg = render([{ label: "Fe d ↓", points: [{ x: -1, y: 2 }, { x: 1, y: 3 }] }], "line", "dos");
  assert.match(svg, /stroke-dasharray="5 3"/);
});

test("scientific uncertainty uses asymmetric bars and does not invent missing errors", () => {
  const points = [{ x: 1, y: 10, error_low: 2, error_high: 3 }, { x: 2, y: 12 }, { x: 3, y: 9, error: 1 }];
  const errors = context.scientificSeriesErrors({ points });
  assert.deepEqual(Array.from(errors.array), [3, null, 1]);
  assert.deepEqual(Array.from(errors.arrayminus), [2, null, 1]);
  assert.equal(errors.symmetric, false);
  assert.equal(context.scientificPointError({ error_low: -1, error_high: 2 }), null);
  assert.equal(context.scientificSeriesErrors({ points: [{ x: 1, y: 1 }] }), null);
  const svg = render([{ label: "Mean and conditional CI", points }], "line", "sampling_diagnostics");
  assert.equal((svg.match(/data-error-bar="true"/g) || []).length, 2);
  assert.doesNotMatch(svg, /NaN|Infinity/);
});

test("result-version labels preserve the orbital pair and down-spin dash", () => {
  const scope = require("../task_scope.js");
  const [up, down] = scope.selectResultVersion({ figures: [{ series: ["↑", "↓"].map(spin => ({
    label: "Fe d " + spin, series_id: spin, points: [{ point_id: spin, x: 0, y: 1 }],
  })) }] }).figures[0].series;
  const first = context.scientificSeriesStyle("dos", up, 0);
  const second = context.scientificSeriesStyle("dos", down, 1);
  assert.equal(first.color, second.color);
  assert.equal(second.dash, "dash");
  assert.match(render([up, down], "line", "dos"), /stroke-dasharray="5 3"/);
});

test("negative grouped bars share the zero baseline and stay within the axes", () => {
  const svg = render(["A", "B"].map(label => ({ label, points: [
    { x: "first", y: -74.3 }, { x: "last", y: -71.4 },
  ] })), "bar");
  const bars = [...svg.matchAll(/<rect x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)"/g)];
  assert.equal(bars.length, 4);
  for (const [, x, y, width, height] of bars) {
    assert.ok(+x >= 68 && +x + +width <= 700, "outer bars must not be cropped");
    assert.ok(+y >= 18 && +y + +height <= 242.1, "zero baseline must be visible");
  }
});

test("uncertainty never survives the loss of the underlying measurement", () => {
  assert.equal(context.scientificSeriesErrors({ points: [{ x: 1, y: null, error: 2 }] }), null);
});

test("excluding a foreign measurement leaves no interpolated line or foreign label", () => {
  const scope = require("../task_scope.js");
  const points = ["a", "b", "a"].map((task, x) => ({ task_ids: [task], point_id: String(x), x, y: x, label: task + "-only" }));
  const view = scope.selectResultVersion(scope.selectProjection({ figures: [{ chart_type: "line", series: [{ points }] }] }, "a"));
  const svg = render(view.figures[0].series);
  assert.match(svg, /<path d="M 68.0 [\d.]+ +M 700.0 [\d.]+"/);
  assert.doesNotMatch(svg, /b-only/);
});

test("small spectral intervals retain distinct ticks, a separate axis title and a continuous curve", () => {
  const svg = render([{ label: "IR", points: [{ x: 5481.1, y: 0 }, { x: 5481.2, y: 0 }] }], "line", "spectrum");
  const labels = [...svg.matchAll(/y="([^"]+)" text-anchor="middle" font-size="10" fill="#5f5f59">([^<]+)</g)];
  assert.equal(new Set(labels.map(match => match[2])).size, 5);
  const titleY = svg.match(/y="([^"]+)" text-anchor="middle" font-size="11" fill="#111111">State/)[1];
  assert.ok(+titleY - +labels[0][1] >= 13);
  assert.doesNotMatch(svg, /<circle/);
});
