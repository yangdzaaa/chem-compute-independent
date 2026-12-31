const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const ts = require("typescript");

const source = fs.readFileSync(path.join(__dirname, "../src/structure-controls.ts"), "utf8");
const js = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
}).outputText;
const api = {};
require("node:vm").runInNewContext(js, {exports: api, require: () => ({})});

test("displayed site numbers match the sidebar without renumbering stored or custom labels", () => {
  let count = 3;
  const all = { origins: "positions", texts: "index" };
  const selected = { ...all, selection: [2, 0] };
  const custom = { origins: "positions", texts: ["0", "7", "O3"] };
  const symbols = { origins: "positions", texts: "symbols" };
  const settings = [all, selected, custom, symbols];
  const draw = function () { return this.settings.concat(this.overlaySettings); };
  const manager = { settings, overlaySettings: [all], drawAtomLabels: draw };
  const viewer = {
    guiManager: { gui: { domElement: { parentElement: { style: {} } } } },
    tjs: { scene: { add() {} } }, selectionManager: { pickSelection() {} },
    avr: { ALManager: manager, atoms: { getAtomsCount: () => count } },
  };
  const controls = Object.assign(Object.create(api.StructureControls.prototype), {
    nativeDetails: { append() {} }, measurements: { userData: {} }, cleanup: [],
    stage: { addEventListener() {}, removeEventListener() {} },
  });
  controls.attach(viewer, () => {});
  const layers = manager.drawAtomLabels();
  assert.deepEqual([...layers[0].texts], ["1", "2", "3"]);
  assert.deepEqual([...layers[1].texts], ["3", "1"]);
  assert.deepEqual(layers[1].selection, [2, 0]);
  assert.equal(layers[2], custom);
  assert.equal(layers[3], symbols);
  assert.equal(layers[4], all);
  assert.equal(manager.settings, settings);
  assert.equal(all.texts, "index");
  count = 2;
  manager.settings = [all];
  assert.deepEqual([...manager.drawAtomLabels()[0].texts], ["1", "2"]);
  controls.cleanup.forEach(fn => fn());
  assert.equal(manager.drawAtomLabels, draw);
});

test("measurements follow coordinate edits, not a new selection or a reused atom number", () => {
  const geometry = {
    site_ids: ["O", "H1", "H2"], positions: [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
    cell: [[3, 0, 0], [0, 3, 0], [0, 0, 3]], pbc: [true, true, true],
  };
  const redraws = [];
  const native = {
    settings: {}, meshes: {},
    measure(indices) {
      if (!indices.length) { this.settings = {}; return; }
      this.settings[Object.keys(this.settings).length] = {indices, toDict() { return this; }};
    },
    drawMeasurements() { redraws.push(Object.values(this.settings).map(s => s.indices.join("-"))); },
    setSettings(settings) { Object.assign(this.settings, settings); this.drawMeasurements(); },
  };
  const avr = { Measurement: native, selectedAtomsIndices: [0, 1] };
  const controls = Object.assign(Object.create(api.StructureControls.prototype), {
    viewer: { avr, tjs: { render() {} } }, currentGeometry: () => geometry,
    selectedSites: [], periodicMeasurements: [], clearPeriodicGraphics() {},
  });
  controls.measure();
  avr.selectedAtomsIndices.push(2);
  controls.measure();
  avr.selectedAtomsIndices.splice(0);
  controls.refreshMeasurements(geometry);
  assert.equal(redraws.length, 0);
  geometry.positions[1][0] = 1.25;
  controls.refreshMeasurements(geometry);
  assert.deepEqual(redraws, [["0-1", "0-1-2"]]);
  geometry.site_ids[2] = "H3";
  controls.refreshMeasurements(geometry);
  assert.deepEqual(redraws[1], ["0-1"]);
  geometry.site_ids.reverse();
  controls.refreshMeasurements(geometry);
  assert.deepEqual(native.settings, {});
  const image = [{ index: 1, offset: [0, 0, 0] }, { index: 1, offset: [1, 0, 0] }];
  controls.periodicMeasurements = [image];
  controls.rememberMeasurements();
  controls.drawPeriodicMeasurement = sites => assert.equal(sites, image);
  geometry.cell[0][0] = 4;
  controls.refreshMeasurements(geometry);
  assert.equal(controls.periodicMeasurements.length, 1);
  geometry.pbc[0] = false;
  controls.refreshMeasurements(geometry);
  assert.equal(controls.periodicMeasurements.length, 0);
});
