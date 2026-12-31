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
