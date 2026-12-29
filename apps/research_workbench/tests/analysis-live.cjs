"use strict";
// Actual workbench navigation, file revisions and scientific analysis exports.
const assert = require("node:assert/strict");
const crypto = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("@playwright/test");
const { loopback, fixture } = require("./live-target.cjs");
const origin = loopback(process.env.CHEM_COMPUTE_WORKBENCH_URL);
const evidence = process.env.CHEM_COMPUTE_FRONTEND_EVIDENCE;
const id = `analysis-${Date.now()}-${process.pid}`;
const sha = data => crypto.createHash("sha256").update(data).digest("hex");

(async () => {
  const first = await fixture(origin, process.env.CHEM_COMPUTE_WORKBENCH_PROJECT_ROOT, process.env.CHEM_COMPUTE_WORKBENCH_PROJECT);
  const other = await fixture(origin, process.env.CHEM_COMPUTE_OTHER_PROJECT_ROOT);
  assert.notEqual(first.id, other.id);
  assert.ok(path.isAbsolute(evidence));
  fs.mkdirSync(evidence, { recursive: true });
  const read = name => fs.readFileSync(path.join(first.root, name));
  const scene = id + ".scene.json", recovered = id + ".recovered.json", plot = id + ".plot.json";
  assert.ok(!fs.readdirSync(first.root).some(file => file.startsWith(id)));
  const browser = await chromium.launch({ executablePath: process.env.CHEM_COMPUTE_BROWSER || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" });
  const context = await browser.newContext({ viewport: { width: 1440, height: 960 } });
  const errors = [], writes = [];
  await context.route("**/*", route => {
    const req = route.request();
    if (req.url().startsWith("data:")) return route.continue();
    if (!req.url().startsWith(origin + "/")) { errors.push(req.url()); return route.abort(); }
    if (req.method() !== "GET") {
      writes.push(req.url());
      if (req.url() !== `${origin}/api/projects/${first.id}/analysis`) return route.abort();
    }
    return route.continue();
  });
  context.on("weberror", event => errors.push(event.error().message));
  const page = await context.newPage();
  async function run(target, operation, expected = 200) {
    await target.selectOption("#operation", operation);
    const pending = target.waitForResponse(r => r.url().endsWith("/analysis") && r.request().method() === "POST");
    await target.click("#run");
    const response = await pending;
    await target.waitForFunction(() => !document.getElementById("run").disabled);
    assert.equal(response.status(), expected, (await response.text()).slice(0, 260));
    return response.json();
  }
  try {
    await page.goto(origin + "/?project=" + encodeURIComponent(first.id));
    await page.getByLabel("当前项目", { exact: true }).selectOption(first.id);
    await page.getByRole("link", { name: "高级分析与出图" }).click();
    await page.waitForFunction(() => !document.getElementById("run").disabled);
    assert.equal(await page.inputValue("#project"), first.id);
    await page.locator("section details summary").click();
    await page.fill("#path", scene);
    const document = { schema_version: "chem.compute.molecular-scene.v1", scene_id: id, atomnos: [1], frames: [[[0, 0, 0]]] };
    await page.fill("#document", JSON.stringify(document));
    const initial = await run(page, "save");
    assert.equal(initial.sha256, sha(read(scene)));
    const second = await context.newPage();
    await second.goto(page.url());
    await second.waitForFunction(() => !document.getElementById("run").disabled);
    await second.fill("#path", scene);
    await run(second, "load");
    await second.locator("section details summary").click();
    await second.fill("#document", JSON.stringify({ ...document, title: "new disk version" }));
    const changed = await run(second, "save");
    const draft = JSON.stringify({ ...document, title: "unsaved first draft" });
    await page.fill("#document", draft);
    await page.selectOption("#project", other.id);
    for (const field of ["path", "document", "options"]) assert.equal(await page.inputValue("#" + field), "");
    assert.ok(await page.isDisabled("#save"));
    assert.ok(!(await page.innerText("#result")).includes(initial.sha256));
    await page.selectOption("#project", first.id);
    assert.equal(await page.inputValue("#document"), draft);
    assert.equal(await page.inputValue("#path"), scene);
    await run(page, "save", 409);
    assert.match(await page.innerText("#status"), /冲突.*保留草稿.*另存/);
    assert.equal(sha(read(scene)), changed.sha256);
    assert.equal(await page.inputValue("#document"), draft);
    await page.fill("#path", recovered);
    await page.click("#save");
    await page.waitForFunction(() => !document.getElementById("save").disabled);
    assert.equal(JSON.parse(read(recovered)).title, "unsaved first draft");
    assert.equal(sha(read(scene)), changed.sha256);
    assert.ok(!fs.existsSync(path.join(other.root, scene)));

    // Restoring a historical version must also rebind the editor's save baseline.
    const history = await run(second, "revisions");
    const original = history.revisions.find(item => item.sha256 === initial.sha256);
    assert.ok(original?.id);
    await second.locator("#analysis-form summary").click();
    await second.fill("#options", JSON.stringify({ revision_id: original.id, base_sha256: initial.sha256 }));
    await run(second, "restore", 409);
    assert.equal(sha(read(scene)), changed.sha256);
    assert.match(await second.innerText("#status"), /冲突/);
    await second.fill("#options", JSON.stringify({ revision_id: original.id }));
    await run(second, "restore");
    assert.equal(sha(read(scene)), initial.sha256);
    assert.deepEqual(JSON.parse(await second.inputValue("#document")), JSON.parse(read(scene)));
    assert.ok((await second.innerText("#binding")).includes(initial.sha256));
    await second.fill("#document", JSON.stringify({ ...document, title: "after restore" }));
    const afterRestore = await run(second, "save");
    assert.equal(sha(read(scene)), afterRestore.sha256);
    const unsaved = JSON.stringify({ ...document, title: "still editing" });
    await second.fill("#document", unsaved);
    await second.selectOption("#operation", "restore");
    const dismiss = second.waitForEvent("dialog").then(dialog => dialog.dismiss());
    await second.click("#run");
    await dismiss;
    assert.equal(sha(read(scene)), afterRestore.sha256);
    assert.equal(await second.inputValue("#document"), unsaved);

    // A lost readback must leave a usable draft and must never retry the write.
    let restoreCalls = 0;
    await second.route("**/analysis", route => {
      const op = route.request().postDataJSON().operation;
      if (op === "restore") restoreCalls++;
      return op === "load" ? route.abort() : route.fallback();
    });
    second.once("dialog", dialog => dialog.accept());
    await run(second, "restore");
    assert.equal(restoreCalls, 1);
    assert.equal(sha(read(scene)), initial.sha256);
    assert.equal(await second.inputValue("#document"), unsaved);
    assert.match(await second.innerText("#status"), /勿重复恢复/);
    assert.ok(!(await second.innerText("#binding")).includes(afterRestore.sha256));

    await page.fill("#source", "nonorthogonal_origin.cube");
    await page.locator("#analysis-form summary").click();
    await page.fill("#options", JSON.stringify({ plot_path: plot }));
    const outside = await run(page, "profile");
    assert.equal(outside.result.plot.reason, "profile_outside_field");
    assert.match(await page.innerText("#status"), /未生成图形/);
    assert.ok(!fs.existsSync(path.join(first.root, plot)));
    await page.fill("#parameters", JSON.stringify({ start: [1.2, -2.3, 0.4], end: [3.6, -1.7, 0.4], samples: 13 }));
    await page.click("#run");
    await page.waitForFunction(() => !document.getElementById("run").disabled);
    const result = JSON.parse(await page.innerText("#result")).result;
    assert.equal(result.plot.sha256, sha(read(plot)));
    assert.equal(result.points.length, 13);
    await page.fill("#options", "{}");
    await page.fill("#path", plot);
    await page.fill("#stem", id);
    const exported = await run(page, "plot_export");
    assert.equal(exported.figure_identity, result.plot.figure_identity);
    assert.deepEqual(exported.page_mm, [272.29, 208.41]);
    assert.deepEqual(exported.artifacts.map(item => item.path), [id + ".png", id + ".pdf"]);
    for (const artifact of exported.artifacts) {
      const link = page.getByRole("link", { name: artifact.path, exact: true });
      const downloaded = page.waitForEvent("download");
      await link.click();
      const bytes = fs.readFileSync(await (await downloaded).path());
      assert.equal(sha(bytes), artifact.sha256);
      if (artifact.path.endsWith(".png")) {
        for (const [i, mm] of exported.page_mm.entries()) assert.ok(Math.abs(bytes.readUInt32BE(16 + 4*i) - 600*mm/25.4) < 1);
      } else {
        const media = bytes.toString("latin1").match(/\/MediaBox\s*\[([^\]]+)\]/);
        assert.ok(media, "Expected an explicit PDF page size");
        const box = media[1].trim().split(/\s+/).map(Number);
        for (const [i, mm] of exported.page_mm.entries()) assert.ok(Math.abs((box[i+2] - box[i])*25.4/72 - mm) < 0.01);
      }
    }
    await page.locator("#artifacts img").evaluate(img => img.decode());
    await page.locator("#artifacts").screenshot({ path: path.join(evidence, "analysis-preview.png") });
    await page.fill("#options", "{");
    await page.click("#run");
    assert.equal(await page.locator("#artifacts a").count(), 0);
    assert.equal(await page.inputValue("#document"), draft);
    assert.equal(new URL(await page.locator("#workbench").getAttribute("href"), origin).searchParams.get("project"), first.id);
    // Synthetic references exercise the actual analysis endpoint without locating user jobs.
    const helium = (source, energy, atom_indices) => ({
      source, energy, unit:"hartree", method:"HF", basis:"def2-SVP", environment:"gas", charge:0,
      multiplicity:1, atom_indices, atomnos:atom_indices.map(()=>2), xyz_angstrom:atom_indices.map(i=>[3*i,0,0])
    });
    const parameters = {complex_energy_kind:"uncorrected_electronic", complex:helium("cluster", -8.401, [0,1,2]),
      fragments:["A", "B", "C"].map((label, i)=>({label, frozen:helium(label,-2.8,[i])}))};
    await page.fill("#options", "{}");
    for (const field of ["source", "stem", "path", "output"]) await page.fill("#" + field, "");
    await page.selectOption("#engine", "orca");
    await page.selectOption("#operation", "fragment_energies");
    const analyze = async (data, expected) => {
      await page.fill("#parameters", JSON.stringify(data));
      const pending = page.waitForResponse(r=>r.url().endsWith("/analysis") && r.request().method()==="POST");
      await page.click("#run");
      const response = await pending;
      assert.equal(response.status(), expected);
      await page.waitForFunction(() => !document.getElementById("run").disabled);
    };
    await analyze(parameters, 200);
    const summary = page.locator("#energies");
    assert.match(await summary.textContent(), /3 个碎片.*未核对原始输出.*EhkJ\/mol.*-0.001.*-2.625.*BSSE 修正量——/);
    await page.selectOption("#project", other.id);
    assert.equal(await summary.textContent(), "");
    await page.selectOption("#project", first.id);
    assert.equal(await summary.textContent(), "");
    assert.match(await page.innerText("#hint"), /ghost/);
    assert.equal(await page.inputValue("#parameters"), JSON.stringify(parameters));
    parameters.fragments[0].ghost = {...helium("A-ghost",-2.8001,[0]), ghost_indices:[1,2]};
    await analyze(parameters, 400);
    assert.equal(await summary.textContent(), "");
    assert.match(await page.innerText("#result"), /partial_ghost_set/);
    for (const [i,f] of parameters.fragments.entries()) {
      f.ghost = {...helium(f.label+"-ghost",-2.8001,[i]), ghost_indices:[0,1,2].filter(n=>n!==i)};
      f.relaxed = {...helium(f.label+"-optimized",-2.8,[i]), optimized:true};
    }
    await analyze(parameters, 200);
    assert.match(await summary.textContent(), /BSSE 修正量0.0003.*总形变能00.*结合能（CP）-0.0007/);
    const energiesPath = id + ".fragments.json";
    await page.fill("#output", energiesPath);
    await analyze(parameters, 200);
    assert.match(await page.innerText("#status"), /电子能已保存/);
    assert.equal(JSON.parse(await page.innerText("#result")).sha256, sha(read(energiesPath)));
    const viewer = await context.newPage();
    await viewer.goto(page.url());
    await viewer.waitForFunction(() => !document.getElementById("run").disabled);
    await viewer.fill("#path", energiesPath);
    const loaded = await run(viewer, "load");
    assert.equal(loaded.sha256, sha(read(energiesPath)));
    assert.match(await viewer.locator("#energies").textContent(), /历史文件.*结合能（CP）-0.0007/);
    assert.match(await viewer.innerText("#status"), /未重新计算/);
    await viewer.close();
    assert.equal(await page.inputValue("#document"), draft);
    await page.selectOption("#operation","tables");
    assert.equal(await summary.textContent(), "");
    assert.deepEqual(errors, []);
    const report = { status: "passed", project: first.id, other: other.id, writes: writes.length, conflict: 409, outside: outside.result.plot, exported };
    fs.writeFileSync(path.join(evidence, "analysis-result.json"), JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report));
  } catch (error) {
    await page.screenshot({ path: path.join(evidence, "analysis-failure.png") });
    throw error;
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
