"use strict";
const assert = require("node:assert/strict");

exports.crystal = "cross\n1.0\n8 0 0\n0 8 0\n0 0 8\nH\n2\nSelective dynamics\nDirect\n0.10 0.50 0.50 T F F\n0.90 0.50 0.50 F F F\n";

exports.checkOffsets = async function (page, checkpoint = async () => {}) {
  const button = name => page.getByRole("button", { name, exact: true });
  const frames = () => page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
  const stage = page.locator(".wb-workspace:not([hidden]) .wb-weas-stage");
  const extension = page.getByLabel("周期显示扩展", { exact: true });
  await extension.fill("0.2"); await extension.dispatchEvent("change");
  await button("居中").click();
  await page.getByLabel("原子标签", { exact: true }).selectOption("Index");
  await frames();
  const centers = () => stage.locator(".atom-label").evaluateAll(elements => elements.slice(0, 2).map(element => {
    const r = element.getBoundingClientRect();
    return [r.x + r.width / 2, r.y + r.height / 2];
  }));
  const [first, second] = await centers();
  const pick = async ([x, y]) => {
    await page.keyboard.down("Shift");
    try { await page.mouse.click(x, y); } finally { await page.keyboard.up("Shift"); }
  };
  // x=0.8 and x=7.2 span 0.8 cells. Pick the displayed copy at x=-0.8.
  await pick(first);
  await pick([second[0] - (second[0] - first[0]) / 0.8, second[1]]);
  const check = async (count, distance) => {
    await frames();
    assert.match(await page.locator(".wb-selection-info").innerText(), /H #2 .*offset \[-1,0,0\]/);
    assert.deepEqual(await stage.locator(".wb-periodic-site-note:visible").allTextContents(), ["#2 [-1,0,0]"]);
    const readings = await stage.locator(".wb-measurement-label, .axis-label").allTextContents();
    assert.deepEqual(readings.filter(t => /^\d+\.\d+/.test(t)), Array(count).fill(distance + " Å"));
  };
  await button("测量").click(); await check(1, "1.6000");
  const x = page.getByLabel("站点 1 x Å", { exact: true });
  await x.fill("1");
  await page.locator(".wb-coordinate-row").filter({ has: x }).getByRole("button", { name: "应用坐标" }).click();
  await button("测量").click(); await check(2, "1.8000");
  await checkpoint("edit", "1.8000 Å");
  await button("撤销").click(); await check(2, "1.6000");
  await checkpoint("undo", "1.6000 Å");
  await button("重做").click(); await check(2, "1.8000");
  await checkpoint("redo", "1.8000 Å");

  const labels = page.getByLabel("原子标签", { exact: true });
  await labels.selectOption("Symbol"); await frames();
  assert.equal(await stage.locator(".wb-periodic-site-note:visible").count(), 0);
  await labels.selectOption("Index"); await check(2, "1.8000");

  // An explicit pick of the home cell is not a minimum-image request.
  await button("清除测量").click();
  // Bringing the sidebar control into view may scroll the whole stage.
  await frames();
  assert.equal(await stage.locator(".wb-periodic-site-note").count(), 0);
  const [moved, home] = await centers();
  await pick([home[0] - (home[0] - moved[0]) * 8 / 6.2, home[1]]);
  await frames();
  assert.doesNotMatch(await page.locator(".wb-selection-info").innerText(), /H #2/);
  await pick((await centers())[1]);
  await button("测量").click();
  await frames();
  assert.match(await page.locator(".wb-selection-info").innerText(), /H #2 .*offset \[0,0,0\]/);
  assert.ok((await stage.locator(".axis-label").allTextContents()).includes("6.200"));
  await checkpoint("home", "6.200");
};
