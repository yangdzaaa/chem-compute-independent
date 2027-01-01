"use strict";
const $ = id => document.getElementById(id);
const labels = {
  fragment_energies:"多碎片相互作用与结合能",
  import:"导入完整结果",from_task:"复用已有任务分析",tables:"科学量与张量表",orbitals:"轨道与能隙",trajectory:"轨迹与反应坐标",
  ir:"红外光谱",uv_vis:"UV-Vis 光谱",raman:"Raman 光谱",vibration:"生成振动动画场景",scene:"生成分子场景",
  load:"读取共享文档",save:"保存共享文档",revisions:"文件历史",restore:"恢复文件版本",
  render:"导出场景图片",plot_export:"导出科学图",animation:"导出动画 GIF",sequence:"导出逐帧图片",field:"读取 CUBE 场",profile:"一维剖面",
  slice:"二维切片与等高线",slice_export:"导出切片图",combine:"格点运算",integrate:"积分与电荷位移",isosurface:"等值面",
  wavefunction:"波函数信息",multiwfn:"Multiwfn 高级分析",export_data:"导出科学数据",capabilities:"可用分析能力"
};
const examples = {
  ir:{fwhm:16},uv_vis:{fwhm:.2,axis:"eV",peak_shape:"gaussian",samples:1001},
  raman:{fwhm:16,laser_wavelength_nm:532,temperature_k:298.15,activity_convention:"static"},
  vibration:{mode_index:0,amplitude_angstrom:.3,frame_count:24},trajectory:{coordinate:[0,1]},
  profile:{start:[0,0,0],end:[1,1,1],samples:101},
  slice:{origin:[0,0,0],u:[2,0,0],v:[0,2,0],shape:[100,100],contours:[.01,.02]},
  integrate:{axis:2},isosurface:{level:.02},combine:{coefficients:[1,-1]},animation:{duration_ms:80,dpi:72}
};
// Revisions belong to one file in one project. Drafts live in this tab only.
const drafts = new Map();
const entry = new URLSearchParams(location.search);
const fields = ["operation", "engine", "task", "source", "path", "output", "stem", "parameters", "options", "document"];
const isPlot = doc => doc?.schema_version === "chem.compute.scientific-plot.v1";
const spectra = new Set(["ir","raman","uv_vis"]);
const molecularViews = new Set(["scene","vibration","orbitals","tables","trajectory","ir","uv_vis","raman","export_data"]);
const documentViews = new Set([...molecularViews,"plot_export","slice_export","render","animation","sequence"]);
let analysisBinding = null, taskOutput = "", logSegment = null, generation = 0;
let active = "", revision = null, savedText = "", pending = false;
for (const [value,label] of Object.entries(labels)) $("operation").add(new Option(label,value));
function chooseOperation(){
  $("parameters").value = JSON.stringify(examples[$("operation").value] || {},null,2);
  showHint();
}
function showHint(){
  if (["field","combine","isosurface"].includes($("operation").value)) {
    const mesh = $("operation").value === "isosurface";
    $("hint").textContent = "留空“保存到”可查看结果。要导出 " + (mesh ? "OBJ / PLY" : "CUBE") +
      "，请先保存为项目内 .json 文件，点击结果中的“打开已保存文件”，再选择“导出科学数据”。";
    return;
  }
  if ($("operation").value === "export_data") {
    $("hint").textContent = "在“保存到”填写项目内新文件名：.xlsx 科学量表、.xyz 结构帧、.json 完整数据。标量场可用 .cube，网格可用 .obj 或 .ply。";
    return;
  }
  if ($("operation").value === "fragment_energies") {
    $("hint").textContent = "按分析 Skill 填写 complex_energy_kind、complex 和 fragments。原子从 0 编号。每个碎片需有 frozen，ghost 和 relaxed 分别成套提供。选填原始路径核对 ORCA 复合物单点或 Gaussian CP 摘要。留空“保存到”可直接比较数值。";
    return;
  }
  $("hint").textContent = "路径相对于当前项目。原子、振动模式和结构帧编号从 0 开始；图形和场景保存后可以继续编辑。";
}
$("operation").addEventListener("change",chooseOperation);
let plotDownload = "";
function releasePlot(){
  if (plotDownload) URL.revokeObjectURL(plotDownload);
  plotDownload = "";
}
function showPlotHistory(project, path, revisions){
  // Deletions remain in the raw history but have no file to open.
  const versions = revisions.filter(item => item?.id && typeof item.sha256 === "string" && item.sha256);
  if (!versions.length) return;
  const select = document.createElement("select"), info = document.createElement("span");
  select.setAttribute("aria-label","只读查看科学图版本");
  select.add(new Option("只读查看科学图版本…",""));
  versions.forEach((item,index) => {
    const label = item.action === "original" ? "原始" : item.action === "restore" ? "恢复" : "记录";
    const current = item.sha256 === revision.hash ? " · 与已读版相同" : "";
    select.add(new Option(`${label} · ${new Date(item.created).toLocaleString()} · ${item.sha256.slice(0,10)}${current}`, String(index)));
  });
  $("artifacts").append(select, info);
  const listText = $("result").textContent;
  let sequence = 0;
  select.addEventListener("change",async () => {
    const request = ++sequence;
    const current = () => select.isConnected && request === sequence && active === project;
    releasePlot();
    $("result").textContent = listText;
    info.replaceChildren();
    if (!select.value) return;
    const version = versions[Number(select.value)];
    info.textContent = "正在读取…";
    try {
      const response = await fetch(`/api/projects/${encodeURIComponent(project)}/plots`,{
        method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({operation:"read_revision",path,revision_id:version.id,sha256:version.sha256})});
      if (!response.ok) throw new Error("plot_revision_unavailable");
      const blob = await response.blob();
      const text = await blob.text(), plot = JSON.parse(text);
      if (!current()) return;
      const series = plot.datasets.map(row =>
        [row.label, row.source?.task_id, row.style?.visible === false ? "隐藏" : ""].filter(Boolean).join(" · "));
      info.textContent = ["只读，未替换编辑区", plot.title, plot.x_axis.unit, plot.y_axis.unit, ...series].filter(Boolean).join(" ｜ ") + " ";
      const link = document.createElement("a");
      link.href = plotDownload = URL.createObjectURL(blob);
      link.download = path.split("/").pop().replace(/\.json$/i,"") + "." + version.sha256.slice(0,10) + ".json";
      link.textContent = "下载此版本 JSON";
      info.append(link);
      $("result").textContent = text;
    } catch {
      if (current()) info.textContent = "未取得有效的科学图版本，已保留编辑区与当前文件。";
    }
  });
}
function clearResults(){
  releasePlot();
  $("energies").replaceChildren();
  $("artifacts").replaceChildren();
  $("result").textContent = "";
  $("status").textContent = "";
}
for (const id of fields) $(id).addEventListener(id === "operation" ? "change" : "input", () => {
  if (!pending && id !== "document") clearResults();
});
function showEnergies(data, snapshot){
  const target = $("energies");
  const scope = {orca_complex_single_point_only:"仅核对 ORCA 复合物单点",
    gaussian_counterpoise_summary:"已核对 Gaussian CP 摘要", none:"未核对原始输出"};
  const info = document.createElement("p");
  const source = snapshot ? "历史文件，尚未复核来源" : scope[data.native_check] || "来源待核对";
  info.textContent = `${data.components.fragments.length} 个碎片 · ${source}。碎片数据由调用方提供。下表为电子能，未计热修正。— 表示缺测。`;
  const table = document.createElement("table");
  const header = table.insertRow();
  for (const label of ["能量项","Eh","kJ/mol"]) {
    const cell = document.createElement("th"); cell.scope = "col"; cell.textContent = label; header.append(cell);
  }
  const add = (label, energy) => {
    const row = table.insertRow(), name = document.createElement("th");
    name.scope = "row"; name.textContent = label; row.append(name);
    for (const number of [energy?.hartree, energy?.kj_mol])
      row.insertCell().textContent = Number.isFinite(number) ? String(Number(number.toPrecision(9))) : "—";
  };
  add("相互作用能（未校正）", data.interaction_raw);
  add("BSSE 修正量", data.bsse);
  add("相互作用能（CP）", data.interaction_cp);
  for (const fragment of data.components.fragments)
    add(fragment.label + " · 形变能", data.fragment_deformation?.[fragment.label]);
  add("总形变能", data.deformation);
  add("结合能（未校正）", data.binding_raw);
  add("结合能（CP）", data.binding_cp);
  const notes = document.createElement("p");
  notes.textContent = Array.isArray(data.warnings) ? data.warnings.filter(w=>typeof w === "string").join(" · ") : "";
  target.replaceChildren(info,table,notes);
}
function scientificReading(body, reply){
  const snapshot = body.operation === "load";
  const data = snapshot ? reply.document : reply.result;
  if (reply.status !== "ok" || !data) return "";
  const prefix = snapshot ? "历史文件，未复核来源 · " : "";
  if (snapshot && isPlot(data) && Array.isArray(data.datasets) && data.datasets.length) {
    const task = data.datasets.length === 1 && data.datasets[0]?.source?.task_id;
    const label = task ? "记录任务 " + task : data.datasets.length + " 组数据";
    const kind = data.kind === "spectrum" ? "光谱图" : "科学图";
    const axes = [data.x_axis?.unit && "横轴 " + data.x_axis.unit, data.y_axis?.unit && "纵轴 " + data.y_axis.unit];
    return prefix + [kind, label, ...axes, "展开“编辑当前文档”可修改图题和图例"].filter(Boolean).join(" · ");
  }
  if (snapshot || spectra.has(body.operation)) {
    if (data.status === "unavailable" && data.reason === "no_usable_spectral_data")
      return prefix + "无可用光谱数据，请核对原始输出与缺测项。";
    if (data.status === "available" && Array.isArray(data.sticks) && data.sticks.length &&
        typeof data.x_unit === "string" && typeof data.y_unit === "string" && data.processing_id)
      return prefix + `光谱 · ${data.sticks.length} 条谱线 · 横轴 ${data.x_unit} · 纵轴 ${data.y_unit}` +
        (data.omitted?.length ? ` · 已略过 ${data.omitted.length} 项，详见原始数据` : "");
  }
  if (snapshot ? data.definition !== "occupied/unoccupied orbital gap per spin channel" : body.operation !== "orbitals")
    return "";
  if (data.unit !== "eV" || !Array.isArray(data.channels) || data.channels.length > 2 ||
      !data.channels.every(c => ["restricted","alpha","beta"].includes(c?.spin))) return "";
  if (!data.channels.length) return prefix + "无可用轨道数据，请核对原始输出。";
  const value = number => Number.isFinite(number) ? Number(number.toPrecision(9)) + " eV" : "—";
  let complete = 0;
  const rows = data.channels.map(channel => {
    const spin = {restricted:"共用能量轴",alpha:"α",beta:"β"}[channel.spin];
    if (channel.status === "occupation_unavailable") return spin + "：占据数缺失或无效";
    const h = channel.homo?.energy, l = channel.lumo?.energy;
    const valid = channel.status !== "incomplete" && [h,l,channel.gap].every(Number.isFinite);
    if (valid) complete++;
    return spin + "：HOMO " + value(h) + "，LUMO " + value(l) + "，轨道能隙 " + value(valid ? channel.gap : null);
  });
  const source = [body.path, data.analysis_id].filter(x => typeof x === "string").join(" · ");
  $("energies").textContent = [...rows, source].filter(Boolean).join(" ｜ ");
  return prefix + (complete === rows.length ? "已读取轨道能隙" :
    (complete ? "部分通道无可用能隙" : "无可用轨道能隙") + "，— 表示缺测。");
}
// Only name a recorded output when the parser digest singles it out.
// Do not claim a current disk read or guess from the first log extension.
function recordedOutput(source, task){
  if (!task || source?.task_id !== task || !/^[a-f0-9]{64}$/.test(source.sha256)) return "";
  const matches = Object.entries(source.output_identity || {}).filter(([,file])=>file?.sha256 === source.sha256);
  return matches.length === 1 ? " · 记录输出 " + matches[0][0] : "";
}
function pathValue(id){
  // A non-blank filename is an identity, not prose to be trimmed.
  const value = $(id).value;
  return value.trim() ? value : "";
}
function segmentScope(source){
  const {segment_count:count,segment_index:index,start_line:start,end_line:end} = source || {};
  if (!Number.isSafeInteger(count) || count < 2 || !Number.isSafeInteger(index) || index < 0 || index >= count)
    return null;
  const lines = Number.isSafeInteger(start) && start > 0 && Number.isSafeInteger(end) && end >= start
    ? ` · 第 ${start}–${end} 行` : "";
  return {count, index, note:`已读取第 ${index+1} 段，共 ${count} 段${lines}`};
}
function sameLog(){
  return analysisBinding?.source_path && !analysisBinding.task_id && !$("task").value.trim() &&
    analysisBinding.project_id === active &&
    analysisBinding.source_path === pathValue("source") && analysisBinding.engine === $("engine").value;
}
function segmentRequest(){
  const n = Number($("segment").value);
  if (!sameLog() || !logSegment || pathValue("path") || !Number.isSafeInteger(n) || n < 1 || n > logSegment.count)
    throw new Error("请核对日志来源和段号。");
  // Do not replay output paths, plot options or any other operation on a segment change.
  return {operation:"import",engine:analysisBinding.engine,source_path:analysisBinding.source_path,segment_index:n-1};
}
// Keep one editable document. Commit text on blur, not per keystroke on a long curve.
let plotIndex = -1, plotDirty = false;
function commitPlotText(){
  if (!plotDirty) return;
  const doc = JSON.parse($("document").value);
  if (plotIndex < 0) doc.title = $("plot-text").value;
  else doc.datasets[plotIndex].label = $("plot-text").value;
  $("document").value = JSON.stringify(doc,null,2);
  plotDirty = false;
}
function selectPlotText(doc){
  plotIndex = Number($("plot-item").value);
  const row = doc.datasets[plotIndex];
  $("plot-text").value = row ? row.label : doc.title || "";
  const axes = [doc.x_axis,doc.y_axis].map((axis,i) => {
    const unit = row ? (i ? row.y_unit : row.x_unit) : axis?.unit;
    return [axis?.label || (i ? "Y" : "X"), unit].filter(Boolean).join(" / ");
  });
  $("plot-info").textContent = [...axes, row?.source?.task_id, row?.source?.source_ref?.file,
    row?.style?.visible === false ? "曲线已隐藏" : "", doc.style?.show_legend === false ? "图例已隐藏" : ""]
    .filter(Boolean).join(" · ");
}
function bindPlotText(doc){
  plotDirty = false;
  $("plot-editor").hidden = true;
  const select = $("plot-item");
  select.replaceChildren();
  if (!isPlot(doc) || !Array.isArray(doc.datasets) || !doc.datasets.every(row=>typeof row?.label==="string")) return;
  select.add(new Option("图题","-1"));
  doc.datasets.forEach((row,i)=>select.add(new Option(`图例 ${i+1} · ${row.dataset_id}`,String(i))));
  select.value = "-1";
  selectPlotText(doc);
  $("plot-editor").hidden = false;
}
function rebindPlotDraft(){
  let doc;
  if (revision?.plot) {
    try { doc = JSON.parse($("document").value); } catch { /* Keep incomplete raw JSON editable. */ }
  }
  bindPlotText(doc);
}
$("plot-item").addEventListener("change",()=>{
  commitPlotText();
  selectPlotText(JSON.parse($("document").value));
});
$("plot-text").addEventListener("input",()=>{
  plotDirty = true;
  $("status").textContent = "图中文字已修改，保存后再导出。";
});
$("plot-text").addEventListener("change",commitPlotText);
$("document").addEventListener("change",rebindPlotDraft);
// Keep only the shape of the verified document, not a second trajectory.
// Do not add UI metadata to the server's binding.
const exportShapes = new WeakMap();
let preset = null;
function noteExportShape(owner, doc){
  if (doc?.schema_version !== "chem.compute.molecular-analysis.v1") return;
  const data = doc.data, frames = data?.atomcoords ?? data?.frames;
  const count = Array.isArray(frames) && data?.atomnos?.length ? frames.length : 0;
  exportShapes.set(owner, {count, segment:segmentScope(doc.source)});
}
function exportOwner(){
  if ($("operation").value !== "export_data" || $("document").value !== savedText) return null;
  const task = $("task").value.trim(), path = pathValue("path"), source = pathValue("source");
  if (revision?.path === path && !task && !source) return revision;
  if (!analysisBinding || path || $("engine").value !== analysisBinding.engine) return null;
  const sameTask = !source && task && task === analysisBinding.task_id;
  return (sameLog() || sameTask) ? analysisBinding : null;
}
function clearPreset(){
  if (preset && $("output").value === preset.output) $("output").value = "";
  if (preset && $("parameters").value === preset.parameters) $("parameters").value = "{}";
  preset = null;
  $("export-choice").value = "";
}
function updateExport(){
  const owner = exportOwner(), shape = exportShapes.get(owner);
  if (preset && preset.owner !== owner) clearPreset();
  $("export-tools").hidden = !shape;
  if (!shape) return;
  const {count,segment} = shape;
  $("export-all").hidden = !count;
  $("export-all").textContent = "XYZ 全部帧（" + count + "）";
  $("export-last").hidden = count < 2;
  const custom = (pathValue("output") && $("output").value !== preset?.output) ||
    ($("parameters").value !== preset?.parameters && !/^\s*(?:\{\s*\})?\s*$/.test($("parameters").value)) ||
    !/^\s*(?:\{\s*\})?\s*$/.test($("options").value);
  $("export-choice").disabled = pending || !!custom;
  const note = custom ? "已保留手填内容，清空“保存到”及自定义参数和附加选项后可预填。" : "只预填，核对后点击执行。";
  $("export-note").textContent = note + (segment ? ` 第 ${segment.index+1} 段。` : "") +
    (count ? ` 末帧索引 ${count-1}（从 0 起），不代表收敛。` : "");
}
$("export-choice").addEventListener("change",()=>{
  const owner = exportOwner(), shape = exportShapes.get(owner), choice = $("export-choice").value;
  if (!shape || $("export-choice").disabled) return;
  if (!choice) { clearPreset(); updateExport(); return; }
  const name = (owner.path || owner.source_path || owner.task_id).split(/[\\/]/).pop();
  const stem = name.replace(/\.(?:json|log|out|fchk?|hess)$/i,"").replace(/[^\p{L}\p{N} ._-]/gu,"_");
  const segment = shape.segment ? ".segment-" + (shape.segment.index+1) : "";
  const suffix = {json:"analysis.json", xlsx:"xlsx", xyz:"frames.xyz", last:"last.xyz"}[choice];
  const output = (Array.from(stem).slice(0,44).join("").replace(/^[ .]+|[ .]+$/g,"") || "result") + segment + "." + suffix;
  const parameters = choice === "last" ? JSON.stringify({frame_index:shape.count-1},null,2) : "{}";
  $("output").value = output;
  $("parameters").value = parameters;
  preset = {owner,choice,output,parameters};
  updateExport();
});
for (const id of ["output","parameters","options"]) $(id).addEventListener("input",()=>{
  // A hand-edited frame index no longer describes the suggested .last.xyz.
  // A renamed file, in contrast, should still use the requested frame.
  if (preset && id === "output") preset.output = null;
  if (preset && (id === "parameters" || (id === "options" && preset.output))) clearPreset();
  updateExport();
});
function fileVersion(path, hash, doc){
  const source = doc?.schema_version === "chem.compute.molecular-analysis.v1" ? doc.source : null;
  const recorded = source?.task_id ? "任务 " + source.task_id : source?.path;
  const version = {path, hash, plot:isPlot(doc), recorded};
  noteExportShape(version, doc);
  return version;
}
function updateControls(){
  updateExport();
  $("plot-item").disabled = $("plot-text").disabled = pending;
  const path = pathValue("path");
  $("project").disabled = pending;
  for (const id of fields) $(id).disabled = pending || !active;
  $("run").disabled = pending || !active;
  $("save").disabled = pending || !active || !path || !$("document").value.trim();
  $("segment-picker").hidden = !(logSegment && sameLog() && !path);
  $("read-segment").disabled = $("segment").disabled = pending;
  if (!$("segment-picker").hidden) {
    $("segment-note").textContent = logSegment.note;
    $("segment").max = String(logSegment.count);
    $("segment").value = String(logSegment.index + 1);
  }
  const viewingFile = path && documentViews.has($("operation").value);
  $("origin").textContent = analysisBinding && viewingFile
    ? `使用分析文件 ${path}，不复用上次读取的任务或原始输出。清空文件路径可返回原来源。`
    : analysisBinding?.source_path && !sameLog()
    ? `上次读取 ${analysisBinding.engine} · ${analysisBinding.source_path}。来源已更改，请先重新读取。`
    : analysisBinding
    ? `复用 ${analysisBinding.engine} · ${analysisBinding.task_id || analysisBinding.source_path}${taskOutput} · 科学结论待复核。原读取操作填“保存到”可保存本次结果为 JSON，留空可重新读取。分析文件路径留空可继续查看表格、轨道、光谱或生成场景。`
    : "";
  if (!analysisBinding && revision && path === revision.path) {
    if (pathValue("source") || $("task").value.trim())
      $("origin").textContent = `当前文档仍为 ${path}。新来源尚未绑定，请先读取。`;
    else if (revision.recorded)
      $("origin").textContent = `当前文档 ${path} · 记录来源：${revision.recorded}，未重新核对原始输出。`;
  }
  $("binding").textContent = revision
    ? `读取版本 ${revision.path} · SHA-256 ${revision.hash}${path !== revision.path ? " · 新路径仅允许新建文件" : ""}`
    : "尚未读取文件版本，仅允许新建文件。";
}
function changeProject(){
  commitPlotText();
  generation++;
  if (active) drafts.set(active, {
    values: Object.fromEntries(fields.map(id => [id, $(id).value])), revision, savedText, analysisBinding, taskOutput, logSegment, preset,
  });
  active = $("project").value;
  const draft = drafts.get(active);
  drafts.delete(active);
  analysisBinding = draft?.analysisBinding || null;
  preset = draft?.preset || null;
  $("export-choice").value = preset?.choice || "";
  logSegment = draft?.logSegment || null;
  taskOutput = draft?.taskOutput || "";
  revision = draft?.revision || null;
  savedText = draft?.savedText || "";
  for (const id of fields) $(id).value = draft?.values[id] ?? ({operation:"import", engine:"gaussian"}[id] || "");
  rebindPlotDraft();
  if (!draft) chooseOperation();
  else showHint();
  clearResults();
  $("status").textContent = draft ? "已恢复本项目草稿" : "";
  $("result").textContent = active ? "请选择操作。" : "请选择项目和操作。";
  updateReadLink();
  updateControls();
}
const local = path => typeof path === "string" && path && !/[\r\n]/.test(path) &&
  !/^(?:[\\/]|[a-z]:)/i.test(path) && !path.split(/[\\/]/).includes("..");
// Rebuild only the confirmed, read-only selector. Form edits, exports and
// failed reads must never become actions when the tab is reopened.
function updateReadLink(){
  const url = new URL(location.href);
  url.search = "";
  const params = url.searchParams;
  if (active) params.set("project",active);
  if (analysisBinding) {
    const {task_id,source_path,engine,segment_index} = analysisBinding;
    if (local(task_id) && !source_path) params.set("task",task_id);
    if (!task_id && local(source_path) && /\.(log|out|fchk?|hess)$/i.test(source_path)) {
      params.set("file",source_path);
      params.set("engine",engine);
      if (segment_index != null) params.set("segment_index",segment_index);
    }
  } else if (revision) {
    if (local(revision.path) && /\.json$/i.test(revision.path)) params.set("file",revision.path);
  } else if (active && entry.get("project") === active) {
    for (const key of ["task","file","history","engine","segment_index"]) {
      if (entry.has(key) && local(entry.get(key))) params.set(key,entry.get(key));
    }
  }
  history.replaceState(null,"",url);
  const back = new URL(url);
  for (const key of ["file","history","engine","segment_index"]) back.searchParams.delete(key);
  $("workbench").href = "./" + back.search;
}
$("project").addEventListener("change",changeProject);
$("operation").addEventListener("change",updateControls);
$("document").addEventListener("input",()=>{
  $("plot-editor").hidden = true;
  plotDirty = false;
  updateControls();
});
for (const id of ["path","source","engine","task"]) $(id).addEventListener("input",updateControls);
window.addEventListener("beforeunload",event=>{
  if (plotDirty || $("document").value !== savedText || [...drafts.values()].some(d => d.values.document !== d.savedText)) {
    event.preventDefault();
    event.returnValue = "";
  }
});
function saveRequest(){
  commitPlotText();
  const path = pathValue("path");
  if (!path) throw new Error("请先填写文档路径。");
  selectDataWriter({operation:"save",output_path:path});
  const document = JSON.parse($("document").value);
  if (!document || typeof document !== "object" || Array.isArray(document)) throw new Error("文档应为 JSON 对象。");
  if (revision?.path === path && revision.plot && !isPlot(document))
    throw new Error("科学图版本标识已变更，请核对 schema_version 或另存为新文件。");
  return {operation:"save", path, document, base_sha256:revision?.path === path ? revision.hash : null};
}
function selectDataWriter(body){
  const suffix = /\.([^./\\]+)$/.exec(body.output_path || "")?.[1].toLowerCase();
  const format = suffix === "cub" ? "cube" : suffix;
  const known = ["json","xlsx","xyz","cube","obj","ply"].includes(format);
  if (body.operation === "export_data") {
    if (!body.output_path) throw new Error("请在“保存到”填写导出路径，例如 results.xlsx。");
    if (known) {
      if (body.format !== undefined && body.format !== format)
        throw new Error("附加选项的 format 与保存文件扩展名冲突，请核对。");
      body.format = format;
    } else if (suffix && body.format === undefined) {
      throw new Error("无法识别导出格式，请核对文件扩展名。");
    }
  } else if (known && format !== "json" && [
      "import","from_task","tables","save","field","combine","isosurface","slice","profile","integrate",
      "scene","vibration","trajectory","orbitals","ir","uv_vis","raman","fragment_energies"
    ].includes(body.operation)) {
    throw new Error("此操作只保存 JSON。请先保存为 .json 文件，需要其他格式时再打开该文件并选择“导出科学数据”。");
  }
}
function requestBody(){
  commitPlotText();
  if ($("operation").value === "save") return saveRequest();
  const body = {...JSON.parse($("options").value || "{}"),operation:$("operation").value,
    engine:$("engine").value,parameters:JSON.parse($("parameters").value || "{}")};
  for (const [id,key] of [["source","source_path"],["path","path"],["output","output_path"],["stem","output_stem"]])
    if (pathValue(id)) body[key] = pathValue(id);
  if (body.operation === "import" && sameLog() && body.source_path === analysisBinding.source_path &&
      body.segment_index === undefined && analysisBinding.segment_index !== undefined)
    body.segment_index = analysisBinding.segment_index;
  selectDataWriter(body);
  // The user is saving the result on screen. Importing the same path again
  // could silently save a different calculation after the file was replaced.
  if (analysisBinding && body.output_path && ["import","from_task"].includes(body.operation)) {
    if (body.path || body.document || (body.operation === "import") !== !!analysisBinding.source_path ||
        body.segment_index !== analysisBinding.segment_index ||
        (body.task_id !== undefined && body.task_id !== analysisBinding.task_id) ||
        (body.format !== undefined && body.format !== "json"))
      throw new Error("来源或选项已切换，请先留空“保存到”重新读取。");
    delete body.task_id;
    delete body.segment_index;
    body.operation = "export_data";
    body.format = "json";
  }
  if (body.operation === "from_task") {
    const id = $("task").value.trim();
    if (id && body.task_id && body.task_id !== id) throw new Error("任务来源冲突。");
    body.task_id = id || body.task_id;
    if (!body.task_id) throw new Error("请选择已分析任务。");
    delete body.engine; // Read the engine from the selected authority record.
  }
  if (molecularViews.has(body.operation) && !analysisBinding && !body.document &&
      (body.source_path || $("task").value.trim()) && (!body.path || body.path === revision?.path))
    throw new Error("新来源尚未绑定，请先读取；继续使用已读文件请清空原始结果路径和任务。");
  if (documentViews.has(body.operation) && revision && revision.path === body.path && !body.document) {
    if ($("document").value !== savedText) throw new Error("文档已编辑，请先保存要使用的版本。");
    body.document_binding = {project_id:active, path:revision.path, sha256:revision.hash};
  }
  if (molecularViews.has(body.operation) && analysisBinding && !body.path) {
    if ($("document").value !== savedText) throw new Error("文档已编辑，请另存后按路径读取。");
    if (body.engine !== analysisBinding.engine ||
        (analysisBinding.task_id && analysisBinding.task_id !== $("task").value.trim()) ||
        (analysisBinding.source_path && analysisBinding.source_path !== body.source_path))
      throw new Error("来源已切换，请先重新读取。");
    if (body.segment_index !== undefined && body.segment_index !== analysisBinding.segment_index)
      throw new Error("来源段号已切换，请先重新读取。");
    delete body.segment_index;
    delete body.source_path;
    body.analysis_binding = analysisBinding;
  }
  if (["field","profile","slice","integrate","isosurface","combine"].includes(body.operation))
    body.field_path = body.source_path;
  if (body.operation === "restore") {
    if (!body.path || !body.revision_id) throw new Error("请选择文件并在附加选项中填写历史版本 revision_id。");
    if (body.base_sha256 === undefined && revision?.path === body.path) body.base_sha256 = revision.hash;
    if (!body.base_sha256) throw new Error("请先读取当前文件，再恢复历史版本。");
  }
  return body;
}
async function readWrittenDocument(project, path, receipt, epoch, imported=false) {
  // Read the exact version once. Another writer may have replaced it after
  // the receipt; don't bind their bytes or replay our own save/restore.
  if (imported) $("output").value = "";
  else revision = null;
  try {
    const expected = imported ? receipt.sha256 : receipt.hash;
    if (!expected || (imported && path !== receipt.path)) throw new Error("invalid_file_receipt");
    const response = await fetch(`/api/projects/${encodeURIComponent(project)}/analysis`, {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({operation:"load", path})
    });
    const data = await response.json();
    if (active !== project || epoch !== generation) return;
    if (!response.ok || data.sha256 !== expected ||
        (imported && receipt.analysis_id && receipt.analysis_id !== data.document?.analysis_id) ||
        !data.document || typeof data.document !== "object" || Array.isArray(data.document)) {
      throw new Error("written_version_unconfirmed");
    }
    savedText = $("document").value = JSON.stringify(data.document,null,2);
    revision = fileVersion(path,data.sha256,data.document);
    $("path").value = path;
    $("source").value = $("task").value = "";
    if (["orca","gaussian"].includes(data.document.engine)) $("engine").value = data.document.engine;
    if (imported) {
      $("operation").value = "load";
      chooseOperation();
    }
    bindPlotText(data.document);
    updateReadLink();
    $("status").textContent = imported ? `已保存并读取 ${path}，后续分析使用此版本。` : "历史版本已恢复，编辑内容已同步";
  } catch {
    if (active === project && epoch === generation) {
      $("status").textContent = imported
        ? `已保存 ${path}，但未核实文件版本。未切换文档，请读取该文件核对，勿重复保存。`
        : "已执行恢复，但未核实当前文件版本。编辑内容已保留，请重新读取，勿重复恢复。";
    }
  }
}
function conflictingEngine(engine,error){
  if (engine === "orca" && error === "orca_log_contains_gaussian_output") return "gaussian";
  if (engine === "gaussian" && error === "gaussian_log_contains_orca_output") return "orca";
}
async function execute(body,automaticLog=false){
  if (pending || !active) return;
  if (["load","import","from_task","restore"].includes(body.operation) && $("document").value !== savedText
      && !window.confirm("读取新文档可能覆盖未保存的编辑。继续读取？")) return;
  const project = active, epoch = generation;
  pending=true;
  updateControls();
  clearResults();
  $("status").textContent="处理中…";
  try{
    // Validate edits with the same plot model used for export, before writing.
    // A rejected save must never fall back to the generic JSON writer.
    const plotSave = body.operation === "save" && isPlot(body.document);
    const send = () => fetch(`/api/projects/${encodeURIComponent(project)}/${plotSave ? "plots" : "analysis"}`,{
      method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    let response=await send(), result=await response.json();
    if (active !== project || epoch !== generation) return;
    if (body.operation === "import") {
      const alternate = response.status === 400 && conflictingEngine(body.engine,result.error);
      // Only the file shortcut guesses a reader. Never retry a save, a user
      // selection, an unrecognized file or a generic parser failure.
      if (automaticLog && !body.output_path && alternate) {
        body = {...body,engine:alternate};
        response=await send(); result=await response.json();
        if (active !== project || epoch !== generation) return;
      }
      const conflict = conflictingEngine(body.engine,result.error);
      if (!response.ok && conflict) {
        $("status").textContent = "操作未完成";
        $("result").textContent = automaticLog
          ? "文件包含冲突的计算引擎标记，请核对并分别读取原始输出。"
          : "文件中检测到 " + (conflict === "orca" ? "ORCA" : "Gaussian") + " 输出，与所选引擎不符。请核对原始文件或切换引擎。";
        return;
      }
      const data = result.document?.data;
      if (automaticLog && response.ok && data && Object.keys(data).every(k => ["metadata","printed_electronic"].includes(k))) {
        $("status").textContent = "未识别完整计算数据";
        $("result").textContent = "未提取到常规科学量。请核对文件及计算引擎；仅有打印摘要时，可手动选择引擎读取。";
        return;
      }
    }
    const directImport = body.output_path && ["import","from_task"].includes(body.operation);
    if (response.status === 409 && body.operation === "export_data" && result.error === "file_revision_conflict") {
      $("status").textContent = "导出文件已存在或版本已变化，未覆盖。请修改“保存到”后再执行。";
      $("result").textContent = JSON.stringify(result,null,2);
      return;
    }
    if (response.status === 409 && (directImport || ["save", "restore"].includes(body.operation))) {
      $("status").textContent = "文件版本冲突，已保留草稿。可另存到新路径，或核对磁盘版本后重新读取。";
      $("result").textContent = JSON.stringify(result,null,2);
      return;
    }
    if (plotSave && response.status === 400) {
      $("status").textContent = String(result.error).includes("plot_overlay_requires_matching_units_or_explicit_data_conversion")
        ? "曲线与坐标轴单位不一致，未保存。修改轴标签不会换算数据，请核对数值和单位。"
        : "科学图校验未通过，未保存。请核对下方提示，草稿已保留。";
      $("result").textContent = JSON.stringify(result,null,2);
      return;
    }
    if (!response.ok && body.document_binding && result.error === "analysis_document_changed_reopen") {
      $("status").textContent = "磁盘文档已变化，未使用新版本。";
      $("result").textContent = "已保留原文档。请选择“读取共享文档”核对最新版本后再操作。";
      return;
    }
    if (!response.ok && body.analysis_binding && result.error === "analysis_source_changed_reopen") {
      $("status").textContent = body.output_path ? "来源已变化，未保存。" : "来源已变化。";
      $("result").textContent = "请留空“保存到”，重新导入原始结果或读取任务后再操作。";
      return;
    }
    if (!response.ok && body.operation === "from_task") {
      $("status").textContent = "未取得可复用的完整分子数据。可回工作台查看已有结果，或选择本地输出文件导入。";
      $("result").textContent = JSON.stringify(result,null,2);
      return;
    }
    if(!response.ok || result.status==="blocked") throw new Error(JSON.stringify(result));
    $("result").textContent=JSON.stringify(result,null,2);
    if (["restore","save","load","import","from_task"].includes(body.operation)) analysisBinding = null;
    if (body.operation === "restore" && result.status === "restored") {
      await readWrittenDocument(project, body.path, result, epoch);
      return;
    }
    if (directImport && result.status === "saved") {
      await readWrittenDocument(project, body.output_path, result, epoch, true);
      return;
    }
    const loaded = body.operation === "from_task" ? result.result : result.document;
    if (loaded) {
      if (result.analysis_binding) {
        const binding = result.analysis_binding;
        if (binding.project_id !== project || binding.analysis_id !== loaded.analysis_id || binding.engine !== loaded.engine ||
            binding.task_id !== body.task_id || binding.segment_index !== body.segment_index ||
            binding.source_path !== (body.operation === "import" ? body.source_path : undefined))
          throw new Error("来源与当前项目不一致。");
        analysisBinding = binding;
        noteExportShape(binding, loaded);
        taskOutput = recordedOutput(loaded.source,binding.task_id);
        logSegment = binding.source_path ? segmentScope(loaded.source) : null;
        $("task").value = binding.task_id || "";
        $("path").value = "";
        $("source").value = binding.source_path || "";
      }
      if (["orca","gaussian"].includes(loaded.engine)) $("engine").value = loaded.engine;
      savedText = $("document").value = JSON.stringify(loaded,null,2);
      bindPlotText(loaded);
      revision = result.sha256 && body.path ? fileVersion(body.path,result.sha256,loaded) : null;
      if (revision && body.operation === "load") {
        $("source").value = $("task").value = "";
        updateReadLink();
      } else if (result.analysis_binding) updateReadLink();
    } else if (result.sha256 && body.operation==="save") {
      revision = fileVersion(body.path,result.sha256,body.document);
      $("source").value = $("task").value = "";
      savedText = $("document").value;
      bindPlotText(body.document);
      updateReadLink();
    }
    const artifacts=result.artifacts || result.result?.artifacts || (result.result?.path ? [result.result] : []);
    for(const artifact of artifacts){
      const url=`/api/projects/${encodeURIComponent(project)}/contents/${artifact.path.split("/").map(encodeURIComponent).join("/")}?download=1`;
      const link=document.createElement("a");link.href=url;link.textContent=artifact.path;link.download="";$("artifacts").append(link);
      if(/\.(png|gif)$/i.test(artifact.path)){const img=document.createElement("img");img.src=url;img.alt=artifact.path;$("artifacts").append(img);}
    }
    if (body.operation === "revisions" && revision?.plot && revision.path === body.path && result.revisions?.length)
      showPlotHistory(project,body.path,result.revisions);
    const plot = result.plot || result.result?.plot;
    const savedSpectrum = spectra.has(body.operation) && ["ok","saved"].includes(result.status) &&
      plot?.status === "saved" && plot.path === body.plot_path;
    const file = savedSpectrum ? plot.path : result.status === "saved" &&
      ["field","combine","isosurface"].includes(body.operation) && result.path;
    if (local(file) && /\.json$/i.test(file)) {
      const link = document.createElement("a");
      link.href = "?" + new URLSearchParams({project, file});
      link.target = "_blank";
      link.rel = "noopener";
      link.textContent = (savedSpectrum ? "打开光谱图文件（当前版本）：" : "打开已保存文件：") + file;
      $("artifacts").append(link);
    }
    const snapshot = body.operation === "load";
    const reading = plot?.status === "blocked" ? "" : scientificReading(body,result);
    const energies = snapshot ? result.document : body.operation === "fragment_energies" ? result.result : null;
    if (plotSave && result.sha256) {
      $("status").textContent = "科学图已保存，未重新计算或换算数据。";
    } else if (reading) {
      $("status").textContent = reading;
    } else if (result.status === "ok" && energies?.quantity === "electronic_energy" &&
        Number.isFinite(energies.interaction_raw?.hartree) && Array.isArray(energies.components?.fragments) &&
        energies.components.fragments.length >= 2 && energies.components.fragments.every(f=>typeof f?.label === "string")) {
      showEnergies(energies, snapshot);
      $("status").textContent = snapshot ? "已读取历史电子能，未重新计算" : "已计算电子能，参考态待复核";
    } else if (body.operation === "fragment_energies" && result.status === "saved") {
      $("status").textContent = "电子能已保存，可用“读取共享文档”复查结果。";
    } else if (plot?.status === "blocked") {
      $("status").textContent = plot.reason === "profile_outside_field"
        ? "剖面采样点均在场数据范围外，未生成图形。请核对起点、终点和坐标单位。"
        : "未生成图形，请查看结果中的原因。";
    } else if (result.result?.status === "blocked" || result.status === "failed" || result.result?.status === "failed") {
      $("status").textContent = "操作未完成，请查看结果中的原因。";
    } else if (result.status === "partial" || result.result?.status === "partial") {
      $("status").textContent = "部分完成，请核对缺失项。";
    } else if (result.status === "saved" && (spectra.has(body.operation) || body.operation === "orbitals")) {
      $("status").textContent = "已保存文件，请读取 JSON 核对可用数据。";
    } else {
      $("status").textContent = "已完成";
    }
  }catch(error){
    if (active === project && epoch === generation) {
      $("status").textContent="操作未完成，编辑内容已保留";
      $("result").textContent=String(error);
    }
  }finally{pending=false;updateControls();}
}
function submit(build,automaticLog=false){
  try{void execute(build(),automaticLog);}
  catch(error){clearResults();$("status").textContent="操作未完成";$("result").textContent=String(error);}
}
$("segment-picker").addEventListener("submit",async event=>{
  event.preventDefault();
  try {
    const body = segmentRequest(), previous = analysisBinding, epoch = generation;
    const options = JSON.parse($("options").value || "{}");
    await execute(body);
    if (epoch === generation && previous === analysisBinding) updateControls();
    if (epoch === generation && previous !== analysisBinding && sameLog() && analysisBinding.segment_index === body.segment_index &&
        options?.segment_index !== undefined && options.segment_index !== body.segment_index)
      $("options").value = JSON.stringify({...options,segment_index:body.segment_index},null,2);
  } catch (error) { $("status").textContent=String(error); }
});
$("analysis-form").addEventListener("submit",event=>{event.preventDefault();submit(requestBody);});
$("save").addEventListener("click",()=>submit(saveRequest));
updateControls();
void fetch("/api/projects?view=mounts").then(r=>r.json()).then(catalog=>{
  for(const project of catalog.projects || []) {
    const option = new Option(`${project.name} · ${project.root}`,project.id);
    option.disabled = project.availability === "unavailable";
    $("project").add(option);
  }
  const selected=new URLSearchParams(location.search).get("project");
  if (selected && !catalog.projects.some(p=>p.id===selected && p.availability!=="unavailable")) {
    $("status").textContent="指定项目不可用，请核实目录。";
    return;
  }
  $("project").value=selected || "";
  changeProject();
  if (!active) return;
  const task = entry.get("task"), file = entry.get("file");
  if (task && file) { $("status").textContent = "任务与文件不可同时作为来源，请重新选择。"; return; }
  if (task) {
    $("task").value = task;
    $("operation").value = "from_task"; chooseOperation();
    if (entry.get("history")) {
      $("status").textContent = "历史或待核对结果，未自动切换到当前任务记录。执行将读取当前已分析记录。";
      return;
    }
    submit(requestBody);
  } else if (file) {
    // Single-line inputs strip newlines, potentially selecting a different file.
    if (/[\r\n]/.test(file)) { $("status").textContent = "文件名含换行，无法在此安全读取。"; return; }
    let segment;
    const engine = entry.get("engine");
    const explicit = engine === "gaussian" || engine === "orca";
    if (/\.json$/i.test(file)) {
      $("operation").value = "load"; $("path").value = file;
    } else if (/\.cub(?:e)?$/i.test(file)) {
      $("operation").value = "field"; $("source").value = file;
    } else if (/\.(log|out|fchk?|hess)$/i.test(file)) {
      $("operation").value = "import"; $("source").value = file;
      if (entry.has("segment_index")) {
        const index = entry.get("segment_index");
        if (!/^\d+$/.test(index) || !Number.isSafeInteger(Number(index))) {
          $("status").textContent = "日志段号无效，请核对来源。";
          return;
        }
        segment = Number(index);
      }
      $("engine").value = explicit ? engine : /\.(out|hess)$/i.test(file) ? "orca" : "gaussian";
    } else { $("status").textContent = "请选择已保存的分析文档、计算输出或 CUBE 文件。"; return; }
    chooseOperation(); submit(() => segment === undefined ? requestBody() : {...requestBody(),segment_index:segment},!explicit && /\.(log|out)$/i.test(file));
  }
}).catch(error=>{$("status").textContent="无法读取项目："+String(error);});
