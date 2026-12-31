/* Task ownership is display scope, not evidence of scientific comparability. */
const WorkbenchTaskScope = (() => {
  function projectMatches(projectId, workspaceId) {
    if (!/^project\.[a-f0-9]{24}$/.test(projectId)) return true;
    if (/^project\.[a-f0-9]{24}$/.test(workspaceId)) return projectId === workspaceId;
    return !/^workspace\.[a-f0-9]{20}$/.test(workspaceId) || workspaceId.slice(10) === projectId.slice(8, 28);
  }

  function conflictingSnapshot(figure) {
    const ref = figure.source_ref?.ref_id;
    if (["md_timeseries", "rdf", "sampling_diagnostics"].includes(figure.figure_type)
        && figure.task_ids?.some(id => /^(md|gromacs):/.test(id))) {
      if (figure.task_ids.length !== 1 || !/^sha256:[a-f0-9]{64}$/.test(ref || "")) return true;
      if (Object.keys(figure.output_identity || {}).length) {
        const sources = outputSources(figure).filter(file => /\.xvg$/i.test(file.name));
        if (sources.length !== 1 || "sha256:" + sources[0].sha256 !== ref) return true;
      }
      const drift = item => (item.task_ids?.length &&
        (item.task_ids.length !== 1 || item.task_ids[0] !== figure.task_ids[0])) ||
        (figure.calculation_id && item.calculation_id && item.calculation_id !== figure.calculation_id);
      return figure.series?.some(series => drift(series) || series.points?.some(point =>
        drift(point) || point.source_ref?.ref_id !== ref));
    }
    if (figure.task_ids?.length !== 1 || typeof figure.task_ids[0] !== "string" ||
        !figure.task_ids[0].startsWith("vasp:") || typeof ref !== "string" || !ref.startsWith("sha256:")) return false;
    if (Object.keys(figure.output_identity || {}).length && !outputSources(figure).some(file => "sha256:" + file.sha256 === ref)) return true;
    return figure.series?.some(series => series.points?.some(point => {
      const source = point.source_ref?.ref_id;
      return source?.startsWith("sha256:") && source !== ref;
    }));
  }

  function outputSources(item) {
    const raw = item?.output_identity;
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return [];
    return Object.entries(raw).slice(0, 32).flatMap(([name, file]) =>
      /^[A-Za-z0-9_.-]{1,128}$/.test(name) && ![".", ".."].includes(name) && /^[a-f0-9]{64}$/i.test(file?.sha256 || "")
        ? [{ name, sha256: file.sha256.toLowerCase(), bytes: Number.isSafeInteger(file.bytes) && file.bytes >= 0 ? file.bytes : null }]
        : []);
  }

  function owners(item, inherited = []) {
    const explicit = Array.isArray(item?.task_ids) ? item.task_ids.filter(id => typeof id === "string" && id) : [];
    return explicit.length ? explicit : inherited;
  }

  function filterPoints(points, taskId, inherited = []) {
    const visible = [];
    let gap = false;
    for (const point of points || []) {
      if (!owners(point, inherited).includes(taskId)) {
        gap = visible.length > 0;
        continue;
      }
      visible.push(gap ? { ...point, break_before: true } : point);
      gap = false;
    }
    return visible;
  }

  function filterSeries(series, taskId, inherited = []) {
    return (series || []).flatMap(item => {
      const bound = owners(item, inherited);
      const points = filterPoints(item.points, taskId, bound);
      return points.length || (!item.points?.length && bound.includes(taskId)) ? [{ ...item, points }] : [];
    });
  }

  function selectProjection(projection, taskId) {
    if (!taskId) return projection;
    const energy_path = filterPoints(projection.energy_path, taskId);
    const energy_series = filterSeries(projection.energy_series, taskId);
    const figures = (projection.figures || []).flatMap(item => {
      if (conflictingSnapshot(item)) return owners(item).includes(taskId) ? [item] : [];
      const series = filterSeries(item.series, taskId, owners(item));
      const diagnostic = !item.series?.length && item.data_note && owners(item).includes(taskId);
      return series.length || diagnostic ? [{ ...item, series }] : [];
    });
    const raw_results = (projection.raw_results || []).filter(item => owners(item).includes(taskId));
    // Old snapshots may have only a reference. It cannot override an
    // explicit owner, or link a different calculation into the selected task.
    const referenced = new Map();
    function remember(item, inherited) {
      const id = item.structure_ref?.ref_id;
      if (!id) return;
      if (!referenced.has(id)) referenced.set(id, new Set());
      referenced.get(id).add(item.calculation_id || inherited?.calculation_id || null);
    }
    for (const row of [...energy_path, ...raw_results]) remember(row);
    for (const series of energy_series) for (const point of series.points) remember(point, series);
    const structures = (projection.structures || []).filter(item => {
      const bound = owners(item);
      if (bound.length) return bound.includes(taskId);
      const calculations = referenced.get(item.structure_id);
      return calculations && (!item.calculation_id || calculations.has(null) || calculations.has(item.calculation_id));
    });
    // Unbound legacy notices remain available in the all-task view only.
    const noticesApply = (projection.notice_task_ids || []).includes(taskId);
    return { ...projection, energy_path, energy_series, figures, raw_results, structures,
      blockers: noticesApply ? projection.blockers : [],
      warnings: noticesApply ? projection.warnings : [],
      next_actions: noticesApply ? projection.next_actions : [],
    };
  }

  function resultNote(task, mode = "current", figures = []) {
    const notes = [...(task.result_history || []), ...(task.stages || []).map(stage => stage.result_note)].filter(Boolean)
      .sort((a, b) => (b.recorded_at || "").localeCompare(a.recorded_at || ""));
    const legacy = !Object.hasOwn(task, "current_calculation_id");
    const matches = note => task.current_calculation_id
      ? note.calculation_id === task.current_calculation_id
      : Boolean(legacy && task.current_run_id && note.source_id === task.current_run_id);
    const historical = note => task.current_calculation_id
      ? Boolean(note.calculation_id && note.calculation_id !== task.current_calculation_id)
      : Boolean(legacy && task.current_run_id && note.source_id !== task.current_run_id);
    const note = notes.find(mode === "history" ? historical : matches) || (mode === "history" ? null : notes[0]) || null;
    const invalid = note && figures.some(f => f.figure_type === "md_timeseries" &&
      f.task_ids?.includes(task.task_id) && f.data_status === "unavailable" &&
      !/:(residual|log-log)(\.history\.|$)/.test(f.figure_id) &&
      (f.analysis_id ? f.analysis_id === note.source_id :
        !note.source_id?.startsWith("analysis.") && (f.calculation_id || null) === (note.calculation_id || null)));
    const visible = invalid ? {...note, state:"needs_review", summary:"图源未核实",
      findings:["本次 XVG 记录未核实。请核对原文件和分析版本后重新读取。"]} : note;
    return { note:visible, bound: Boolean(note && matches(note)), historical: Boolean(note && historical(note)) };
  }

  function currentness(item, projection, inherited = {}, tasksById) {
    const bound = owners(item, owners(inherited));
    const calculation = item.calculation_id || inherited.calculation_id;
    if (!calculation || !bound.length) return "unknown";
    const tasks = bound.map(id => tasksById ? tasksById.get(id) : (projection.tasks || []).find(task => task.task_id === id));
    if (tasks.some(task => !task?.current_calculation_id)) return "unknown";
    const matches = tasks.map(task => task.current_calculation_id === calculation);
    if (matches.every(Boolean)) return "current";
    return matches.every(value => !value) ? "historical" : "unknown";
  }

  function versionLabel(version) {
    return ({ current: "当前计算", historical: "历史结果", unknown: "来源待核查" })[version] || "来源待核查";
  }

  function distinctFigures(figures) {
    const unique = new Map();
    for (const figure of figures || []) {
      const key = figure.figure_id || figure;
      const prior = unique.get(key);
      if (!prior) unique.set(key, figure);
      else if (JSON.stringify(prior) !== JSON.stringify(figure)) {
        unique.set(key, {...prior, series: [], source_ref: null, output_identity: {}, analysis_id: null,
          data_status: "unavailable", data_note: "同一图表的重复记录来源不一致，请重新解析。"});
      }
    }
    return [...unique.values()];
  }

  function selectResultVersion(projection, mode = "current") {
    const tasks = new Map((projection.tasks || []).map(task => [task.task_id, task]));
    const allowed = version => mode === "history" ? version === "historical" : version !== "historical";
    const annotate = (item, inherited = {}) => ({ ...item, result_version: currentness(item, projection, inherited, tasks) });
    const rows = (items, status = false) => (items || []).map(item => annotate(item)).filter(item =>
      status && ["operation_status", "scheduler_job_status", "warning", "blocker"].includes(item.type) ? mode !== "history" : allowed(item.result_version));
    const structures = rows(projection.structures);
    const byId = new Map();
    for (const item of structures) {
      if (item.structure_id) byId.set(item.structure_id, byId.has(item.structure_id) ? null : item);
    }
    // Validate both chart and table navigation, including in the all-task
    // and historical views. Leave the data point itself visible.
    function matches(row, id, inherited) {
      const target = byId.get(id);
      if (!target) return false;
      const calculation = row.calculation_id || inherited?.calculation_id;
      if (calculation && target.calculation_id && calculation !== target.calculation_id) return false;
      const from = owners(row, owners(inherited)), to = owners(target);
      return !from.length || !to.length || from.some(task => to.includes(task));
    }
    function checked(row, inherited) {
      return row.structure_ref && !matches(row, row.structure_ref.ref_id, inherited)
        ? { ...row, structure_ref: null } : row;
    }
    // Keep holes and split versions into separate traces; filtering alone would join across a missing state.
    function seriesVersions(series, inherited = {}) {
      const parent = { ...inherited, ...series, task_ids: owners(series, owners(inherited)), calculation_id: series.calculation_id || inherited.calculation_id };
      const points = (series.points || []).map(point => annotate(point, parent));
      const key = point => point.result_version === "historical" ? `historical:${point.calculation_id || parent.calculation_id}` : point.result_version;
      const keys = [...new Set(points.filter(point => allowed(point.result_version)).map(key))];
      return keys.map(group => {
        const accepted = points.filter(point => key(point) === group);
        const selected = new Map(accepted.map(point => [point.order ?? point.point_id, point]));
        const seen = new Set();
        const masked = points.flatMap(point => {
          const id = point.order ?? point.point_id;
          if (seen.has(id)) return [];
          seen.add(id);
          return [selected.get(id) || {
            point_id: point.point_id, x: point.x, order: point.order, y: null,
            energy: null, relative_energy: null, status: "pending", structure_ref: null,
          }];
        });
        return { ...series, series_id: `${series.series_id}:${group}`, label: `${series.label} · ${versionLabel(accepted[0].result_version)}${group.startsWith("historical:") ? ` ${group.slice(-8)}` : ""}`, points: masked };
      });
    }
    const energy_path = rows(projection.energy_path).map(row => checked(row));
    const energy_series = (projection.energy_series?.length ? projection.energy_series : [{ series_id: "default", label: "反应路径", points: projection.energy_path || [] }]).flatMap(series => seriesVersions(series));
    const byCalculation = new Map();
    for (const series of energy_series) {
      series.points = series.points.map(point => checked(point, series));
      for (const point of series.points) {
        const source = point.calculation_ref?.ref_id, id = point.structure_ref?.ref_id;
        if (!source || !id) continue;
        if (!byCalculation.has(source)) byCalculation.set(source, id);
        else if (byCalculation.get(source) !== id) byCalculation.set(source, null);
      }
    }
    const figures = distinctFigures(projection.figures).flatMap(figure => {
      if (figure.data_status === "unavailable" || conflictingSnapshot(figure)) {
        const version = currentness(figure, projection, {}, tasks);
        return allowed(version) ? [{
          ...figure, series: [], data_status: "unavailable", version_note: versionLabel(version),
          source_ref: figure.data_status === "unavailable" ? figure.source_ref : null,
          data_note: figure.data_status === "unavailable" ? figure.data_note : "缓存来源不一致，请重新解析。",
        }] : [];
      }
      if (!figure.series?.length && figure.data_note) {
        const version = currentness(figure, projection, {}, tasks);
        return allowed(version) ? [{ ...figure, series: [], version_note: versionLabel(version) }] : [];
      }
      const series = (figure.series || []).flatMap(item => seriesVersions(item, figure));
      const versions = [...new Set(series.flatMap(item => item.points.filter(point => point.y != null).map(point => point.result_version)))];
      return series.length ? [{ ...figure, series, version_note: versions.map(versionLabel).join("；") || versionLabel(currentness(figure, projection)) }] : [];
    });
    const raw_results = rows(projection.raw_results, true).map(item => {
      if (item.type !== "diffusion_coefficient" || item.value == null) return item;
      const [number, unit, extra] = String(item.value).trim().replace("^2","²").split(/\s+/);
      if (!Number.isFinite(Number(number)) || Number(number) < 0 || extra ||
          !/^(cm²\/s|m²\/s|nm²\/ps|nm²\/ns|Å²\/ps|Å²\/fs)$/.test(unit)) {
        return { ...item, label: `${item.label} · 数值或单位未核实`, value:null, status:"pending" };
      }
      return String(item.label).includes("候选") ? item : {...item, label:`${item.label} · 候选值`};
    });
    const linked = raw_results.map(row => {
      if (row.structure_ref) return checked(row);
      const id = byCalculation.get(row.source);
      return id && matches(row, id) ? { ...row, structure_ref: {ref_id:id, ref_type:"structure"} } : row;
    });
    return { ...projection, energy_path, energy_series, figures, raw_results: linked, structures };
  }

  function resultRows(projection) {
    return (projection.raw_results || []).filter(item => !["warning", "blocker"].includes(item.type));
  }

  function structureSelection(structures, selectedId, followLatest = true) {
    const selected = structures.find(item => item.structure_id === selectedId);
    if (selected && !followLatest) return selectedId;
    const bound = owners(selected);
    const candidates = bound.length ? structures.filter(item => owners(item).some(id => bound.includes(id))) : structures;
    // Snapshots arrive in capture order. Prefer output geometry over an input model.
    const observed = candidates.filter(item => item.geometry_role === "observed");
    return (observed.at(-1) || candidates.at(-1))?.structure_id || null;
  }

  function structureChoices(structures) {
    const group = item => JSON.stringify([owners(item).slice().sort(), item.calculation_id || "", item.geometry_role || ""]);
    const groups = new Map();
    for (const item of structures) {
      const key = group(item);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(item.structure_id);
    }
    return structures.map(item => {
      const snapshots = groups.get(group(item));
      const index = snapshots.indexOf(item.structure_id);
      const snapshot = item.geometry_role === "observed" ? ` · 观察 ${index + 1}${index === snapshots.length - 1 ? " · 最新" : ""}` : "";
      return { ...item, choice_label: `${item.label}${snapshot} · ${versionLabel(item.result_version)}` };
    });
  }

  function unavailableProjection(previous, fallback) {
    const canRetain = previous && ["live", "stale"].includes(previous.projection_state);
    return canRetain ? { ...previous, stale: true, stale_reason: "暂时无法读取最新数据；保留上次结果，请核对更新时间。" } : fallback;
  }

  function unassignedCount(projection) {
    let count = [...(projection.raw_results || []), ...(projection.structures || []), ...(projection.energy_path || [])]
      .filter(item => !owners(item).length).length;
    for (const figure of [...(projection.figures || []), { series: projection.energy_series || [] }]) {
      for (const series of figure.series || []) {
        count += (series.points || []).filter(point => !owners(point, owners(series, owners(figure))).length).length;
      }
    }
    return count;
  }

  function reconcileSelection(previous, projection) {
    // The parent workbench passes a project task ID. The projection normally
    // qualifies it with the engine. Keep an unresolved request scoped, then
    // pin the exact qualified ID once it arrives, including across reconnects.
    if (previous.requestedTask) {
      const requested = previous.requestedTask;
      const ids = (projection.tasks || []).map(task => task.task_id);
      const matches = ids.filter(id => id.includes(":") && id.slice(id.indexOf(":") + 1) === requested);
      const selectedTask = !ids.includes(requested) && matches.length === 1 ? matches[0] : requested;
      if (selectedTask !== previous.selectedTask || !ids.includes(selectedTask)
          || previous.projection?.workspace_id !== projection.workspace_id) {
        return { requestedTask: selectedTask, selectedTask, selectedStructure: null, structureFollowLatest: true, expandedTasks: new Set() };
      }
    }
    if (previous.projection?.workspace_id !== projection.workspace_id) {
      return { selectedTask: null, selectedStructure: null, structureFollowLatest: true, expandedTasks: new Set() };
    }
    const ids = new Set((projection.tasks || []).map(task => task.task_id));
    const selectedTask = ids.has(previous.selectedTask) ? previous.selectedTask : null;
    const visible = selectProjection(projection, selectedTask);
    const selectedStructure = visible.structures?.some(item => item.structure_id === previous.selectedStructure) ? previous.selectedStructure : null;
    return {
      selectedTask,
      expandedTasks: new Set([...(previous.expandedTasks || [])].filter(id => ids.has(id))),
      selectedStructure,
      structureFollowLatest: selectedStructure ? previous.structureFollowLatest !== false : true,
    };
  }

  return { projectMatches, outputSources, selectProjection, selectResultVersion, currentness, versionLabel, reconcileSelection, unassignedCount, resultNote, resultRows, structureSelection, structureChoices, unavailableProjection };
})();

if (typeof module !== "undefined" && module.exports) module.exports = WorkbenchTaskScope;
