import { errorText, HubTask, Project, requestJson, TaskOverview } from "./api";
import { analysisAlert, exitEvidence, jobGroup, formatDuration, formatEndpointReview, formatLocalTime, formatResource, formatSource, formatStatus, formatText, progressReading, rawValue, snapshotOnly, taskEngine } from "./task-presentation";

const batchSize = 24;
type Filter = "all" | "running" | "pending" | "failed" | "collect" | "analyze" | "unconverged" | "attention";
const filterLabels: [Filter, string][] = [["all", "全部任务"], ["running", "记录为运行中"], ["pending", "记录为排队 / 待运行"], ["failed", "记录为失败"], ["collect", "待回收"], ["analyze", "待分析"], ["unconverged", "记录未收敛"], ["attention", "需处理"]];
// A completed allocation alone says nothing about a transfer or an analysis.
function resultStep(task: HubTask): string {
  switch (task.result_step) {
    case "collect": return "待回收";
    case "collect_missing": return "待回收 · 待补齐";
    case "analyze": return "已回收 · 待分析";
    case "collecting": return "回收中";
    case "analyzing": return "分析中";
    case "review_collection": return "回收待核对";
    default: return "";
  }
}
const missing = formatText;
const taskId = (task: HubTask) => task.task_id || task.id || task.logical_task_id;
const taskKey = (task: HubTask) => JSON.stringify([task.project_id, task.project_root, taskId(task)]);
function observation(task: HubTask): Record<string, any> { return task.scheduler || task.scheduler_observation || task.observation || {}; }
function hasSchedulerEvidence(task: HubTask): boolean {
  if (task.backend === "local") return false;
  const record = observation(task), known = (value: unknown) => value !== undefined && value !== null && value !== "" && value !== "Not provided";
  return (Array.isArray(task.job_ids) && task.job_ids.length > 0) || known(task.job_id) || known(record.job_id) || known(record.observed_at || record.updated_at || task.observed_at)
    || known(record.state || record.scheduler_state);
}
function submissionLabel(task: HubTask, group: ReturnType<typeof jobGroup>): string {
  if (exitEvidence(task)) return "退出待核对";
  if (task.accounting_stage) return "";
  if (!group && task.backend !== "local" && observation(task).query_status === "unverified") return "记录身份待核对";
  if (task.submission_uncertain) return "提交待核对";
  if (snapshotOnly(task) || task.backend === "local" && (task.local_run_id || task.local_process_status)) return "";
  if (!hasSchedulerEvidence(task))
    return ["prepared", "preparing", "draft", "checked"].includes(task.stage || task.phase || task.status) ? "尚未提交" : "";
  const record = observation(task);
  const state = record.state || record.scheduler_state || task.scheduler_state;
  const unknown = group ? group.uncertain : !state || state === "Not provided" || String(state).toLowerCase() === "unknown";
  return unknown ? "调度状态未知" : "";
}

export function categories(task: HubTask): Filter[] {
  const record = observation(task), schedulerState = record.state || record.scheduler_state;
  const state = String(task.accounting_stage || (task.backend === "local" ? task.local_process_status || task.stage || task.status :
    schedulerState && schedulerState !== "Not provided" ? schedulerState : task.status || task.stage || task.phase || "")).split("+")[0].toLowerCase();
  const group = jobGroup(task);
  const label = submissionLabel(task, group);
  // An observed scheduler row is still useful for lookup. It is not a
  // confirmed failure, pending or running state of the selected task.
  const states = group ? group.members.map(item => item.state.toLowerCase()) : label === "记录身份待核对" || label === "退出待核对" ? [] : [state];
  const result: Filter[] = [];
  if (states.some(state => ["running", "completing", "r", "cg"].includes(state))) result.push("running");
  if (states.some(state => ["pending", "queued", "submitted", "prepared", "preparing", "pd", "configuring"].includes(state))) result.push("pending");
  if (group ? group.failures.length : states.some(value => ["failed", "failure", "timeout", "out_of_memory", "node_fail", "boot_fail", "cancelled", "f", "to", "oom", "nf"].includes(value))) result.push("failed");
  if (task.result_step === "collect" || task.result_step === "collect_missing") result.push("collect");
  if (task.result_step === "analyze") result.push("analyze");
  if (task.review?.findings?.includes("not_converged")) result.push("unconverged");
  if (label === "退出待核对" || task.result_step === "review_collection" || analysisAlert(task) || label === "记录身份待核对" || label === "调度状态未知" || group?.uncertain || group?.failures.length || task.submission_uncertain || task.check_stale || task.backend === "local" && task.monitor?.stale === true || hasSchedulerEvidence(task) && (task.stale === true || record.stale === true || task.monitor?.stale === true) || task.blockers?.length || task.configuration_blockers?.length || ["blocked", "uncertain", "attention", "needs_attention"].includes(state)) result.push("attention");
  return result;
}
export function projectLabel(project: Project): string {
  const pieces = project.root.replace(/\/+$/, "").split("/"); pieces.pop();
  return `${project.name} · ${pieces.join("/") || "/"}${project.availability === "unavailable" ? " · 不可用" : ""}`;
}
const taskTime = (task: HubTask) => task.updated_at || task.modified_at || task.created_at;

function localUpdate(value: unknown): string {
  if (!value) return "";
  const date = new Date(String(value));
  if (!Number.isFinite(date.valueOf())) return "";
  const pad = (part: number) => String(part).padStart(2, "0");
  return date.getFullYear() + "-" + pad(date.getMonth() + 1) + "-" + pad(date.getDate()) +
    " " + pad(date.getHours()) + ":" + pad(date.getMinutes());
}

function searchText(task: HubTask): string {
  const record = observation(task), group = jobGroup(task);
  const stage = task.stage || task.phase || task.status;
  const state = task.backend === "local" ? task.local_process_status : record.state || record.scheduler_state || task.scheduler_state;
  return [task.project_name, task.project_root, task.title, taskId(task), taskEngine(task),
    task.job_id, task.job_ids, task.local_run_id,
    snapshotOnly(task) ? "文件快照" : [stage, formatStatus(stage)].join(" "),
    group ? group.details : [state, formatStatus(state)].join(" "),
    group?.members.filter(m => m.observation === "confirmed").map(m => m.state).join(" "),
    submissionLabel(task, group), exitEvidence(task), resultStep(task), analysisAlert(task), task.review?.findings, formatEndpointReview(task)].join(" ").toLocaleLowerCase();
}

/** Read-only cross-project projection. Workspace instances remain owned by
 * Workbench, and every navigation uses both project and task identity. */
export class HubPane {
  readonly node = document.createElement("section");
  private readonly addDetails = document.createElement("details");
  private readonly path = document.createElement("input");
  private readonly addResult = document.createElement("p");
  private readonly search = document.createElement("input");
  private readonly summary = document.createElement("div");
  private readonly projectsNode = document.createElement("div");
  private readonly tasksNode = document.createElement("div");
  private readonly status = document.createElement("p");
  private readonly range = document.createElement("span");
  private readonly toProjects = document.createElement("button");
  private readonly toTasks = document.createElement("button");
  private limits = {live:batchSize, history:batchSize};
  private scope = "";
  private readonly errors = document.createElement("div");
  private readonly filters = new Map<Filter, HTMLButtonElement>();
  private projects: Project[] = [];
  private overview: TaskOverview = { tasks: [] };
  private filter: Filter = "all";
  private signature = "";
  private unavailableOpen = false;
  private historicalTasksOpen = false;
  private readError = "";

  constructor(readonly open: (project: Project, taskId?: string, calculationId?: string) => void, readonly refresh: () => Promise<void>, readonly added: (project: Project) => Promise<void>) {
    this.node.className = "wb-hub"; this.node.setAttribute("aria-label", "全部项目与任务总览");
    const heading = document.createElement("h1"); heading.textContent = "全部项目 / 运行中任务";
    const hint = document.createElement("p"); hint.className = "wb-help"; hint.textContent = "Agent 新建的项目会自动出现在这里；也可添加本机已有目录。状态来自已记录的调度器观察，采样时间在各任务中列出。项目文件、未保存草稿和任务历史保持独立。";
    hint.textContent += " 搜索可用空格组合项目、任务、引擎、状态和本地更新日期，如 orca 已分析 2025-04-02。可搜“尚未提交”“状态未知”“收敛未确认”。调度完成不代表科学验收。";
    const toolbar = document.createElement("div"); toolbar.className = "wb-hub-toolbar";
    this.search.type = "search"; this.search.placeholder = "项目、路径、作业号、引擎、状态或 YYYY-MM-DD"; this.search.setAttribute("aria-label", "搜索全部项目与任务"); this.search.oninput = () => this.render(true);
    const reload = document.createElement("button"); reload.textContent = "刷新总览"; reload.onclick = () => void refresh();
    const add = document.createElement("button"); add.textContent = "添加本地项目"; add.onclick = () => this.showAdd(); toolbar.append(this.search, reload, add);
    const addTitle = document.createElement("summary"); addTitle.textContent = "添加本机已有目录";
    const form = document.createElement("form"); form.className = "wb-hub-add";
    const label = document.createElement("label"); label.textContent = "项目绝对路径"; this.path.placeholder = "/Users/…/项目目录"; this.path.required = true; this.path.setAttribute("aria-label", "添加项目绝对路径"); label.append(this.path);
    const submit = document.createElement("button"); submit.type = "submit"; submit.textContent = "添加目录";
    this.addResult.setAttribute("role", "status");
    form.onsubmit = event => {
      event.preventDefault(); if (submit.disabled || !this.path.value.trim()) return;
      const requested = this.path.value;
      submit.disabled = true; this.addResult.textContent = "正在读取并登记该目录…";
      void requestJson<{ project: Project; status: string }>("/api/projects", "POST", { path: this.path.value.trim() }).then(async response => {
        if (!response.project) throw new Error("添加项目的响应没有返回项目记录。");
        await this.added(response.project);
        const {id, root} = response.project;
        if (this.path.value === requested) this.path.value = "";
        this.addResult.textContent = `${response.status === "already_mounted" ? "项目已在总览中" : "已添加项目"}：${root} `;
        const open = document.createElement("button");
        open.type = "button"; open.textContent = "打开此项目"; open.title = root;
        open.onclick = () => {
          const current = this.projects.find(project => project.id === id && project.root === root);
          if (!current || current.availability === "unavailable") {
            this.addResult.textContent = `目录暂不可用或已变化，请刷新后核对：${root}`; return;
          }
          this.open(current);
        };
        this.addResult.append(open);
      }).catch(error => { this.addResult.textContent = errorText(error); }).finally(() => { submit.disabled = false; });
    };
    form.append(label, submit); this.addDetails.append(addTitle, form, this.addResult);
    this.summary.className = "wb-hub-counts";
    for (const [key, label] of filterLabels) { const button = document.createElement("button"); button.onclick = () => { this.filter = key; this.render(true); }; button.textContent = label; this.filters.set(key, button); this.summary.append(button); }
    this.status.className = "wb-hub-status"; this.status.setAttribute("role", "status");
    this.errors.className = "wb-hub-errors";
    const taskHeading = document.createElement("h2"); taskHeading.textContent = "跨项目任务 · 已记录状态";
    const projectHeading = document.createElement("h2"); projectHeading.textContent = "项目与最近任务";
    const jump = (button: HTMLButtonElement, label: string, target: HTMLElement) => {
      button.className = "wb-hub-jump"; button.textContent = label;
      button.onclick = () => { target.focus({preventScroll:true}); target.scrollIntoView({block:"start"}); };
    };
    projectHeading.tabIndex = -1;
    jump(this.toProjects, "跳到项目列表", projectHeading);
    jump(this.toTasks, "返回任务筛选", this.search);
    taskHeading.append(this.range, this.toProjects);
    projectHeading.append(this.toTasks);
    this.projectsNode.className = "wb-hub-projects"; this.tasksNode.className = "wb-hub-tasks";
    this.node.append(heading, hint, toolbar, this.addDetails, this.status, this.summary, this.errors, taskHeading, this.tasksNode, projectHeading, this.projectsNode);
  }
  showAdd(): void { this.addDetails.open = true; requestAnimationFrame(() => this.path.focus()); }
  update(projects: Project[], overview: TaskOverview): void { this.projects = projects; this.overview = overview; this.render(); }
  refreshing(): void { this.status.textContent = "正在刷新总览，暂时显示上次记录。"; }
  connection(error?: string): void { this.readError = error || ""; this.status.textContent = error ? `读取未完成，保留上次总览：${error}` : `自动发现已启用 · 每 4 秒刷新 · 最近读取 ${formatLocalTime(this.overview.observed_at)}`; this.status.title = rawValue(this.overview.observed_at) || ""; this.status.classList.toggle("wb-hub-stale", !!error); this.render(); }

  private render(force = false): void {
    // The response timestamp advances even when every task is unchanged.
    // Keep cards, focus and open disclosure widgets during idle polling.
    const signature = JSON.stringify([this.projects, this.overview.tasks, this.overview.project_errors, this.filter, this.search.value, this.readError]);
    if (!force && signature === this.signature) return; this.signature = signature;
    const focused = (document.activeElement as HTMLElement)?.dataset?.hubKey;
    const query = this.search.value.trim().toLocaleLowerCase();
    const scope = JSON.stringify([this.filter, query]);
    if (this.scope !== scope) {
      this.scope = scope;
      this.limits = {live:batchSize, history:batchSize};
    }
    // A pasted path remains one literal even when a directory component
    // includes spaces, date-looking words or repeated whitespace.
    const roots = query.includes("/") ? this.projects.map(p => p.root.toLocaleLowerCase()) : [];
    const literalPath = roots.some(root => root.includes(query));
    const embedded = !literalPath && roots.filter(root => (" " + query + " ").includes(" " + root + " "))
      .sort((a, b) => b.length - a.length)[0];
    const rest = embedded ? query.replace(embedded, " ").trim() : query;
    const terms = literalPath ? [query] : rest ? rest.split(/\s+/) : [];
    const dates = terms.filter(term => /^\d{4}-\d{2}-\d{2}$/.test(term));
    const words = terms.filter(term => !dates.includes(term));
    const matches = (task: HubTask) => {
      if (!query) return true;
      if (embedded && task.project_root.toLocaleLowerCase() !== embedded) return false;
      if (literalPath) return task.project_root.toLocaleLowerCase().includes(query);
      const stamp = localUpdate(taskTime(task));
      if (dates.some(day => !stamp.startsWith(day))) return false;
      if (!words.length) return true;
      const text = searchText(task) + " " + stamp;
      return words.every(word => text.includes(word));
    };
    // Index by both identities. A remounted project may share an ID with history.
    const projectIndex = new Map(this.projects.map(project => [JSON.stringify([project.id, project.root]), project]));
    const source = new Map<HubTask, Project>();
    const recent = new Map<Project, HubTask[]>();
    const filters = new Map<HubTask, Filter[]>();
    const times = new Map<HubTask, number>();
    const newest = (a: HubTask, b: HubTask) => times.get(b)! - times.get(a)!;
    const matching = this.overview.tasks.filter(matches);
    for (const task of matching) {
      const value = Date.parse(taskTime(task) || "");
      times.set(task, Number.isFinite(value) ? value : -Infinity);
      filters.set(task, categories(task));
      const project = projectIndex.get(JSON.stringify([task.project_id, task.project_root]));
      if (!project) continue;
      source.set(task, project);
      const latest = recent.get(project) || [];
      latest.push(task);
      latest.sort(newest);
      if (latest.length > 3) latest.pop();
      recent.set(project, latest);
    }
    const available = (task: HubTask) => source.has(task) && source.get(task)?.availability !== "unavailable";
    const liveTasks = matching.filter(available);
    const counts = Object.fromEntries(filterLabels.map(([key]) => [key, key === "all" ? liveTasks.length : liveTasks.filter(task => filters.get(task)?.includes(key)).length]));
    for (const [key, button] of this.filters) { button.textContent = `${filterLabels.find(item => item[0] === key)![1]} ${counts[key]}`; button.setAttribute("aria-pressed", String(this.filter === key)); }
    this.errors.replaceChildren();
    if (this.overview.project_errors?.length) {
      const details = document.createElement("details"), title = document.createElement("summary"); title.textContent = `${this.overview.project_errors.length} 项任务来源读取未完成`; details.append(title);
      for (const error of this.overview.project_errors) { const note = document.createElement("p"); note.textContent = `任务来源读取失败：${error.project_root || error.project_id || error.source || "来源"} · ${error.error}`; details.append(note); } this.errors.append(details);
    }
    this.tasksNode.replaceChildren();
    const sorted = matching.sort((a, b) => {
      const priority = (task: HubTask) => { const type = filters.get(task)!; return type.includes("running") ? 0 : type.includes("pending") ? 1 : type.includes("attention") ? 2 : type.includes("failed") ? 3 : 4; };
      return priority(a) - priority(b) || newest(a, b);
    });
    const visible = sorted.filter(task => this.filter === "all" || filters.get(task)?.includes(this.filter));
    this.toProjects.hidden = this.toTasks.hidden = visible.length <= 6;
    this.taskCards(this.tasksNode, visible.filter(available), source, "live", focused);
    if (!this.tasksNode.childElementCount) { const note = document.createElement("p"); note.className = "wb-hub-empty"; note.textContent = this.readError ? "本次读取未完成，尚不能确定项目或任务是否为空。可刷新重试，已打开的草稿继续保留。" : this.projects.length ? this.overview.project_errors?.length ? "可读取项目中暂无匹配任务；上方列出了未完成的项目读取。" : "暂无匹配任务。进入项目可查看文件或准备新计算。" : "尚未发现项目。添加本机已有目录后即可使用，Agent 的新项目也会自动出现。"; this.tasksNode.append(note); }
    const historical = visible.filter(task => !available(task));
    if (historical.length) { const details = document.createElement("details"), title = document.createElement("summary"); title.textContent = `不可用项目中的已记录任务 ${historical.length} 项`; details.open = this.historicalTasksOpen || !!query; details.ontoggle = () => { this.historicalTasksOpen = details.open; }; details.append(title); this.taskCards(details, historical, source, "history", focused); this.tasksNode.append(details); }
    this.projectsNode.replaceChildren();
    const projectTime = (project: Project) => recent.has(project) ? times.get(recent.get(project)![0])! : -Infinity;
    const matchesProject = (project: Project) => {
      if (!query || recent.has(project)) return true;
      if (embedded && project.root.toLocaleLowerCase() !== embedded) return false;
      const label = (project.name + " " + project.root).toLocaleLowerCase();
      return terms.every(term => label.includes(term));
    };
    const listed = this.projects.filter(matchesProject).sort((a, b) => projectTime(b) - projectTime(a));
    const unavailable = document.createElement("details"), unavailableTitle = document.createElement("summary");
    unavailableTitle.textContent = `不可用目录 / 历史项目 ${listed.filter(project => project.availability === "unavailable").length} 项`;
    unavailable.open = this.unavailableOpen || !!query; unavailable.ontoggle = () => { this.unavailableOpen = unavailable.open; };
    unavailable.append(unavailableTitle); unavailable.className = "wb-hub-unavailable-projects";
    for (const project of listed) {
      const card = document.createElement("article"); card.className = "wb-hub-project"; card.dataset.projectId = project.id; card.dataset.projectRoot = project.root;
      const button = document.createElement("button"); button.className = "wb-hub-project-open"; button.textContent = projectLabel(project); button.title = project.root; button.dataset.hubKey = `project:${project.id}:${project.root}`;
      button.onclick = () => this.open(project); button.disabled = project.availability === "unavailable";
      const root = document.createElement("p"); root.className = "wb-hub-root"; root.textContent = project.root; root.title = project.root; card.append(button, root);
      if (project.availability === "unavailable") { const error = document.createElement("p"); error.className = "wb-hub-unavailable"; error.textContent = `目录不可用：${project.error || project.blockers?.join(" · ") || "Not provided"}`; card.append(error); }
      const latest = recent.get(project) || [];
      if (!latest.length) { const note = document.createElement("p"); note.textContent = this.readError || project.availability === "unavailable" || this.overview.project_errors?.some(error => error.project_id === project.id) ? "任务历史本次未能读取。" : query ? "暂无匹配任务" : "暂无已登记任务"; card.append(note); }
      for (const task of latest) {
        const link = document.createElement("button"); link.className = "wb-hub-recent-task";
        const status = task.accounting_stage || task.status || task.stage || task.phase;
        link.textContent = `${task.title || taskId(task)} · ${missing(taskEngine(task))} · ${snapshotOnly(task) ? "文件快照" : exitEvidence(task) || jobGroup(task)?.summary || formatStatus(status)}`;
        if (resultStep(task)) link.textContent += " · " + resultStep(task);
        link.title = rawValue(status) || ""; link.dataset.hubKey = `recent:${taskKey(task)}`;
        link.onclick = () => this.open(project, taskId(task), task.calculation_id); link.disabled = project.availability === "unavailable";
        card.append(link);
      }
      (project.availability === "unavailable" ? unavailable : this.projectsNode).append(card);
    }
    if (unavailable.childElementCount > 1) this.projectsNode.append(unavailable);
    if (focused) [...this.node.querySelectorAll<HTMLElement>("[data-hub-key]")].find(node => node.dataset.hubKey === focused)?.focus({ preventScroll: true });
  }
  private taskCards(host: HTMLElement, rows: HubTask[], projects: Map<HubTask, Project>, group: "live" | "history", focused?: string): void {
    // The search index and counts use all records. Only the card DOM is
    // progressive; expanding reads no API and keeps existing nodes in place.
    const index = focused ? rows.findIndex(task => taskKey(task) === focused) : -1;
    let shown = Math.min(rows.length, Math.max(this.limits[group], index + 1));
    const more = document.createElement("button");
    more.className = "wb-hub-more";
    more.dataset.hubKey = "more:" + group;
    const label = () => {
      if (group === "live") this.range.textContent = rows.length > batchSize ? ` · 已显示 ${shown} / ${rows.length}，可搜索全部` : "";
      more.textContent = `再显示 ${Math.min(batchSize, rows.length - shown)} 项 · 已显示 ${shown} / ${rows.length}`;
    };
    for (let i = 0; i < shown; i++) host.append(this.taskCard(rows[i], projects.get(rows[i])));
    label();
    if (shown === rows.length) return;
    more.onclick = () => {
      if (more.parentElement !== host || !this.tasksNode.contains(more)) return;
      const start = shown;
      shown = this.limits[group] = Math.min(rows.length, start + batchSize);
      for (let i = start; i < shown; i++) {
        const card = this.taskCard(rows[i], projects.get(rows[i]));
        more.before(card);
        if (i === start) {
          card.tabIndex = -1;
          (card.querySelector<HTMLElement>("button:enabled") || card).focus({ preventScroll: true });
        }
      }
      if (shown === rows.length) more.remove();
      label();
    };
    host.append(more);
  }

  private taskCard(task: HubTask, project?: Project): HTMLElement {
    const card = document.createElement("article"); card.className = "wb-hub-task"; card.dataset.projectId = task.project_id; card.dataset.projectRoot = task.project_root; card.dataset.taskId = taskId(task);
    const title = document.createElement("button"); title.className = "wb-hub-task-open"; title.textContent = `${task.title || taskId(task)} · ${missing(taskEngine(task))}`; title.dataset.hubKey = taskKey(task);
    title.onclick = () => { if (project) this.open(project, taskId(task), task.calculation_id); }; title.disabled = !project || project.availability === "unavailable";
    const source = document.createElement("p"); source.className = "wb-hub-root"; source.textContent = `${task.project_name || project?.name || task.project_id} · ${task.project_root}`; source.title = task.project_root;
    const record = observation(task), schedulerEvidence = hasSchedulerEvidence(task);
    const stage = task.stage || task.phase || task.status;
    const requested = record.requested || record.requested_resources || task.resources, allocated = record.allocated || record.allocated_resources;
    const qualification = task.scientific_qualification || task.qualification_ceiling || task.qualification;
    const local = task.backend === "local";
    const group = jobGroup(task);
    const label = submissionLabel(task, group), unsubmitted = label === "尚未提交";
    const values: [string, unknown, unknown?][] = [
      ["状态", snapshotOnly(task) ? "文件快照" : exitEvidence(task) || formatStatus(stage), stage],
      local ? ["本机运行", unsubmitted && !task.local_run_id && !task.local_process_status
        ? "尚无本机运行记录" : [formatStatus(task.local_process_status), task.local_run_id].map(missing).join(" / "), task.local_run_id] :
        group ? ["调度器 / 作业", group.summary, group.details] : ["调度器 / 作业", unsubmitted ? "尚未提交 / 尚无调度器采样" : schedulerEvidence ? [formatStatus(record.state || record.scheduler_state || task.scheduler_state), record.job_id || task.job_id || task.job_ids].map(missing).join(" / ") : "尚无已记录作业 / 尚无调度器采样", { state: record.state || record.scheduler_state || task.scheduler_state, job_id: record.job_id || task.job_id || task.job_ids }],
      ["最近更新", formatLocalTime(taskTime(task)), taskTime(task)],
      [group ? "首项申请 / 分配" : "申请 / 分配资源", `${formatResource(requested)} / ${formatResource(allocated)}`, { requested, allocated }],
      [group ? "首项时长 / 时限" : "运行时长 / 时限", [formatDuration(record.elapsed ?? record.run_time), formatDuration(record.time_limit)].map(missing).join(" / "), { elapsed: record.elapsed ?? record.run_time, time_limit: record.time_limit }],
      local ? ["最近监控成功时间", formatLocalTime(task.monitor?.last_success_at), task.monitor?.last_success_at] :
        ["采样时间", [formatSource(record.source || task.state_source), formatLocalTime(record.observed_at || record.updated_at)].map(missing).join(" / "), { source: record.source || task.state_source, observed_at: record.observed_at || record.updated_at }],
      ["输入 / 科学资格", [task.input_revision, qualification ? formatStatus(qualification) : task.scientific_qualification_passed === undefined ? undefined : task.scientific_qualification_passed ? "已记录通过" : "未记录通过"].map(missing).join(" / "), { input_revision: task.input_revision, scientific_qualification: qualification, scientific_qualification_passed: task.scientific_qualification_passed }]
    ];
    if (task.accounting_stage) values.splice(1, 0, ["计费核对", "已确认调度终态 · " + formatStatus(task.accounting_stage)]);
    if (resultStep(task)) values.splice(1, 0, ["结果进度", resultStep(task)]);
    if (group?.failures.length) {
      const terms = this.search.value.trim().split(/\s+/);
      const named = group.failures.filter(value => terms.includes(value.split(" ")[0]));
      const shown = (named.length ? named : group.failures).slice(0, 3);
      const more = group.failures.length - shown.length;
      values.push(["失败成员", shown.join(" · ") + (more ? ` · 另 ${more} 项，打开任务查看` : "")]);
    }
    const alert = analysisAlert(task);
    if (alert) values.push(["已存分析 · 待复核", alert]);
    if (label === "调度状态未知" || label === "记录身份待核对") values.push(["调度核对", label]);
    const progress = progressReading(task);
    if (progress) values.push([progress.images ? "逐图像进度" : "OUTCAR 受力", progress.text, task.scientific_progress ?? task.progress]);
    const endpoint = formatEndpointReview(task);
    if (endpoint) values.push(["末态与指标", endpoint, task.endpoint_review]);
    const fields = document.createElement("dl");
    for (const [key, value, original] of values) { const term = document.createElement("dt"), text = document.createElement("dd"); term.textContent = key; text.textContent = missing(value); const detail = rawValue(original ?? value); if (detail && detail !== text.textContent) text.title = detail; fields.append(term, text); }
    card.append(title, source, fields);
    if (categories(task).includes("attention")) { const attention = document.createElement("p"); attention.className = "wb-hub-attention"; attention.textContent = `需处理${schedulerEvidence && (record.stale === true || task.stale === true || task.monitor?.stale) ? " · 观察已过期" : ""}${task.submission_uncertain ? " · 提交待核对" : ""}${task.blockers?.length ? " · " + task.blockers.join(" · ") : ""}`; card.append(attention); }
    const failure = task.failure || task.diagnostics || record.error || record.reason;
    if (failure && missing(failure) !== "未提供") { const note = document.createElement("p"); note.textContent = `原因 / 诊断：${missing(failure)}`; note.title = rawValue(failure) || ""; card.append(note); }
    return card;
  }
}
