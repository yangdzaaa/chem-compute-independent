import { InputDialog } from "@jupyterlab/apputils";
import { WorkbenchApi, errorText } from "./api";
import { download, type Structure } from "./structure-visuals";
import { analysisAlert, exitEvidence, compareSites, comparisonCsv, comparisonNotice, metricComparison, metricOptions, metricCsv, hasAnalysisValues, jobGroup, activeReading, formatDiagnostic, formatDuration, formatEndpointReview, formatLocalTime, formatMonitor, formatResource, formatSource, formatStatus, formatText, frameFlagged, frameReading, measurement, operationFeedback, progressReading, rawValue, regionalForceCounts, resultValues, reviewNotes, snapshotOnly, taskActionReason, taskEngine } from "./task-presentation";

type Task = Record<string, any>;

// OperationStore.delivery_id binds a fresh client-generated ID to one project.
async function receiptId(project: string, delivery: string): Promise<string> {
  const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(project + ":" + delivery));
  return Array.from(new Uint8Array(hash, 0, 16), byte => byte.toString(16).padStart(2, "0")).join("");
}

function validRelative(path: string): boolean {
  return !path.includes("\\") && path.split("/").every(part => !!part && part !== "." && part !== "..");
}

// Use the staged bytes, never a working source file that may since have changed.
function sealedInput(task: Task, root: string) {
  const engine = taskEngine(task).toLowerCase();
  const extension = engine === "gaussian" ? /\.(gjf|com)$/i : engine === "orca" ? /\.inp$/i : null;
  const context = task.context, folder = context?.local_bundle_dir || context?.workdir;
  const inputs = task.input_files || task.input_identity || {};
  const names = Object.keys(inputs), name = names[0];
  if (!root || !extension || names.length !== 1 || !extension.test(name) || name.includes("/") ||
      typeof folder !== "string" || !folder.startsWith(root + "/")) return;
  const path = folder.slice(root.length + 1) + "/" + name;
  const sha = inputs[name]?.sha256;
  if (validRelative(path) && typeof sha === "string" && /^[a-f0-9]{64}$/.test(sha))
    return { path, name, sha, extension, engine };
}

// Recovering original files can produce a "prepared" lifecycle stage without a submission plan.
function recoveryStep(task: Task) {
  if (!task.lineage?.parent_task_id || !task.lineage.parent_calculation_id) return;
  if (task.submission_uncertain)
    return { label: "提交待核对", guide: "先用“核对提交”查明原回执，不要重复提交。" };
  if (task.pending_operations?.submit || task.pending_operations?.prepare)
    return { label: "操作中", guide: "等待本次操作回执，不要重复操作。" };
  if (task.job_ids?.length || task.job_id || task.local_run_id) {
    const state = task.backend === "local" ? formatStatus(task.local_process_status || task.phase)
      : jobGroup(task)?.summary || (task.scheduler?.identity_verified === true
        ? formatStatus(task.scheduler.state) : "作业状态待核对");
    return { bound: true, label: "已绑定 · " + state, guide: "查看原运行记录，不要重复提交。" };
  }
  if (task.checked_version && !task.check_stale && task.available_actions?.includes("submit") &&
      !taskActionReason(task, "submit"))
    return { label: "已有检查版本", guide: "可沿用当前检查版本，点“预览提交”核对计划，不会提交。" };
  if (task.phase === "prepared" && !task.checked_version && task.lineage.recovery_mode === "original" &&
      task.available_actions?.includes("prepare") && !taskActionReason(task, "prepare"))
    return { label: "已恢复输入 · 待准备", guide: "在本任务点“准备新运行”生成检查版本。“检查已保存输入”只读，不更新版本。" };
}

function taskStage(task: Task): string {
  return snapshotOnly(task) ? "文件快照" : exitEvidence(task) || formatStatus(task.phase || task.stage || task.status);
}
// Use the same continuation as the project task card. A scheduler
// COMPLETED string alone is not authorization to retrieve results.
function missingSelected(task: Task): string[] {
  return (task.selected_artifacts || []).filter((name: string) =>
    !Object.prototype.hasOwnProperty.call(task.output_identity || {}, name));
}

function collectionLabel(task: Task): string {
  if (task.pending_operations?.collect) return "回收中";
  if (missingSelected(task).length) return "回收不完整";
  const partial = task.incomplete_collection?.length || task.review?.findings?.includes("partial_collection");
  const outputs = Object.keys(task.output_identity || {}).length;
  if (outputs && !partial && task.output_origin === "collected") return "已回收";
  if (outputs && !partial && task.output_origin === "local_import") return "本地产物";
  if (!task.submission_uncertain && task.task_card?.next_action === "collect" &&
      (task.scheduler_terminal_confirmed === true || task.local_terminal_confirmed === true) &&
      task.available_actions?.includes("collect") && !taskActionReason(task, "collect"))
    return partial ? "待补齐" : "待回收";
  return partial ? "回收不完整" : "";
}

const interrupted = new Set(["failed", "failure", "timeout", "out_of_memory", "node_fail", "boot_fail",
  "cancelled", "canceled", "preempted", "deadline", "oom", "to", "nf", "bf", "ca", "f"]);

// A failed query (including a transport timeout) is not a failed calculation.
function interruption(task: Task): string {
  const conflict = exitEvidence(task);
  if (conflict) return conflict;
  const group = jobGroup(task);
  if (group && !task.submission_uncertain && (group.failures.length || group.uncertain))
    return [group.failures.join(" · "), group.uncertain && "成员状态待核对"].filter(Boolean).join(" · ");
  const state = [group ? undefined : task.backend === "local" ? task.local_process_status : task.scheduler?.state,
    task.phase, task.stage, task.status].map(value => String(value || "").toLowerCase().split(/[+ ]/)[0])
    .find(value => interrupted.has(value));
  const codes = task.task_card?.failure_codes;
  if (!state && !codes?.length && !task.submission_uncertain && !task.pending_operations?.recover)
    return task.uncertain_recoveries?.length ? "恢复结果待核对" : "";
  if (task.submission_uncertain) return "提交结果待核对";
  if (task.scheduler?.identity_verified === false && task.backend !== "local") return "作业归属待核对";
  return [state && formatStatus(state), codes?.length && formatDiagnostic(codes)].filter(Boolean).join(" · ") || "恢复记录";
}

function matchesCollection(task: Task, group: string): boolean {
  if (!group) return true;
  if (group === "中断与恢复") return !!interruption(task);
  const state = collectionLabel(task);
  if (group === "已回收有分析值") return state === "已回收" && hasAnalysisValues(task);
  return state === group || (group === "待回收" && state === "待补齐");
}

const actions = [
  ["check", "检查已保存输入"], ["prepare", "准备新运行"], ["submit", "提交"],
  ["status", "查询状态"], ["logs", "读取日志"], ["reconcile", "核对提交"],
  ["collect", "回收"], ["analyze", "分析"], ["recover", "恢复 / 下一轮"], ["cancel", "取消作业"]
] as const;
const missing = formatText;
interface OperationView { label: string; previewVersion?: string; envelope: Record<string, any>; pending: boolean; timer?: ReturnType<typeof setTimeout> }

interface RecoveryOrigin { parent: string; childCalculation: string; filter: string; page: number; open: boolean }

export class TasksPane {
  private recoveryOrigin?: RecoveryOrigin;
  private tasks: Task[] = [];
  private selectedId: string | null = null;
  private loading: Promise<void> | null = null;
  private refreshRequested = false;
  private readonly operations = new Map<string, OperationView>();
  private readonly logReads = new Map<string, OperationView>();
  private closed = false;
  private readonly list = document.createElement("nav");
  private listScope = "";
  private collection = "";
  private readonly collectionFilters = new Map<string, HTMLButtonElement>();
  private historyView?: { key: string; node: HTMLDetailsElement };
  private outputView?: { key: string; node: HTMLElement };
  private readonly filter = document.createElement("input");
  private readonly comparison = document.createElement("details");
  private readonly compareTable = document.createElement("div");
  private readonly count = document.createElement("span");
  private page = 0;
  private metricKey = "";
  private readonly compared = new Map<string, string>();
  private playback?: { key: string; view: HTMLDetailsElement };
  private selectionRevision = 0;
  private listConfirmed = false;
  private listError?: string;
  private receiptsUnavailable = false;
  private recoveryReadError = false;
  private readonly detail = document.createElement("div");
  private readonly operation = document.createElement("pre");
  private readonly operationPanel = document.createElement("section");
  private artifactDialog?: HTMLDialogElement;
  private readonly previewScript = document.createElement("pre");
  private readonly operationSummary = document.createElement("p");
  private readonly operationDetails = document.createElement("details");
  private readonly argumentDrafts = new Map<string, string>();
  private argumentScope = "";
  private readonly argumentsEditor = document.createElement("textarea");
  private readonly preparationEditor = document.createElement("textarea");
  private preparationScope = "";
  private readonly engine = document.createElement("select");
  private readonly input = document.createElement("input");
  private readonly config = document.createElement("div");
  private readonly recentPanel = document.createElement("details");
  private readonly recentBody = document.createElement("div");
  private recent: Task[] = [];
  private receiptSequence = 0;
  private readonly createdLink = document.createElement("div");
  private readonly createPanel = document.createElement("details");
  private readonly createButton = document.createElement("button");

  constructor(
    readonly host: HTMLElement, readonly api: WorkbenchApi,
    readonly notify: (text: string, error?: boolean) => void,
    readonly dirty: () => boolean, readonly selectResult: (taskId: string | null) => void,
    readonly clearNotice?: (text: string) => void
  ) {
    host.classList.add("wb-tasks-pane"); this.list.className = "wb-task-list";
    this.list.setAttribute("aria-label", "项目任务");
    const body = document.createElement("section"); body.className = "wb-task-body";
    const toolbar = document.createElement("div"); toolbar.className = "wb-toolbar";
    const refresh = document.createElement("button"); refresh.textContent = "刷新任务"; refresh.onclick = () => void this.refresh();
    this.filter.type = "search";
    this.filter.placeholder = "任务、作业号、标签或异常";
    this.filter.setAttribute("aria-label", "筛选任务");
    this.filter.oninput = () => { this.selectionRevision++; this.compared.clear(); this.page = 0; this.render(); };
    this.count.setAttribute("aria-live", "polite");
    toolbar.append(refresh, this.filter, this.count);
    for (const group of ["待回收", "已回收", "已回收有分析值", "中断与恢复"]) {
      const button = document.createElement("button");
      button.onclick = () => {
        this.selectionRevision++;
        this.collection = this.collection === group ? "" : group;
        this.compared.clear();
        if (this.collection === "中断与恢复" || this.collection === "已回收有分析值") this.comparison.open = true;
        this.page = 0;
        if (this.selectedId && !this.filtered().some(t => this.id(t) === this.selectedId)) {
          this.selectedId = null; this.selectResult(null);
        }
        this.render();
      };
      button.className = "wb-collection-filter";
      button.title = group === "已回收有分析值" ? "筛选与当前回收记录绑定的分析数值，跨页勾选导出。改变筛选会清空选择。" : group === "中断与恢复" ? "按已有记录核对中断原因、下一轮及恢复条件；不查询队列、不提交。" : group === "待回收" ? "包括需补齐的结果。选择一项后点击回收。再次点击取消筛选。" : "查看已回收的产物。再次点击取消筛选。";
      this.collectionFilters.set(group, button);
      toolbar.append(button);
    }
    const compare = document.createElement("summary");
    compare.textContent = "对比筛选结果";
    this.compareTable.className = "wb-review-table";
    this.comparison.append(compare, this.compareTable);
    this.comparison.ontoggle = () => this.renderComparison(this.filtered());
    const create = this.createPanel;
    const summary = document.createElement("summary"); summary.textContent = "从项目输入创建任务";
    for (const id of ["vasp", "gaussian", "orca", "gromacs", "ml"]) { const option = document.createElement("option"); option.value = id; option.textContent = id; this.engine.append(option); }
    this.engine.setAttribute("aria-label", "新任务引擎");
    this.input.placeholder = "项目输入相对路径"; this.input.setAttribute("aria-label", "任务输入相对路径");
    const newTask = this.createButton; newTask.textContent = "检查并准备任务";
    newTask.onclick = () => void this.createTask();
    const preparation = document.createElement("label");
    preparation.textContent = "新任务准备参数（可选 JSON，仅用于此引擎和输入路径，不沿用已选任务参数）";
    this.preparationEditor.className = "wb-action-arguments";
    this.preparationEditor.setAttribute("aria-label", "新任务准备参数 JSON");
    this.preparationEditor.spellcheck = false;
    this.engine.onchange = this.input.oninput = () => this.bindPreparation();
    this.bindPreparation();
    preparation.append(this.preparationEditor);
    create.append(summary, this.engine, this.input, preparation, newTask);
    const recentTitle = document.createElement("summary"), recentNote = document.createElement("p");
    recentTitle.textContent = "最近准备记录";
    recentNote.textContent = "本项目最近更新的 12 条工作台准备回执。准备不代表提交。打开前核对计算和检查版本，不重新执行。";
    const reload = document.createElement("button"); reload.textContent = "刷新准备记录";
    reload.onclick = () => void this.readPreparations();
    this.recentPanel.append(recentTitle, recentNote, reload, this.recentBody);
    this.recentPanel.ontoggle = () => { if (this.recentPanel.open) void this.readPreparations(); };
    const argumentDetails = document.createElement("details");
    const argumentSummary = document.createElement("summary"); argumentSummary.textContent = "操作参数与现有配置";
    const hint = document.createElement("p"); hint.textContent = "以下操作参数仅用于已选任务。新任务请在“从项目输入创建任务”中填写准备参数。服务沿用启动时选择的 backend/profile 和项目范围。空对象沿用任务已有配置，未声明的科学参数不会自动生成。";
    this.argumentsEditor.hidden = true; this.argumentsEditor.value = "{}"; this.argumentsEditor.spellcheck = false; this.argumentsEditor.className = "wb-action-arguments";
    this.argumentsEditor.setAttribute("aria-label", "任务操作参数 JSON");
    argumentDetails.append(argumentSummary, hint, this.config, this.argumentsEditor);
    argumentDetails.ontoggle = () => { if (argumentDetails.open && !this.config.childElementCount) void this.loadConfig(); };
    this.operation.className = "wb-operation"; this.operation.setAttribute("aria-live", "polite"); this.operation.hidden = true;
    this.operationPanel.className = "wb-task-operation"; this.operationPanel.setAttribute("role", "status"); this.operationPanel.setAttribute("aria-live", "polite"); this.operationPanel.hidden = true;
    this.operationSummary.className = "wb-task-operation-summary";
    const operationDetailsTitle = document.createElement("summary"); operationDetailsTitle.textContent = "操作技术详情";
    this.operationDetails.append(operationDetailsTitle, this.operation); this.previewScript.className = "wb-collected-preview"; this.previewScript.hidden = true;
    this.operationPanel.append(this.operationSummary, this.createdLink, this.previewScript, this.operationDetails);
    body.append(toolbar, this.comparison, create, this.recentPanel, argumentDetails, this.detail);
    host.append(this.list, body);
    window.addEventListener("pagehide", event => {
      if (event.persisted) return; // polling resumes with the browser's suspended timers
      this.closed = true;
      for (const operation of this.operations.values()) if (operation.timer) clearTimeout(operation.timer);
    });
  }

  selectInput(path: string): void {
    this.input.value = path;
    if (/\.(?:gjf|com)$/i.test(path)) this.engine.value = "gaussian";
    else if (/\.inp$/i.test(path)) this.engine.value = "orca";
    else if (/\.(?:tpr|mdp|gro)$/i.test(path)) this.engine.value = "gromacs";
    else if (/(?:^|\/)(?:POSCAR|CONTCAR|INCAR|KPOINTS|POTCAR)(?:\..*)?$|\.(?:vasp|incar|poscar)$/i.test(path)) this.engine.value = "vasp";
    this.bindPreparation();
  }
  leaveView(): void { this.selectionRevision++; this.artifactDialog?.close(); }
  availabilityChanged(): void {
    this.selectionRevision++;
    this.render();
  }

  get taskId(): string | null { return this.selectedId; }
  async selectTask(id: string, calculationId?: string): Promise<void> {
    const revision = ++this.selectionRevision;
    // Hide the previous action bar while resolving a run from the overview.
    if (calculationId && this.selectedId) {
      this.selectedId = null;
      this.selectResult(null);
      this.render();
    }
    this.collection = "";
    this.compared.clear();
    this.filter.value = "";
    this.page = 0;
    await this.refresh();
    if (this.closed || revision !== this.selectionRevision || !this.listConfirmed) return;
    const selected = this.tasks.find(t => this.id(t) === id);
    if (selected && calculationId && selected.calculation_id !== calculationId) {
      this.notify("该任务的计算标识已变化，未打开替代任务。请刷新总览核对。", true);
      return;
    }
    if (selected) this.choose(selected);
    else {
      if (this.selectedId) {
        this.selectedId = null;
        this.selectResult(null);
        this.render();
      }
      this.notify("当前项目未找到指定任务，请刷新总览核对。", true);
    }
  }

  refresh(): Promise<void> {
    if (this.loading) { this.refreshRequested = true; return this.loading; }
    this.loading = (async () => {
      try {
        do {
          this.refreshRequested = false;
          await this.loadTasks();
        } while (this.refreshRequested && !this.closed);
      } finally { this.loading = null; }
    })();
    return this.loading;
  }

  private async loadTasks(): Promise<void> {
    const requested = this.selectedId;
    this.listConfirmed = false;
    try {
      const result = await this.api.get<{ tasks: Task[], status?: string, has_more?: boolean, operation_read_error?: string, recovery_read_error?: string } | Task[]>("tasks");
      if (this.closed) return;
      const rows = Array.isArray(result) ? result : result.tasks;
      if (!Array.isArray(rows)) throw new Error("未取得任务列表");
      const project = this.api.project;
      if (project && rows.some(t => (t.project_id != null && t.project_id !== project.id) ||
          (t.project_root != null && t.project_root !== project.root)))
        throw new Error("任务来源与当前项目不一致");
      if (!Array.isArray(result) && result.status && ["blocked", "error", "failed"].includes(result.status)) {
        throw new Error(`任务来源不可用 (${result.status})`);
      }
      const partial = !Array.isArray(result) && (result.has_more || result.status === "partial");
      if (partial) {
        this.listError = "任务列表读取不完整，请刷新。";
        this.notify(this.listError, true);
        if (this.tasks.length || !rows.length) return this.markHistorical();
      } else if (this.listError) {
        this.clearNotice?.(this.listError);
        this.listError = undefined;
      }
      this.recoveryReadError = !Array.isArray(result) && !!result.recovery_read_error;
      this.receiptsUnavailable = !Array.isArray(result) && !!result.operation_read_error;
      this.tasks = rows;
      this.listConfirmed = !partial;
      if (!partial && this.selectedId && requested === this.selectedId && !this.refreshRequested &&
          !this.tasks.some(task => this.id(task) === this.selectedId)) {
        this.selectedId = null;
        this.selectResult(null);
      }
      this.render();
    } catch (error) {
      if (this.closed) return;
      this.markHistorical();
      this.listError = `任务读取失败（保留已显示记录）：${errorText(error)}`;
      this.notify(this.listError, true);
    }
  }

  private markHistorical(): void {
    // A failed recheck cannot authorize an export, even if a queued refresh succeeds.
    if (this.comparisonPending) this.selectionRevision++;
    this.tasks = this.tasks.map(task => ({...task, stale: true}));
    this.render();
  }

  private id(task: Task): string { return task.task_id || task.id || task.logical_task_id; }

  private runKey(task: Task): string {
    return JSON.stringify([this.id(task), taskEngine(task), task.calculation_id, task.run_id || task.current_run_id,
      task.input_revision, task.local_run_id, task.job_ids || task.job_id, task.checked_version,
      task.scheduler_identity?.requeue_verified && task.scheduler_identity.submit_time]);
  }

  private switchDraft(editor: HTMLTextAreaElement, previous: string, scope: string): string {
    if (scope === previous) return scope;
    const text = editor.value;
    if (text.trim() && text.trim() !== "{}") this.argumentDrafts.set(previous, text);
    else this.argumentDrafts.delete(previous);
    editor.value = this.argumentDrafts.get(scope) ?? "{}";
    return scope;
  }

  private bindPreparation(): void {
    const scope = JSON.stringify(["prepare", this.engine.value, this.input.value]);
    this.preparationScope = this.switchDraft(this.preparationEditor, this.preparationScope, scope);
  }

  private bindArguments(task?: Task): void {
    this.argumentsEditor.hidden = !task;
    this.argumentScope = this.switchDraft(this.argumentsEditor, this.argumentScope, task ? this.runKey(task) : "");
  }

  private filtered(): Task[] {
    const words = this.filter.value.trim().toLowerCase().split(/\s+/);
    if (!words[0]) return this.collection ? this.tasks.filter(t => matchesCollection(t, this.collection)) : this.tasks;
    return this.tasks.filter(t => {
      if (!matchesCollection(t, this.collection)) return false;
      const fields = [collectionLabel(t), interruption(t), jobGroup(t)?.details, ...(t.task_card?.failure_codes || []), this.id(t), t.title, taskEngine(t), t.target, t.job_id, t.scheduler?.job_id, ...(t.job_ids || []),
        t.phase, t.status, t.stage, t.scheduler?.state, formatStatus(t.scheduler?.state || t.phase || t.status),
        t.review?.task_family, ...(t.review?.findings || []), reviewNotes(t.review), formatEndpointReview(t)].join(" ").toLowerCase();
      return words.every(word => fields.includes(word));
    });
  }

  private choose(task: Task, origin?: RecoveryOrigin): void {
    this.recoveryOrigin = origin;
    this.selectionRevision++;
    this.selectedId = this.id(task);
    this.selectResult(this.selectedId);
    this.render();
    // Overview and comparison links can select a row outside the scrollport.
    // Move only this list, and only for an explicit selection, never polling.
    if (!this.list.clientHeight) return;
    const row = this.list.querySelector('button[aria-pressed="true"]')?.getBoundingClientRect();
    if (!row) return;
    const box = this.list.getBoundingClientRect();
    if (row.top < box.top || row.height > this.list.clientHeight) this.list.scrollTop += row.top - box.top;
    else if (row.bottom > box.bottom) this.list.scrollTop += row.bottom - box.bottom;
  }

  private recoveryWarning(task: Task): string {
    const expected = (task.uncertain_recoveries || []).map((row: Task) => row.new_task_id).filter(Boolean);
    if (expected.length) return "恢复结果待核对。上次计划创建：" + expected.join("、") + "。请先查找下一轮，不要重复创建。";
    if (this.recoveryReadError) return "未能读取历史恢复回执，请先刷新核对。";
    const operation = this.operations.get(this.id(task));
    return operation?.label === "恢复 / 下一轮" && operation.envelope.status === "uncertain"
      ? "恢复结果待核对，请先刷新查找下一轮。" : "";
  }

  private recoveryAdvice(task: Task, children: string[]): string {
    if (!this.listConfirmed || this.api.project?.availability === "unavailable") return "记录未核实，请刷新任务";
    if (exitEvidence(task)) return "先核对退出记录，勿重复提交";
    if (children.length) return "已有下一轮：" + children.join("、") + "。请先打开核对";
    if (this.receiptsUnavailable) return "操作回执未读取，请先刷新";
    const operation = this.operations.get(this.id(task));
    if (task.pending_operations?.recover || (operation?.pending && operation.label === "恢复 / 下一轮"))
      return "恢复已受理，请勿重复创建";
    const warning = this.recoveryWarning(task);
    if (warning) return warning;
    if (operation?.envelope.status === "uncertain" || task.submission_uncertain) return "先核对原操作回执，勿重复提交";
    const group = jobGroup(task);
    if (group?.reason) return group.reason;
    if (group?.members.some(row => row.state === "CANCELLED")) return "先核对取消原因";
    if (task.backend !== "local" && task.scheduler?.identity_verified === false) return "先核对作业归属";
    if (task.backend !== "local" && task.scheduler?.query_status === "failed") return "上次查询未成功，先核实状态";
    if (!(task.backend === "local" ? task.local_terminal_confirmed : task.scheduler_terminal_confirmed))
      return "先核实运行是否结束";
    if (/cancel|^ca$/i.test(task.scheduler?.state || task.local_process_status || task.stage || task.status || "") ||
        task.task_card?.failure_codes?.includes("scheduler_cancelled")) return "先核对取消原因";
    if (!task.available_actions?.includes("recover") || taskActionReason(task, "recover"))
      return task.action_reasons?.recover ? formatDiagnostic(task.action_reasons.recover) : "当前记录未提供恢复操作";
    if (!Object.keys(task.input_files || task.input_identity || {}).length) return "未见原输入登记，请核对来源";
    if (task.incomplete_collection?.length) return "回收不完整，先核对所需文件";
    return "可核对恢复来源 · " + (collectionLabel(task) || "先检查输入和产物");
  }

  private comparisonKey(task: Task): string {
    return JSON.stringify([this.api.project.id, this.api.project.root, this.runKey(task), task.analysis_id, task.output_identity, task.review, task.endpoint_review]);
  }

  private comparisonTools(rows: Task[]): () => void {
    const bar = document.createElement("div"); bar.className = "wb-toolbar";
    const save = document.createElement("button"), clear = document.createElement("button");
    const ready = () => this.listConfirmed && !this.closed && this.api.project?.id && this.api.project.availability !== "unavailable";
    const selection = (items: Task[]) => this.compared.size ? items.filter(t => this.compared.has(this.id(t)) && this.compared.get(this.id(t)) === this.comparisonKey(t)) : [];
    const reset = () => {
      this.compared.clear();
      this.notify("分析记录或项目状态已变化，请重新勾选。", true);
    };
    if (this.compared.size && (!ready() || selection(rows).length !== this.compared.size)) reset();
    clear.textContent = "清空选择";
    const picker = document.createElement("select"), preview = document.createElement("section");
    picker.setAttribute("aria-label", "对照所选指标");
    preview.setAttribute("aria-label", "所选指标对照");
    const update = () => {
      const chosen = selection(rows);
      const options = metricOptions(chosen);
      if (!options.some(item => item.key === this.metricKey)) this.metricKey = "";
      const all = document.createElement("option");
      all.value = ""; all.textContent = "全部列 · 可选单项对照";
      picker.replaceChildren(all);
      for (const {label, key, count} of options) {
        const option = document.createElement("option");
        option.value = key; option.textContent = label + " · " + count + "/" + chosen.length;
        picker.append(option);
      }
      picker.value = this.metricKey;
      picker.disabled = !chosen.length;
      preview.replaceChildren();
      const result = metricComparison(chosen, this.metricKey);
      if (result) {
        const note = document.createElement("p"), table = document.createElement("table");
        note.textContent = result.notice;
        const header = table.createTHead().insertRow(), body = table.createTBody();
        for (const label of ["所选任务", "引擎", result.label, "记录口径", "标签与复核项"]) {
          const cell = document.createElement("th"); cell.scope = "col"; cell.textContent = label; header.append(cell);
        }
        for (const {task, engine, value, context, notes} of result.rows) {
          const row = body.insertRow(), link = document.createElement("button");
          link.textContent = this.id(task);
          link.onclick = () => { this.comparison.open = false; this.choose(task); };
          row.insertCell().append(link);
          for (const text of [engine, value, context, notes]) row.insertCell().textContent = String(text ?? "—");
        }
        preview.append(note, table);
      }
      save.textContent = (result ? "导出所选指标 CSV（" : "导出所选 CSV（") + this.compared.size + "）";
      save.disabled = !ready() || !this.compared.size;
      clear.disabled = !this.compared.size;
    };
    picker.onchange = () => { this.metricKey = picker.value; update(); };
    update();
    clear.onclick = () => { this.compared.clear(); this.renderComparison(this.filtered()); };
    save.onclick = async () => {
      if (!this.compared.size || this.collection !== "已回收有分析值") return;
      if (this.loading) { this.notify("请等待任务刷新完成后再导出。", true); return; }
      if (!this.listConfirmed) return;
      const metric = this.metricKey;
      if (metric) {
        // Reconcile the chosen analysis IDs and output identities with current receipts.
        // A changed selection while the GET is in flight is not authorization for a new export.
        const before = new Map(this.compared), revision = this.selectionRevision;
        await this.refresh();
        if (this.closed || revision !== this.selectionRevision || this.metricKey !== metric ||
            !this.comparison.open || before.size !== this.compared.size ||
            [...before].some(([id, key]) => this.compared.get(id) !== key)) return;
      }
      const chosen = selection(this.filtered());
      if (!ready() || chosen.length !== this.compared.size) {
        reset(); this.renderComparison(this.filtered()); return;
      }
      const result = metricComparison(chosen, metric);
      if (metric && !result) return;
      const csv = result ? metricCsv(this.api.project.id, result) : comparisonCsv(this.api.project.id, chosen);
      download(new Blob([csv], {type: "text/csv;charset=utf-8"}), result ? "recorded-metric.csv" : "recorded-analysis.csv");
    };
    bar.append(picker, save, clear);
    this.compareTable.append(bar, preview);
    return update;
  }

  private get comparisonPending(): boolean {
    return this.collection === "已回收有分析值" && !this.listConfirmed;
  }

  private renderComparison(rows: Task[]): void {
    this.compareTable.replaceChildren();
    if (!this.comparison.open) return;
    if (this.comparisonPending) {
      const note = document.createElement("p");
      note.textContent = "已保留筛选和 " + this.compared.size + " 项选择。请刷新任务，核对来源后再导出。";
      const clear = document.createElement("button");
      clear.textContent = "清空选择"; clear.disabled = !this.compared.size;
      clear.onclick = () => { this.compared.clear(); this.renderComparison(this.filtered()); };
      this.compareTable.append(note, clear);
      return;
    }
    const pageSize = 50;
    const pages = Math.max(1, Math.ceil(rows.length / pageSize));
    this.page = Math.min(this.page, pages - 1);
    const table = document.createElement("table");
    const header = table.createTHead().insertRow();
    const page = rows.slice(this.page * pageSize, (this.page + 1) * pageSize);
    const recovery = this.collection === "中断与恢复";
    const exporting = this.collection === "已回收有分析值";
    const update = exporting ? this.comparisonTools(rows) : undefined;
    const children = new Map<string, Task[]>();
    if (recovery) {
      for (const row of this.tasks) {
        const parent = row.lineage?.parent_task_id, calculation = row.lineage?.parent_calculation_id;
        if (!parent || !calculation || parent === this.id(row)) continue;
        const key = JSON.stringify([taskEngine(row), parent, calculation]);
        const relatives = children.get(key) || [];
        relatives.push(row); children.set(key, relatives);
      }
    }
    const progress = page.map(progressReading);
    const showProgress = progress.some(Boolean);
    if (showProgress) table.className = "wb-compare-monitor";
    const progressLabel = progress.some(item => item?.images) ? "后台观察" : "后台受力";
    for (const label of recovery ? ["任务", "引擎", "运行阶段", "中断记录", "下一步核对"] : ["任务", "引擎", "运行阶段", "记录值", ...(showProgress ? [progressLabel] : []),
      "SCF 失败 / 完整帧", "SCF 未确认", "NELM 触限", "最长连续失败", "活动最大力 (eV/Å)", "末帧越界对", "变号帧", "标签与复核项"]) {
      const cell = document.createElement("th"); cell.scope = "col"; cell.textContent = label; header.append(cell);
    }
    const body = table.createTBody();
    for (const [index, t] of page.entries()) {
      const row = body.insertRow(), button = document.createElement("button");
      button.textContent = this.id(t);
      button.onclick = () => { this.comparison.open = false; this.choose(t); };
      const cell = row.insertCell();
      if (update) {
        const box = document.createElement("input");
        box.type = "checkbox"; box.setAttribute("aria-label", "选择分析 " + this.id(t));
        box.disabled = !this.listConfirmed || !this.api.project?.id || this.api.project.availability === "unavailable";
        if (!box.disabled) {
          const key = this.comparisonKey(t);
          box.checked = this.compared.get(this.id(t)) === key;
          box.onchange = () => {
            if (box.checked) this.compared.set(this.id(t), key); else this.compared.delete(this.id(t));
            update();
          };
        }
        cell.append(box);
      }
      cell.append(button);
      if (recovery) {
        const key = JSON.stringify([taskEngine(t), this.id(t), t.calculation_id]);
        const next = children.get(key) || [];
        for (const value of [taskEngine(t) || "—", taskStage(t), interruption(t)])
          row.insertCell().textContent = value;
        const advice = row.insertCell();
        advice.textContent = this.recoveryAdvice(t, next.map(item => this.id(item)));
        if (this.listConfirmed) for (const item of next) advice.append(this.relativeLink(t, item, false));
        continue;
      }
      const obs = t.review?.observations || {};
      const endpoint = t.endpoint_review;
      const recorded = [resultValues(obs)];
      if (Number.isFinite(endpoint?.energy_sigma0_ev) && endpoint.stage !== "frequency")
        recorded.push("评估 E(σ→0) " + endpoint.energy_sigma0_ev + " eV");
      const active = activeReading(endpoint?.assessment_force ?? {});
      const observed = activeReading(obs);
      const activeLabel = observed !== undefined || active === undefined
        ? measurement(observed) : measurement(active) + "（评估）";
      for (const value of [taskEngine(t) || "—", taskStage(t), recorded.filter(Boolean).join(" · ") || "—",
        ...(showProgress ? [progress[index]?.text || "—"] : []),
        Number.isSafeInteger(obs.complete_steps) && obs.complete_steps > 0
          ? measurement(obs.nonconverged_steps) + " / " + measurement(obs.complete_steps) : "—",
        measurement(obs.unknown_scf_steps), measurement(obs.nelm_limit_contacts), measurement(obs.longest_scf_failure_streak),
        activeLabel, measurement(obs.pairs_outside_at_last_frame),
        measurement(obs.projected_x_sign_change_frames), [reviewNotes(t.review), formatEndpointReview(t, true)].filter(Boolean).join(" · ") || "—"])
        row.insertCell().textContent = value;
    }
    const note = document.createElement("p");
    note.textContent = exporting ? comparisonNotice + " 改变筛选会清空选择。" : recovery ? "仅核对本项目记录。点击任务查看详情；未验证磁盘文件、查询队列、创建或提交任务。" : "已记录的分析 · 未重读源文件 · — 表示缺测或不适用。请按相同方法和约束比较。";
    this.compareTable.append(note);
    if (pages > 1) {
      const prev = document.createElement("button"), next = document.createElement("button"), page = document.createElement("span");
      prev.textContent = "上一页"; next.textContent = "下一页"; page.textContent = " " + (this.page + 1) + " / " + pages + " ";
      prev.disabled = this.page === 0; next.disabled = this.page === pages - 1;
      prev.onclick = () => { this.page--; this.renderComparison(rows); };
      next.onclick = () => { this.page++; this.renderComparison(rows); };
      this.compareTable.append(prev, page, next);
    }
    this.compareTable.append(table);
  }

  private replayKey(task: Task): string {
    return JSON.stringify([task.project_root, this.id(task), task.calculation_id, task.review?.analysis_id,
      task.review?.observations?.complete_steps, task.review?.observations?.force_threshold_ev_per_ang,
      task.output_identity?.OUTCAR?.sha256, task.output_identity?.OUTCAR?.bytes]);
  }

  private addReplay(task: Task): void {
    const id = this.id(task), key = this.replayKey(task);
    if (this.playback?.key === key) {
      this.detail.append(this.playback.view);
      return;
    }
    const view = document.createElement("details"), heading = document.createElement("summary");
    heading.textContent = "轨迹回放 · 逐帧诊断";
    const content = document.createElement("div");
    view.append(heading, content); this.detail.append(view);
    this.playback = { key, view };
    let loading = false;
    view.ontoggle = async () => {
      if (!view.open || loading || content.childElementCount) return;
      loading = true;
      content.textContent = "正在读取已保存的帧…";
      try {
        const response = await this.api.get<{task?: Task}>("tasks", id);
        if (this.closed || this.selectedId !== id || this.playback?.view !== view) return;
        const detail = response.task;
        if (!detail || this.replayKey(detail) !== key)
          throw new Error("分析版本或任务已变化，请刷新任务。");
        const stored = detail.review.segments;
        // An explicitly unfinished tail is optional. Never infer missing
        // frames, drop an interior gap or count a partial force block.
        const tail = Array.isArray(stored) ? stored[stored.length - 1]?.frames : undefined;
        const incomplete = Array.isArray(tail) && tail[tail.length - 1]?.complete === false;
        const segments: Task[] = incomplete
          ? [...stored.slice(0, -1), {...stored[stored.length - 1], frames: tail.slice(0, -1)}]
          : stored;
        const object = (item: unknown) => item !== null && typeof item === "object" && !Array.isArray(item);
        if (!Array.isArray(segments) || !segments.every(s => Array.isArray(s?.frames) &&
            s.frames.every((frame: Task) => object(frame) && frame.complete !== false) && (s.bond_history == null ||
              (Array.isArray(s.bond_history) && s.bond_history.every(object)))) ||
            segments.reduce((sum, s) => sum + s.frames.length, 0) !== task.review.observations.complete_steps)
          throw new Error("已保存的帧与摘要不完整，请核对解析记录。");
        this.renderReplay(content, segments, detail.review.observations.force_threshold_ev_per_ang);
        if (incomplete) {
          const note = document.createElement("p");
          note.textContent = "末帧未完整，回放和计数仅使用此前的完整帧。";
          content.append(note);
        }
      } catch (error) {
        content.textContent = errorText(error);
      } finally { loading = false; }
    };
  }

  private renderReplay(content: HTMLElement, segments: Task[], threshold: number): void {
    const frames = segments.flatMap((s, index) => s.frames.map((frame: Task, i: number) => ({
      frame, segment: index + 1, rules: s.bond_history || [],
      gap: i > 0 && Number.isInteger(frame.ionic_iteration) && Number.isInteger(s.frames[i-1].ionic_iteration) &&
        frame.ionic_iteration !== s.frames[i-1].ionic_iteration + 1
    })));
    const slider = document.createElement("input"), prev = document.createElement("button"), next = document.createElement("button");
    const jump = document.createElement("button"), reading = document.createElement("pre"), controls = document.createElement("div");
    controls.className = "wb-toolbar";
    slider.type = "range"; slider.min = "1"; slider.max = String(frames.length);
    slider.setAttribute("aria-label", "完整受力帧");
    reading.setAttribute("aria-live", "polite");
    prev.textContent = "上一帧"; next.textContent = "下一帧"; jump.textContent = "下一处异常";
    const flagged: number[] = [];
    frames.forEach(({frame, rules, gap}, i) => {
      if (gap || frameFlagged(frame, rules)) flagged.push(i);
    });
    jump.disabled = !flagged.length;
    const show = (index: number) => {
      const {frame, segment, rules, gap} = frames[index];
      const label = "段 " + segment + " · 帧 " + (index + 1) + " / " + frames.length;
      slider.value = String(index + 1); slider.setAttribute("aria-valuetext", label);
      prev.disabled = index === 0; next.disabled = index === frames.length - 1;
      reading.textContent = label + (gap ? " · 离子步不连续" : "") +
        (gap || frameFlagged(frame, rules) ? " · 待复核" : "") + "\n" + frameReading(frame, rules);
    };
    slider.oninput = () => show(Number(slider.value) - 1);
    prev.onclick = () => show(Number(slider.value) - 2);
    next.onclick = () => show(Number(slider.value));
    jump.onclick = () => show(flagged.find(index => index >= Number(slider.value)) ?? flagged[0]);
    controls.append(prev, slider, next, jump);
    content.replaceChildren(controls, reading);
    const regional = regionalForceCounts(frames.map(item => item.frame), threshold);
    if (regional) {
      const summary = document.createElement("p");
      summary.textContent = regional;
      content.append(summary);
    }
    show(frames.length - 1);
  }

  private render(): void {
    // Keep the selected task open when its receipt arrives, even though it
    // just left the pending queue.
    this.renderPreparations();
    const selected = this.tasks.find(t => this.id(t) === this.selectedId);
    if (!this.comparisonPending && selected && !matchesCollection(selected, this.collection)) this.collection = "";
    if (this.collection !== "已回收有分析值") this.compared.clear();
    for (const [group, button] of this.collectionFilters) {
      button.textContent = group + " " + this.tasks.filter(t => matchesCollection(t, group)).length;
      button.setAttribute("aria-pressed", String(this.collection === group));
    }
    const rows = this.filtered();
    if (!this.comparisonPending && this.filter.value.trim() && this.selectedId && !rows.some(t => this.id(t) === this.selectedId)) {
      this.selectedId = null;
      this.selectResult(null);
    }
    this.count.textContent = rows.length + " / " + this.tasks.length;
    this.renderComparison(rows);
    // Preserve focus on keyboard activation and unchanged refreshes. Only
    // reuse the elements, never their task data or click handlers.
    const scope = JSON.stringify([this.api.project?.id, this.api.project?.root]);
    const reuse = this.listScope === scope && rows.length === this.list.childElementCount &&
      rows.every((row, i) => (this.list.children[i] as HTMLElement).dataset.taskId === this.id(row));
    this.listScope = scope;
    if (!reuse) this.list.replaceChildren();
    if (!this.tasks.length) { const note = document.createElement("p"); note.textContent = "本项目尚无已登记任务。文件编辑不需要先创建任务。"; this.list.append(note); }
    if (this.tasks.length && !rows.length) {
      const empty = document.createElement("p"); empty.textContent = this.comparisonPending ? "任务列表待刷新。" : "没有匹配的任务。"; this.list.append(empty);
    }
    for (const [index, task] of rows.entries()) {
      const button = reuse ? this.list.children[index] as HTMLButtonElement : document.createElement("button");
      if (!reuse) {
        button.type = "button";
        button.dataset.taskId = this.id(task);
        this.list.append(button);
      }
      const schedulerState = task.scheduler?.state || task.scheduler_observation?.state || task.scheduler_state;
      const listedState = task.backend === "local" ? task.phase || task.local_process_status || task.status :
        schedulerState && !["unknown", "not provided", "n/a", ""].includes(String(schedulerState).trim().toLowerCase()) ? schedulerState : task.status || task.phase;
      const stage = snapshotOnly(task) || listedState === "observed" ? taskStage(task)
        : exitEvidence(task) || jobGroup(task)?.summary || formatStatus(listedState);
      const step = recoveryStep(task);
      let label = `${task.title || this.id(task)} · ${taskEngine(task) || "未提供"} · ${step && !step.bound ? step.label : stage}`;
      if (task.backend !== "local" && task.scheduler?.query_status === "unverified" && !jobGroup(task))
        label += " · 记录身份待核对";
      const alert = analysisAlert(task);
      if (alert) label += " · 已存分析：" + alert;
      if (task.lineage?.parent_task_id && task.title) label += " · 下一轮 " + this.id(task);
      const collection = collectionLabel(task);
      if (collection) label += " · " + collection;
      if (task.selected_artifacts?.length) label += "（按文件）";
      const title = jobGroup(task)?.details || rawValue(listedState) || "";
      const pressed = String(this.id(task) === this.selectedId);
      if (button.textContent !== label) button.textContent = label;
      if (button.title !== title) button.title = title;
      if (button.getAttribute("aria-pressed") !== pressed) button.setAttribute("aria-pressed", pressed);
      button.onclick = () => this.choose(task);
    }
    this.detail.replaceChildren();
    const task = this.tasks.find(item => this.id(item) === this.selectedId);
    this.bindArguments(task);
    if (this.playback && (!task || this.playback.key !== this.replayKey(task)))
      this.playback = undefined;
    if (!task) { this.historyView = undefined; this.outputView = undefined; const note = document.createElement("p"); note.textContent = "选择一项任务查看输入版本、调度器证据、日志、回收和分析。"; this.detail.append(note, this.operationPanel); this.renderOperation(); return; }
    const heading = document.createElement("h2"); heading.textContent = task.title || this.id(task);
    const stages = document.createElement("div"); stages.className = "wb-task-stages";
    this.addFields(stages, [
      ["输入版本", task.input_revision], ["检查", task.check_stale ? "已过期 · 待检查" : formatStatus(task.check?.status || task.check_status), task.check?.status || task.check_status],
      ["运行阶段", taskStage(task), task.phase || task.status], ["解析状态", formatStatus(task.analysis?.status || task.parse_status), task.analysis?.status || task.parse_status],
      ["科学资格", formatStatus(task.scientific_qualification || task.qualification_ceiling || task.qualification), task.scientific_qualification || task.qualification_ceiling || task.qualification]
    ]);
    const toolbar = document.createElement("div"); toolbar.className = "wb-toolbar";
    const unavailable = new Map<string, string[]>();
    const pending = this.operations.get(this.id(task));
    for (const [action, defaultLabel] of actions) {
      const label = action === "reconcile" && exitEvidence(task) ? "核对退出记录" : defaultLabel;
      if (action === "cancel" && task.backend === "local") continue;
      const button = document.createElement("button"); button.textContent = label;
      const unavailableSource = (this.listError || this.api.project?.availability === "unavailable") &&
        ["submit", "cancel", "recover"].includes(action);
      const unknownReceipt = this.receiptsUnavailable && ["submit", "cancel", "recover"].includes(action);
      const reason = unknownReceipt ? "操作回执暂不可用，请先刷新，勿重复发起。" : unavailableSource ? "任务来源暂不可用，请刷新后核对。" : pending?.pending ? `正在${pending.label}，完成后可继续操作。` : taskActionReason(task, action);
      button.disabled = !!reason; if (reason) button.title = reason;
      button.setAttribute("aria-busy", String(pending?.pending && pending.label === label));
      if (pending?.pending && pending.label === label) button.textContent = `${label}中…`;
      if (reason && !pending?.pending) unavailable.set(reason, [...(unavailable.get(reason) || []), label]);
      if (action === "cancel") button.className = "wb-danger";
      if (action === "submit" && task.checked_version && task.can_submit === true) {
        const preview = document.createElement("button");
        preview.textContent = pending?.pending && pending.label === "提交预览" ? "预览中…" : "预览提交";
        preview.title = reason || "检查当前计划但不提交。远端输入依赖可能需要核验。";
        preview.disabled = !!reason;
        preview.onclick = () => void this.act(task, action, true);
        toolbar.append(preview);
      }
      button.onclick = () => void this.act(task, action); toolbar.append(button);
      if (action === "collect" && task.can_choose_artifacts) {
        const choose = document.createElement("button");
        choose.textContent = "按文件回收";
        choose.disabled = !!reason || !this.listConfirmed || this.api.project?.availability === "unavailable";
        choose.title = reason || "仅取勾选的输出文件，不改变默认回收范围。";
        choose.onclick = () => void this.chooseArtifacts(task);
        toolbar.append(choose);
      }
    }
    if (this.structurePair(task)) {
      const compare = document.createElement("button"); compare.textContent = "对照输入与回收结构";
      compare.disabled = !this.listConfirmed || this.api.project.availability === "unavailable";
      compare.onclick = () => void this.compareStructures(task);
      toolbar.append(compare);
    }
    const source = sealedInput(task, this.api.project?.root);
    if (source) {
      const copy = document.createElement("button"); copy.textContent = "复制输入为新文件";
      copy.title = "核对原输入，编辑并对照另存，不运行或提交。";
      copy.disabled = !this.listConfirmed || this.api.project.availability === "unavailable";
      copy.onclick = () => void this.copyInput(task, source);
      toolbar.append(copy);
    }
    const actionReasons = document.createElement("div"); actionReasons.className = "wb-task-action-reasons";
    for (const [reason, labels] of unavailable) { const note = document.createElement("p"); note.textContent = `${labels.join("、")}：${reason}`; actionReasons.append(note); }
    const observation = task.scheduler || task.scheduler_observation || task.observation || {};
    const local = task.backend === "local";
    const scheduler = document.createElement("section"); const schedulerTitle = document.createElement("h3"); schedulerTitle.textContent = local ? "本机运行记录" : "真实调度器观察"; scheduler.append(schedulerTitle);
    const queryDiagnostics = observation.diagnostics || observation.query_errors || observation.source_errors || observation.errors || observation.error || task.diagnostics;
    const observationNotice = document.createElement("p"); observationNotice.className = "wb-scheduler-notice";
    if (observation.query_status === "failed") observationNotice.textContent = "本次 Slurm 查询失败，暂未取得有效状态。";
    else if (observation.query_status === "not_observed") observationNotice.textContent = "尚未查询该作业的调度器状态。点击“查询状态”读取。";
    else if (observation.query_status === "unverified" || observation.identity_verified === false) observationNotice.textContent = "已读到调度器记录，尚未核实是否属于本次计算；回收、取消等操作仍按原任务条件限制。";
    else if (["unknown", "not provided", ""].includes(String(observation.state || observation.scheduler_state || task.scheduler_state || "").toLowerCase()) && (observation.job_id || task.job_id)) observationNotice.textContent = "尚未取得该作业的有效调度器状态。";
    if (queryDiagnostics && formatDiagnostic(queryDiagnostics) !== "未提供") observationNotice.textContent += ` ${formatDiagnostic(queryDiagnostics)}`;
    if (!local && observationNotice.textContent) scheduler.append(observationNotice);
    const group = jobGroup(task);
    if (group) {
      this.addFields(scheduler, [["成员状态", group.summary], ["逐项作业记录", group.details]]);
      const first = document.createElement("h4"); first.textContent = "首项作业记录（非整组）"; scheduler.append(first);
    }
    const schedulerFields: [string, unknown, unknown?][] = local ? [
      ["本机运行标识", task.local_run_id],
      ["进程状态", formatStatus(task.local_process_status), task.local_process_status],
      ["退出确认", task.local_terminal_confirmed ? "已确认退出" : task.local_run_id ? "尚未确认退出" : "未提供"],
      ["最近监控成功时间", formatLocalTime(task.monitor?.last_success_at), task.monitor?.last_success_at],
      ["监控服务", formatMonitor(task.monitor), task.monitor],
      ["申请资源", observation.requested || task.resources],
      ["退出码", task.exit_code], ["程序进度及来源", task.progress],
      ["查询 / 失败诊断", formatDiagnostic(task.failure || task.diagnostics || task.monitor?.error)]
    ] : [
      ["集群 / 作业号", [observation.cluster || task.cluster, observation.job_id || task.job_id].map(missing).join(" / ")],
      ["状态 / 原因", [observation.state === "observed" ? "无实时调度采样" : formatStatus(observation.state || observation.scheduler_state || task.scheduler_state), observation.reason].map(missing).join(" / "), { state: observation.state || observation.scheduler_state || task.scheduler_state, reason: observation.reason }],
      ["来源 / 采样时间", [formatSource(observation.source), formatLocalTime(observation.observed_at || observation.updated_at)].join(" / "), { source: observation.source, observed_at: observation.observed_at || observation.updated_at }],
      ["观察活性", observation.stale ? "已过期（保留上次观察）" : observation.stale === false ? "按最近采样记录" : "未提供"],
      ["监控服务 / 期限", formatMonitor(task.monitor), task.monitor],
      ["分区 / 节点", [observation.partition, observation.nodes || observation.node_list].map(missing).join(" / ")],
      ["申请资源", observation.requested || observation.requested_resources || task.resources],
      ["已分配资源", observation.allocated || observation.allocated_resources],
      ["已观测用量", observation.used || observation.usage || observation.observed_usage],
      ["提交 / 开始 / 结束时间", [observation.submit_time, observation.start_time, observation.end_time].map(formatLocalTime).join(" / "), { submit_time: observation.submit_time, start_time: observation.start_time, end_time: observation.end_time }],
      ["运行时长 / 时限", [formatDuration(observation.elapsed ?? observation.run_time), formatDuration(observation.time_limit)].join(" / "), { elapsed: observation.elapsed ?? observation.run_time, time_limit: observation.time_limit }],
      ["退出码", observation.exit_code], ["程序进度及来源", task.progress || observation.progress],
      ["查询 / 失败诊断", formatDiagnostic(task.failure || task.diagnostics || observation.error || queryDiagnostics), task.failure || task.diagnostics || observation.error || queryDiagnostics]
    ];
    const progress = progressReading(task);
    if (progress) schedulerFields.push([progress.images ? "逐图像进度" : "OUTCAR 受力", progress.text, task.scientific_progress ?? task.progress]);
    const absentField = ([label, value]: [string, unknown, unknown?]) => {
      const displayed = /资源|用量/.test(label) ? formatResource(value) : missing(value);
      return /^未提供(?:\s*\/\s*未提供)*$/.test(displayed);
    };
    this.addFields(scheduler, schedulerFields.filter(field => !absentField(field)));
    if (progress?.images) {
      const band = document.createElement("details"), title = document.createElement("summary");
      title.textContent = "查看各中间图像的步数和异常";
      band.append(title);
      this.addFields(band, progress.images);
      scheduler.append(band);
    }
    const unavailableFields = schedulerFields.filter(absentField);
    if (unavailableFields.length) {
      const unavailableDetails = document.createElement("details"), unavailableSummary = document.createElement("summary");
      unavailableSummary.textContent = `本次尚无数据的字段（${unavailableFields.length} 项）`;
      const unavailableNote = document.createElement("p"); unavailableNote.textContent = "任务记录尚未提供这些值。缺失值不表示 0 或运行成功。";
      unavailableDetails.append(unavailableSummary, unavailableNote); this.addFields(unavailableDetails, unavailableFields); scheduler.append(unavailableDetails);
    }
    const logs = document.createElement("section"); const logsTitle = document.createElement("h3"); logsTitle.textContent = "日志与产物";
    const logRecord = task.logs && typeof task.logs === "object" ? task.logs : {};
    const logText = document.createElement("pre"); logText.textContent = missing(logRecord.text ?? logRecord.log_tail ?? (typeof task.logs === "string" ? task.logs : task.log_tail));
    const lastLogRead = this.logReads.get(this.id(task));
    if (logText.textContent === "未提供" && lastLogRead?.label === "读取日志" && !lastLogRead.pending) {
      const envelope = lastLogRead.envelope, outcome = envelope.result || {};
      if ([envelope.status, outcome.status].some(status => ["blocked", "failed", "error", "unknown"].includes(String(status)))) {
        logText.textContent = `本次日志读取失败：${formatDiagnostic([envelope.error, outcome.blockers, outcome.error, outcome.diagnostics])}`;
      }
    }
    const logDetails = document.createElement("details"), logSummary = document.createElement("summary"); logSummary.textContent = "日志来源"; logDetails.append(logSummary);
    this.addFields(logDetails, [
      ["来源", local && logRecord.source === "remote_file_tail" ? "本机日志末尾" : formatSource(logRecord.source), logRecord.source], ["采样时间", formatLocalTime(logRecord.observed_at), logRecord.observed_at],
      ["显示范围", logRecord.truncated === true ? "仅显示日志末尾" : logRecord.truncated === false ? "完整日志" : "未提供"],
    ]);
    const artifactText = document.createElement("pre"); artifactText.textContent = JSON.stringify(task.artifacts || task.outputs || [], null, 2);
    logs.append(logsTitle, logText, logDetails, artifactText);
    const blockers = document.createElement("pre"); blockers.textContent = [...(task.blockers || []), ...(task.configuration_blockers || [])].join("\n"); blockers.hidden = !blockers.textContent;
    const headline = document.createElement("p"); headline.className = "wb-task-headline";
    const jobId = observation.job_id || task.job_id;
    headline.textContent = snapshotOnly(task) ? "VASP · 文件快照" :
      local ? `本机运行 · ${formatStatus(task.phase || task.local_process_status || task.status)}` :
      exitEvidence(task) || (group ? `作业组 · ${group.summary} · ${formatLocalTime(observation.observed_at || observation.updated_at)}` :
      observation.state === "observed" && task.scheduler_terminal_confirmed ? `已确认调度终态 · ${taskStage(task)} · 作业 ${missing(jobId)}` :
      !jobId ? formatStatus(task.phase || task.status) :
      `${formatStatus(observation.state || observation.scheduler_state || task.scheduler_state || task.phase || task.status)} · 作业 ${missing(jobId)} · ${formatLocalTime(observation.observed_at || observation.updated_at)}${observation.query_status === "unverified" ? " · 记录身份待核对" : ""}`);
    const nextStep = this.listConfirmed && !this.receiptsUnavailable &&
      this.api.project?.availability !== "unavailable" && !pending?.pending && recoveryStep(task);
    if (nextStep) {
      const label = nextStep.bound ? "已绑定 · " + headline.textContent : nextStep.label;
      headline.textContent = `下一轮 ${this.id(task)} · ${label}。${nextStep.guide}`;
    }
    const alert = analysisAlert(task);
    if (alert) headline.textContent += " · 已存分析：" + alert;
    const stageDetails = document.createElement("details"), stageSummary = document.createElement("summary"); stageSummary.textContent = "输入、运行阶段与科学资格"; stageDetails.append(stageSummary, stages, blockers);
    const provenance = document.createElement("details"), provenanceSummary = document.createElement("summary"); provenanceSummary.textContent = "计算标识与输入版本详情";
    const provenanceText = document.createElement("pre"); provenanceText.textContent = JSON.stringify({ calculation_id: task.calculation_id || task.run_id, input_revision: task.input_revision, input_files: task.input_files || task.input_hashes }, null, 2); provenance.append(provenanceSummary, provenanceText);
    this.detail.append(heading, headline);
    const endpoint = formatEndpointReview(task);
    if (endpoint) { const p = document.createElement("p"); p.textContent = endpoint; this.detail.append(p); }
    if (task.review) {
      const notes = document.createElement("p"); notes.textContent = reviewNotes(task.review);
      this.detail.append(notes);
      const values = resultValues(task.review.observations || {});
      if (values) { const p = document.createElement("p"); p.textContent = values; this.detail.append(p); }
      if (task.review.analysis_id && task.review.observations?.complete_steps > 0) this.addReplay(task);
    }
    this.detail.append(toolbar, this.operationPanel, actionReasons);
    if (task.task_card?.failure_codes?.length) {
      const note = document.createElement("p");
      note.textContent = "已记录的故障：" + formatDiagnostic(task.task_card.failure_codes);
      this.detail.append(note);
    }
    const recovery = this.recoveryWarning(task);
    if (recovery) {
      const note = document.createElement("p");
      note.setAttribute("role", "status"); note.textContent = recovery; this.detail.append(note);
    }
    this.addRelatives(task);
    if (task.selected_artifacts?.length) {
      const selected = document.createElement("p"), missing = missingSelected(task);
      selected.textContent = "按文件回收 · 本次已核验 " + (task.selected_artifacts.length - missing.length) +
        " / " + task.selected_artifacts.length + " 个所选文件。未选择的文件未核验。" +
        (missing.length ? "所选文件无回执：" + missing.join("、") : "");
      this.detail.append(selected);
    }
    this.addOutputs(task);
    this.detail.append(scheduler, stageDetails, provenance, logs, this.taskHistory(task));
    this.renderOperation();
  }

  private taskHistory(task: Task): HTMLDetailsElement {
    const project = this.api.project, id = this.id(task);
    const key = JSON.stringify([project?.id, project?.root, this.runKey(task), task.task_record_ref, task.event_id]);
    if (task.event_id && !task.stale && this.historyView?.key === key) return this.historyView.node;
    const node = document.createElement("details"), title = document.createElement("summary");
    title.textContent = "任务历史与输入 / 输出来源";
    const text = document.createElement("pre");
    node.append(title, text);
    if (task.stale) {
      this.historyView = undefined;
      text.textContent = "当前任务未核实，请刷新后查看历史。";
      return node;
    }
    this.historyView = { key, node };
    let pending = false, loaded = false;
    node.ontoggle = async () => {
      if (!node.open || pending || loaded || this.historyView?.node !== node) return;
      pending = true;
      text.textContent = "正在读取任务历史…";
      try {
        const result = await this.api.get<Task>("tasks", id + "/history");
        if (this.closed || this.historyView?.node !== node) return;
        const events: Task[] = result.events;
        if (result.task_id !== id || (task.task_record_ref && result.task_record_ref !== task.task_record_ref) ||
            !Array.isArray(events) || events.some(event => !event || (event.task_id && event.task_id !== id)))
          throw new Error("任务历史与当前记录不一致，请刷新后核对。");
        const latest = events[events.length - 1]?.event_id;
        const lines = events.slice(-6).reverse().map(event => {
          const when = Number(event.recorded_at_ns || event.event_recorded_at_ns) / 1e6;
          const time = new Date(when);
          // Native events are deltas; older records can contain the fields directly.
          // Never borrow a job, terminal flag or exit code from a different event.
          const changes = Array.isArray(event.changes) ? event.changes : [];
          const field = (key: string) => event[key] ?? changes.find((item: Task) =>
            item?.path?.length === 1 && item.path[0] === key)?.value;
          const jobs = field("job_ids");
          const conflicts = field("scheduler_exit_conflicts");
          const conflict = conflicts && typeof conflicts === "object" && !Array.isArray(conflicts)
            ? exitEvidence({job_ids: Object.keys(conflicts).slice(0, 4), scheduler_exit_conflicts: conflicts}) : "";
          let action = actions.find(([name]) => name === event.action)?.[1] || event.action;
          let status = formatStatus(event.status);
          if (conflict) {
            if (event.action === "reconcile") action = "核对退出记录";
            status = conflict;
          } else if (event.status === "observed" || (event.action === "reconcile" && event.status === "completed")) {
            // A successful query is not itself a successful allocation.
            if (event.action === "reconcile") action = "核对作业";
            const stage = field("lifecycle_stage");
            status = field("scheduler_terminal_confirmed") === true &&
              ["failed", "completed", "timeout", "cancelled"].includes(stage)
              ? "调度终态 · " + formatStatus(stage) : "已观测 · 此条未记录终态结论";
          }
          return [
            task.event_id && latest === task.event_id && event.event_id === latest ? "当前记录" : "历史",
            Number.isFinite(time.valueOf()) ? formatLocalTime(time.toISOString()) : "",
            action, status,
            !conflict && Array.isArray(jobs) && jobs.length ? "作业 " + jobs.slice(0, 4).join("、") +
              (jobs.length > 4 ? " 等 " + jobs.length + " 项" : "") : ""
          ].filter(Boolean).join(" · ");
        });
        const notice = task.event_id && latest && task.event_id !== latest ? "历史与列表版本不同，请刷新核对。\n" : "";
        text.textContent = notice + (lines.length ? "最近 " + lines.length + " 条变更 · 只读\n" + lines.join("\n") : "暂无历史记录。");
        const raw = document.createElement("details"), summary = document.createElement("summary");
        summary.textContent = "原始变更记录 · " + events.length + " / " + (result.total ?? events.length);
        raw.append(summary);
        raw.ontoggle = () => {
          if (!raw.open || raw.childElementCount !== 1) return;
          const pre = document.createElement("pre"); pre.textContent = JSON.stringify(result, null, 2); raw.append(pre);
        };
        node.append(raw);
        loaded = true;
      } catch (error) { text.textContent = errorText(error); }
      finally { pending = false; }
    };
    return node;
  }

  private linked(parent: Task, child: Task): boolean {
    return !!parent.calculation_id && parent.calculation_id === child.lineage?.parent_calculation_id &&
      this.id(parent) === child.lineage.parent_task_id && taskEngine(parent) === taskEngine(child);
  }

  private addRelatives(task: Task): void {
    if (!this.listConfirmed) return;
    for (const row of this.tasks) {
      if (!this.id(row) || this.id(row) === this.id(task)) continue;
      if (this.linked(row, task)) this.detail.append(this.relativeLink(row, task, true));
      else if (this.linked(task, row)) this.detail.append(this.relativeLink(task, row, false));
    }
  }

  private relativeLink(parent: Task, child: Task, back: boolean): HTMLButtonElement {
    const button = document.createElement("button");
    const mode = child.lineage.recovery_mode;
    const input = mode === "original" ? "原始输入" : mode === "final_geometry" ? "最终结构" : "恢复";
    const row = back ? parent : child;
    button.type = "button";
    button.textContent = [back ? "返回来源任务" : "打开下一轮", input, this.id(row), recoveryStep(row)?.label || taskStage(row)].join(" · ");
    button.disabled = this.api.project?.availability === "unavailable";
    button.onclick = async () => {
      const revision = ++this.selectionRevision;
      const origin = !back && this.collection === "中断与恢复" ? {
        parent: this.runKey(parent), childCalculation: child.calculation_id, filter: this.filter.value,
        page: this.page, open: this.comparison.open
      } : undefined;
      await this.refresh();
      if (this.closed || revision !== this.selectionRevision || !this.listConfirmed ||
          this.api.project?.availability === "unavailable") return;
      // A restored project can reuse task IDs. Re-resolve both ends, not just the clicked ID.
      const from = this.tasks.find(t => this.id(t) === this.id(parent));
      const next = this.tasks.find(t => this.id(t) === this.id(child));
      if (!from || !next || !this.linked(from, next) || next.lineage.recovery_mode !== mode ||
          this.runKey(from) !== this.runKey(parent) || this.runKey(next) !== this.runKey(child)) {
        const selected = back ? child : parent, current = back ? next : from;
        if (this.selectedId === this.id(selected) && current && this.runKey(current) !== this.runKey(selected)) {
          this.selectedId = null;
          this.selectResult(null);
          this.render();
        }
        this.notify("来源或下一轮任务已变化，未跳转。请重新核对。", true);
        return;
      }
      const saved = this.recoveryOrigin;
      // Explicit preparation changes checked_version, not the child's calculation.
      // Keep the return filter only for that same child; the click still checks both full versions above.
      const restore = back && saved?.parent === this.runKey(from) && next.calculation_id &&
        saved.childCalculation === next.calculation_id ? saved : undefined;
      this.collection = restore ? "中断与恢复" : "";
      this.filter.value = restore?.filter || "";
      this.page = restore?.page || 0;
      this.comparison.open = !!restore?.open;
      this.compared.clear();
      if (restore && !this.filtered().includes(from)) {
        this.collection = ""; this.filter.value = ""; this.page = 0; this.comparison.open = false;
      }
      this.choose(back ? from : next, origin);
    };
    return button;
  }

  private structurePair(task: Task) {
    const root = this.api.project?.root;
    if (!root || !task.calculation_id || task.engine !== "vasp" ||
        task.project_root !== root || !["collected", "local_import"].includes(task.output_origin)) return;
    const file = (folder: unknown, name: string, sha: unknown) => {
      if (typeof folder !== "string" || !folder.startsWith(root + "/") ||
          typeof sha !== "string" || !/^[0-9a-f]{64}$/.test(sha)) return;
      const path = folder.slice(root.length + 1) + "/" + name;
      if (validRelative(path)) return { path, sha };
    };
    const context = task.context;
    const first = file(context?.local_bundle_dir || context?.workdir, "POSCAR",
      (task.input_files || task.input_identity)?.POSCAR?.sha256);
    const last = file(context?.workdir, "CONTCAR", task.output_identity?.CONTCAR?.sha256);
    if (first && last) return { first, last, run: this.runKey(task), origin: task.output_origin };
  }

  private async compareStructures(task: Task): Promise<void> {
    const pair = this.structurePair(task);
    if (!pair || this.artifactDialog) return;
    const key = this.id(task), revision = this.selectionRevision;
    const dialog = document.createElement("dialog"), title = document.createElement("h3");
    dialog.className = "wb-export-dialog";
    title.textContent = "输入与回收结构 · " + key;
    dialog.setAttribute("aria-label", title.textContent);
    const note = document.createElement("p"), close = document.createElement("button");
    note.textContent = "正在核对两份结构与当前计算记录…";
    close.textContent = "关闭对照"; close.onclick = () => dialog.close();
    dialog.onclose = () => { dialog.remove(); if (this.artifactDialog === dialog) this.artifactDialog = undefined; };
    dialog.append(title, note, close);
    this.artifactDialog = dialog; this.host.append(dialog); dialog.showModal();
    try {
      const read = async ({path, sha}: {path: string; sha: string}) => {
        const row = await this.api.get<Structure>("structures", path);
        if (row.path !== path || row.source_sha256 !== sha || row.engine !== "vasp")
          throw new Error(path + " 与任务登记版本不符，请核对原文件。");
        return row;
      };
      const [first, last] = await Promise.all([read(pair.first), read(pair.last)]);
      if (!dialog.open) return;
      const current = (await this.api.get<{task: Task}>("tasks", key)).task;
      if (!dialog.open) return;
      const matches = (row?: Task) => row && this.id(row) === key &&
        JSON.stringify(this.structurePair(row)) === JSON.stringify(pair);
      if (this.closed || revision !== this.selectionRevision || !this.listConfirmed || this.selectedId !== key ||
          !matches(current) || !matches(this.tasks.find(row => this.id(row) === key)))
        throw new Error("任务已变化，未展示旧版本，请刷新。");
      note.textContent = "已核验 · " + task.calculation_id + " · " + first.path + " → " + last.path +
        " · 原子数 " + first.symbols.length + " → " + last.symbols.length;
      const evidence = document.createElement("p");
      const review = current.review;
      const observed = review?.analysis_id && review.observations;
      const force = observed && (Number.isFinite(observed.max_force_ev_per_ang) || activeReading(observed) !== undefined)
        ? resultValues(observed) : "";
      evidence.textContent = ["回收结构不代表收敛。以下为单独记录，并非该结构的逐原子受力。",
        reviewNotes(review), force, progressReading(current)?.text || (!force && "无已核对受力记录")].filter(Boolean).join(" · ");
      dialog.append(evidence);
      const result = compareSites(first, last);
      const summary = document.createElement("p");
      summary.textContent = result.note;
      dialog.append(summary);
      if (!result.rows.length) return;
      const table = document.createElement("table"), wrap = document.createElement("div");
      wrap.className = "wb-review-table"; wrap.append(table);
      const head = table.createTHead().insertRow();
      for (const label of ["原子序号", "输入 XYZ (Å)", "回收 XYZ (Å)", "坐标差模 (Å) ↓"]) {
        const cell = document.createElement("th"); cell.textContent = label; head.append(cell);
      }
      const body = table.createTBody(), prev = document.createElement("button"), next = document.createElement("button");
      const page = document.createElement("span");
      prev.textContent = "上一页"; next.textContent = "下一页";
      const show = (start: number) => {
        body.replaceChildren();
        for (const row of result.rows.slice(start, start + 50)) {
          const line = body.insertRow();
          for (const value of [row.site, row.before.join("  "), row.after.join("  "), measurement(row.distance)])
            line.insertCell().textContent = value;
        }
        wrap.scrollTop = 0;
        page.textContent = (start + 1) + "–" + Math.min(start + 50, result.rows.length) + " / " + result.rows.length;
        prev.disabled = !start; next.disabled = start + 50 >= result.rows.length;
        prev.onclick = () => show(start - 50); next.onclick = () => show(start + 50);
      };
      show(0); dialog.append(wrap);
      if (result.rows.length > 50) dialog.append(prev, next, page);
    } catch (error) { note.textContent = "结构对照不可用 · " + errorText(error); }
  }

  private async copyInput(task: Task, source: NonNullable<ReturnType<typeof sealedInput>>): Promise<void> {
    if (this.artifactDialog) return;
    const revision = this.selectionRevision, key = this.id(task), run = this.runKey(task);
    const current = () => {
      const row = this.tasks.find(item => this.id(item) === key);
      return !this.closed && revision === this.selectionRevision && this.listConfirmed &&
        this.api.project.availability !== "unavailable" && this.selectedId === key && row &&
        this.runKey(row) === run && sealedInput(row, this.api.project.root)?.sha === source.sha;
    };
    const dialog = document.createElement("dialog"), title = document.createElement("h3");
    const note = document.createElement("p"), cancel = document.createElement("button");
    title.textContent = "复制输入 · " + key;
    dialog.setAttribute("aria-label", title.textContent);
    note.textContent = "正在核对任务登记的输入版本…";
    cancel.textContent = "取消"; cancel.onclick = () => dialog.close();
    dialog.onclose = () => { dialog.remove(); if (this.artifactDialog === dialog) this.artifactDialog = undefined; };
    dialog.append(title, note, cancel);
    this.artifactDialog = dialog; this.host.append(dialog); dialog.showModal();
    try {
      const file = await this.api.request<Task>(this.api.url("contents", source.path) + "?content=1&format=text");
      if (!dialog.open) return;
      if (!current() || file.path !== source.path || file.hash !== source.sha ||
          file.format !== "text" || typeof file.content !== "string")
        throw new Error("任务或封存输入与登记版本不符，未复制。请刷新核对。");
      note.textContent = "只保存单个输入文件。请核对文内检查点、外部引用和资源设置；不复制依赖、调度参数或任务身份，不运行。";
      const compare = document.createElement("div"), change = document.createElement("p");
      compare.className = "wb-diff";
      const editor = (label: string, readOnly: boolean) => {
        const field = document.createElement("label"), text = document.createElement("textarea");
        field.textContent = label; text.spellcheck = false; text.readOnly = readOnly;
        text.value = file.content;
        field.append(text); compare.append(field); return text;
      };
      const old = editor(source.path + " · SHA-256 " + source.sha, true);
      const draft = editor("新输入草稿", false);
      const refs = document.createElement("pre");
      refs.className = "wb-collected-preview";
      const lines = old.value.split("\n");
      const preview = () => {
        const next = draft.value.split("\n");
        const linked = next.filter(line => source.engine === "gaussian" ?
          /^\s*(?:%\s*(?:oldchk|chk|rwf|int|d2e)\s*=|@)/i.test(line) :
          /^\s*(?:%(?:moinp|base)\b|\*\s*xyzfile\b)|\.(?:gbw|xyz|hess|engrad)\b/i.test(line));
        refs.hidden = !linked.length;
        refs.textContent = linked.length ? "以下引用未随稿复制或改名，运行前请确认不会覆盖旧输出或误读旧文件：\n" + linked.join("\n") : "";
        let i = 0;
        while (i < lines.length && lines[i] === next[i]) i++;
        change.textContent = i === lines.length && i === next.length ? "文本相同" :
          "首处差异：第 " + (i + 1) + " 行 · 原 " + lines.length + " 行 → 新 " + next.length + " 行";
      };
      draft.oninput = preview; preview();
      const dest = document.createElement("input"), save = document.createElement("button");
      dest.setAttribute("aria-label", "新输入相对路径"); dest.value = source.name.replace(/\.[^.]+$/, "-copy$&");
      save.textContent = "另存并填入新任务";
      const status = document.createElement("p"); status.setAttribute("role", "status");
      dialog.append(compare, change, refs, dest, save, status);
      save.onclick = async () => {
        if (save.disabled || !dialog.open) return;
        const path = dest.value.trim();
        if (!current()) { status.textContent = "任务已变化，未保存。请刷新核对。"; return; }
        if (!source.extension.test(path) || !validRelative(path) || !draft.value.trim()) {
          status.textContent = "请填写有效的新输入相对路径和内容，保留引擎对应扩展名。"; return;
        }
        const scope = JSON.stringify(["prepare", source.engine, path]);
        const args = scope === this.preparationScope ? this.preparationEditor.value : this.argumentDrafts.get(scope);
        if (args?.trim() && args.trim() !== "{}") {
          status.textContent = "此路径已有准备参数草稿，请换用新路径。"; return;
        }
        save.disabled = cancel.disabled = dest.disabled = draft.disabled = true;
        dialog.oncancel = event => event.preventDefault();
        try {
          const receipt = await this.api.request<Task>(this.api.url("contents", path), "PUT", {
            type: "file", format: "text", base_sha256: null,
            content: draft.value === old.value ? file.content :
              file.content.includes("\r\n") && !/(?:^|[^\r])\n/.test(file.content) ? draft.value.replace(/\n/g, "\r\n") : draft.value
          });
          if (!dialog.open) return;
          if (receipt.path !== path || !receipt.saved || receipt.external_change_detected ||
              receipt.recording_status === "pending" || !current()) {
            status.textContent = "写入后版本或任务待核对，请检查 " + path + "，未填入新任务。";
            return;
          }
          dialog.close();
          this.selectInput(path); this.createPanel.open = true;
          this.input.focus();
          this.notify("已从 " + key + " 另存 " + path + "，已填入新任务，尚未检查或运行。");
        } catch (error) {
          status.textContent = "未确认另存，不覆盖已有文件。请检查路径。 " + errorText(error);
        } finally {
          save.disabled = cancel.disabled = dest.disabled = draft.disabled = false;
          dialog.oncancel = null;
        }
      };
    } catch (error) { note.textContent = errorText(error); }
  }

  private async chooseArtifacts(task: Task): Promise<void> {
    if (this.artifactDialog) return;
    const revision = this.selectionRevision, run = this.runKey(task), key = this.id(task);
    const draft = this.argumentsEditor.value;
    const dialog = document.createElement("dialog"), title = document.createElement("h3");
    title.textContent = "按文件回收 · " + key;
    dialog.setAttribute("aria-label", title.textContent);
    const note = document.createElement("p"), choices = document.createElement("div");
    note.textContent = "正在读取已登记任务的引擎范围…";
    choices.style.maxHeight = "45vh"; choices.style.overflow = "auto";
    const cancel = document.createElement("button"), accept = document.createElement("button");
    cancel.textContent = "取消"; cancel.onclick = () => dialog.close();
    accept.textContent = "仅回收勾选项"; accept.disabled = true;
    dialog.onclose = () => { dialog.remove(); if (this.artifactDialog === dialog) this.artifactDialog = undefined; };
    dialog.append(title, note, choices, cancel, accept);
    this.artifactDialog = dialog; this.host.append(dialog); dialog.showModal();
    try {
      const args = this.arguments();
      if ("artifact_names" in args || "collect_arguments" in args)
        throw new Error("已有高级回收范围。请使用原“回收”按钮，或清除该参数后再选择。");
      const detail = (await this.api.get<{ task: Task }>("tasks", key)).task;
      if (!dialog.open) return;
      if (!detail?.can_choose_artifacts || this.runKey(detail) !== run || !detail.collection_candidates?.length)
        throw new Error("任务状态已变化或没有可选文件。请刷新后核对。");
      note.textContent = "这是引擎允许的文件名，不代表远端已有文件。只回收勾选项，不包括其他输出。";
      const selected = new Set<string>();
      for (const name of detail.collection_candidates) {
        const label = document.createElement("label"), box = document.createElement("input");
        label.style.display = "block"; box.type = "checkbox";
        box.onchange = () => {
          if (box.checked) selected.add(name); else selected.delete(name);
          accept.disabled = !selected.size;
          accept.textContent = "仅回收勾选项 " + selected.size;
        };
        label.append(box, document.createTextNode(name)); choices.append(label);
      }
      accept.onclick = () => {
        if (!selected.size || !dialog.open || accept.disabled) return;
        accept.disabled = true; dialog.close();
        const current = this.tasks.find(row => this.id(row) === key);
        if (this.closed || revision !== this.selectionRevision || draft !== this.argumentsEditor.value ||
            this.selectedId !== key || !current?.can_choose_artifacts || this.runKey(current) !== run) {
          this.notify("任务或参数已变化，未回收。请重新选择。", true); return;
        }
        void this.act(current, "collect", false, [...selected]);
      };
    } catch (error) { note.textContent = errorText(error); }
  }

  private addOutputs(task: Task): void {
    const entries = Object.entries<Task>(task.output_identity || {});
    if (!entries.length || !["collected", "local_import"].includes(task.output_origin)) {
      this.outputView = undefined;
      return;
    }
    const key = JSON.stringify([this.id(task), task.calculation_id, task.output_origin, entries]);
    if (this.outputView?.key === key) { this.detail.append(this.outputView.node); return; }
    const node = document.createElement("section"), toolbar = document.createElement("div");
    const note = document.createElement("p"), preview = document.createElement("pre");
    preview.className = "wb-collected-preview";
    note.textContent = "结果文件 · 按回执核验。查看仅显示文本末尾，下载为完整文件。";
    toolbar.className = "wb-toolbar";
    let selection = 0;
    for (const [name, fact] of entries) {
      if (!fact || !/^[a-f0-9]{64}$/i.test(fact.sha256) || !Number.isSafeInteger(fact.bytes)) continue;
      const button = document.createElement("button");
      const url = () => this.api.url("tasks", this.id(task) + "/outputs/" + name) +
        "?sha256=" + fact.sha256 + "&calculation_id=" + encodeURIComponent(task.calculation_id || "");
      button.textContent = "查看 " + name;
      button.title = fact.bytes + " B · " + fact.sha256;
      button.onclick = async () => {
        const current = ++selection;
        preview.textContent = "正在核验 " + name + "…";
        try {
          const result = await this.api.request<Task>(url());
          if (this.closed || this.outputView?.node !== node || selection !== current) return;
          if (result.sha256 !== fact.sha256 || result.bytes !== fact.bytes || typeof result.text !== "string")
            throw new Error("产物身份不一致");
          preview.textContent = name + " · 已核验" + (result.truncated ? " · 仅末尾" : "") + "\n" +
            (result.text || "（空文件）");
        } catch (error) {
          if (this.closed || this.outputView?.node !== node || selection !== current) return;
          const code = (error as {status?: number})?.status;
          preview.textContent = name + " · " + (code === 409 ? "任务或文件已变化，请刷新后核对。" :
            code === 413 ? "文件过大，无法预览。" : "无法读取或不是可预览的文本。请检查本地产物与回执。");
        }
      };
      const save = document.createElement("button");
      save.textContent = "下载 " + name;
      save.title = button.title;
      save.onclick = async () => {
        if (save.disabled || this.closed || this.outputView?.node !== node) return;
        const revision = this.selectionRevision, target = url();
        const stale = () => this.closed || revision !== this.selectionRevision ||
          this.outputView?.node !== node || target !== url();
        save.disabled = true;
        try {
          const file = await this.api.outputDownload(target);
          if (stale()) return;
          if (file.size !== fact.bytes) throw new Error("产物大小不符");
          download(file, name.split("/").pop()!);
        } catch (error) {
          if (stale()) return;
          const code = (error as {status?: number})?.status;
          this.notify(name + " · " + (code === 409 ? "任务或文件已变化，请刷新后核对。" :
            code === 413 ? "文件超过下载上限，请在项目目录中打开。" : "下载未完成，请检查本地产物与回执。"), true);
        } finally { save.disabled = false; }
      };
      toolbar.append(button, save);
    }
    if (!toolbar.childElementCount) { this.outputView = undefined; return; }
    node.append(note, toolbar, preview);
    this.outputView = { key, node };
    this.detail.append(node);
  }

  private preparationLink(receipt: Task): HTMLButtonElement | undefined {
    if (receipt.action !== "prepare" || receipt.status !== "completed" || receipt.result?.status !== "prepared" ||
        receipt.project_id !== this.api.project?.id || !receipt.task_id || receipt.task_id !== receipt.result.task_id ||
        !receipt.result.calculation_id || !receipt.result.check_id || receipt.result.persistence_status === "failed")
      return;
    const match = () => this.listConfirmed && this.api.project.availability !== "unavailable" &&
      this.tasks.find(row => this.id(row) === receipt.task_id && row.project_root === this.api.project.root &&
        row.calculation_id === receipt.result.calculation_id && row.checked_version === receipt.result.check_id);
    const row = match();
    const link = document.createElement("button");
    link.disabled = !row;
    const source = row && row.context?.input_path;
    link.textContent = row ? ["打开已准备任务", taskEngine(row), source || row.title, receipt.task_id].filter(Boolean).join(" · ")
      : "准备版本已变化或未核实 · " + receipt.task_id;
    link.onclick = async () => {
      const revision = ++this.selectionRevision;
      await this.refresh();
      if (this.closed || revision !== this.selectionRevision) return;
      const current = match();
      if (!current) { this.notify("准备版本或任务已变化，请刷新后核对。", true); return; }
      this.filter.value = ""; this.page = 0; this.collection = ""; this.compared.clear();
      this.recentPanel.open = false;
      this.choose(current);
    };
    return link;
  }

  private async readPreparations(): Promise<void> {
    const sequence = ++this.receiptSequence;
    this.recent = [];
    this.recentBody.textContent = "正在读取本项目的准备记录…";
    try {
      const result = await this.api.get<Task>("preparations");
      if (this.closed || sequence !== this.receiptSequence) return;
      if (result.project_id !== this.api.project.id || result.project_root !== this.api.project.root ||
          !Array.isArray(result.receipts) || result.receipts.some((row: Task) => row.project_id !== result.project_id))
        throw new Error("准备记录与当前项目不符。");
      this.recent = result.receipts;
      this.recentBody.textContent = this.recent.length ? "" : "本项目暂无工作台准备记录。";
      this.renderPreparations();
    } catch (error) {
      if (sequence === this.receiptSequence) this.recentBody.textContent = "准备记录读取失败 · " + errorText(error);
    }
  }

  private renderPreparations(): void {
    if (!this.recentPanel.open || !this.recent.length) return;
    this.recentBody.replaceChildren();
    for (const receipt of this.recent) {
      const line = document.createElement("div");
      const link = this.preparationLink(receipt);
      const outcome = receipt.result?.status;
      const status = receipt.status === "completed" && outcome === "planned" ? "仅预览" :
        receipt.status === "completed" && outcome === "blocked" ? "准备受阻" :
        receipt.status === "failed" || outcome === "failed" ? "准备失败" :
        ["accepted", "running"].includes(receipt.status) ? "处理中，勿重复发起" : "待核对";
      line.textContent = formatLocalTime(receipt.updated_at) + " · " + (link ? "" : status + " · " + receipt.task_id);
      if (link) line.append(link);
      this.recentBody.append(line);
    }
  }

  private renderOperation(): void {
    this.createButton.disabled = this.operations.get("__create__")?.pending === true ||
      this.api.project?.availability === "unavailable";
    const state = this.operations.get(this.selectedId || "__create__");
    this.operationPanel.hidden = !state; this.operation.hidden = !state;
    if (!state) return;
    this.createdLink.replaceChildren();
    const link = !this.selectedId && this.preparationLink(state.envelope);
    if (link) this.createdLink.append(link);
    const feedback = operationFeedback(state.label, state.envelope);
    const current = this.tasks.find(row => this.id(row) === this.selectedId);
    const planned = state.envelope.result?.status === "planned" && feedback.severity === "success";
    const outdated = planned && state.previewVersion && (state.previewVersion !== current?.checked_version || !current?.can_submit);
    this.operationSummary.textContent = outdated ? "检查版本或提交条件已变化。旧预览未提交，请重新检查并预览。" : feedback.text;
    const script = state.envelope.result?.slurm_script;
    this.previewScript.textContent = planned && !outdated && state.previewVersion && typeof script === "string" ? script : "";
    this.previewScript.hidden = !this.previewScript.textContent;
    this.operationPanel.dataset.state = outdated ? "warning" : feedback.severity;
    this.operationPanel.setAttribute("aria-busy", String(state.pending));
    this.operation.textContent = JSON.stringify(state.envelope, null, 2);
  }

  private addFields(host: HTMLElement, fields: [string, unknown, unknown?][]): void {
    const list = document.createElement("dl");
    for (const [label, value, original] of fields) { const term = document.createElement("dt"); term.textContent = label; const description = document.createElement("dd"); description.textContent = /资源|用量/.test(label) ? formatResource(value) : missing(value); const detail = rawValue(original ?? value); if (detail && detail !== description.textContent) description.title = detail; list.append(term, description); }
    host.append(list);
  }

  private arguments(editor = this.argumentsEditor): Record<string, unknown> {
    const result = JSON.parse(editor.value);
    if (!result || Array.isArray(result) || typeof result !== "object") throw new Error("操作参数必须是 JSON 对象。");
    return result;
  }

  private async loadConfig(): Promise<void> {
    this.config.textContent = "正在读取现有项目配置…";
    try {
      const config = await this.api.get<Record<string, any>>("config");
      this.config.replaceChildren();
      const profile = document.createElement("pre"); profile.textContent = JSON.stringify({ profile: config.profile, engines: this.api.project.engines, capabilities: this.api.project.capabilities, blockers: config.blockers || this.api.project.blockers }, null, 2);
      const select = document.createElement("select"); select.setAttribute("aria-label", "现有项目范围");
      for (const lease of config.leases || []) {
        const option = document.createElement("option"); option.value = lease.lease_id;
        option.textContent = `${lease.lease_id} · ${lease.target ?? "Not provided"} · ${lease.remote_root ?? "Not provided"}`;
        select.append(option);
      }
      const resources = document.createElement("textarea"); resources.value = JSON.stringify(config.profile?.resources ?? {}, null, 2); resources.className = "wb-action-arguments";
      resources.setAttribute("aria-label", "项目资源配置 JSON");
      const result = document.createElement("pre"); result.setAttribute("aria-live", "polite");
      const run = async (action: string, payload: unknown) => {
        try { result.textContent = JSON.stringify(await this.api.request(this.api.url("config", action), "POST", payload), null, 2); }
        catch (error) { result.textContent = errorText(error); }
      };
      const toolbar = document.createElement("div"); toolbar.className = "wb-toolbar";
      const choose = document.createElement("button"); choose.textContent = "使用所选范围与资源"; choose.disabled = !select.options.length;
      choose.onclick = () => { try { void run("select", { lease_id: select.value, resources: JSON.parse(resources.value) }); } catch (error) { result.textContent = errorText(error); } };
      const check = document.createElement("button"); check.textContent = "校验当前配置"; check.onclick = () => void run("check", {});
      const probe = document.createElement("button"); probe.textContent = "只读连接检查"; probe.onclick = () => void run("probe", {});
      const refresh = document.createElement("button"); refresh.textContent = "重新读取配置"; refresh.onclick = () => void this.loadConfig();
      toolbar.append(choose, check, probe, refresh);
      const create = document.createElement("details"); const summary = document.createElement("summary"); summary.textContent = "通过现有入口记录新项目范围";
      const schema = document.createElement("pre"); schema.textContent = JSON.stringify(config.lease_schema ?? {}, null, 2);
      const input = document.createElement("textarea"); input.className = "wb-action-arguments"; input.value = "{}"; input.setAttribute("aria-label", "新项目范围 JSON");
      const submit = document.createElement("button"); submit.textContent = "记录明确填写的新范围";
      submit.onclick = () => { try { void run("create", JSON.parse(input.value)); } catch (error) { result.textContent = errorText(error); } };
      create.append(summary, schema, input, submit);
      this.config.append(profile, select, resources, toolbar, create, result);
    } catch (error) { this.config.textContent = errorText(error); }
  }

  private async createTask(): Promise<void> {
    if (this.operations.get("__create__")?.pending) return;
    let operation: OperationView | undefined;
    try {
      if (this.api.project?.availability === "unavailable") throw new Error("任务来源暂不可用，请刷新后核对。");
      if (this.dirty()) throw new Error("存在未保存草稿。先保存输入，再检查并准备其精确版本。");
      this.bindPreparation();
      const args = this.preparationEditor.value.trim() ? this.arguments(this.preparationEditor) : {};
      const path = this.input.value;
      const field = this.engine.value === "gromacs" ? "tpr_path" : this.engine.value === "ml" ? "manifest_path" : "input_file";
      if ((args.engine !== undefined && args.engine !== this.engine.value) ||
          (path && [args.input_path, args[field]].some(value => value !== undefined && value !== path)))
        throw new Error("准备参数与所选引擎或输入路径不一致，未创建任务。");
      const arguments_ = { input_path: path, ...args };
      this.selectedId = null; this.selectResult(null);
      operation = this.beginOperation("__create__", "检查并准备任务");
      const project = this.api.project?.id;
      const delivery = project && !("request_id" in args) ? globalThis.crypto?.randomUUID?.() : undefined;
      try {
        const result = await this.api.request<{ operation_id: string }>(this.api.url("tasks"), "POST", {
          engine: this.engine.value, arguments: arguments_, ...(delivery ? {request_id: delivery} : {})
        });
        this.followOperation(result.operation_id, "__create__", operation);
      } catch (error) {
        const status = (error as {status?: number})?.status;
        if (status && status < 500) throw error;
        // Never retry preparation on a lost reply. A caller-supplied ID might identify
        // an older, conflicting request; only follow a fresh ID generated for this click.
        if (delivery && project) {
          const id = await receiptId(project, delivery);
          this.followOperation(id, "__create__", operation, {project, delivery});
        } else {
          operation.envelope = {status: "uncertain", error: errorText(error)};
          operation.pending = false;
          this.render();
        }
      }
    } catch (error) { this.failOperation("__create__", operation, "检查并准备任务", error); }
  }

  private async act(task: Task, action: string, preview = false, artifacts?: string[]): Promise<void> {
    const key = this.id(task), label = preview ? "提交预览" : action === "reconcile" && exitEvidence(task) ? "核对退出记录" : actions.find(item => item[0] === action)?.[1] || action;
    if (this.operations.get(key)?.pending) return;
    let operation: OperationView | undefined;
    try {
      if (["check", "prepare", "submit", "recover"].includes(action) && this.dirty()) throw new Error("存在未保存输入草稿。先保存或明确重新读取磁盘版本，再执行此动作。");
      const revision = this.selectionRevision;
      const run = this.runKey(task);
      const priorRecovery = action === "recover" ? this.recoveryWarning(task) : "";
      const argumentsText = this.argumentsEditor.value;
      const actionArguments = this.arguments();
      if (artifacts) actionArguments.artifact_names = artifacts;
      if (preview) {
        actionArguments.execute = false;
        actionArguments.dry_run = true;
        // An explicit delivery ID is reserved for the real submission.
        delete actionArguments.request_id;
      }
      if (action === "cancel") {
        // Bind to the confirmed member, never to a batch or server-side default.
        if ("tasks" in actionArguments) throw new Error("任务卡只能取消当前任务的一项作业，请移除 tasks 参数。");
        const jobs: string[] = task.job_ids?.length ? task.job_ids.map(String) :
          [task.job_id || task.scheduler?.job_id].filter(Boolean).map(String);
        let job = "job_id" in actionArguments ? String(actionArguments.job_id) : jobs[0];
        if (!("job_id" in actionArguments) && jobs.length > 1) {
          const choice = await InputDialog.getItem({ title: "选择要取消的作业", label: key,
            items: jobs, current: 0, okLabel: "下一步", cancelLabel: "返回" });
          if (!choice.button.accept || !choice.value || this.closed || revision !== this.selectionRevision ||
              this.operations.get(key)?.pending) return;
          job = choice.value;
        }
        if (!job || !jobs.includes(job)) throw new Error("作业号未绑定到当前任务，请核对 job_id。");
        if (!window.confirm(`取消任务 ${key} 已登记的集群作业 ${job}？`)) return;
        actionArguments.job_id = job;
      }
      const previewRecovery = action === "recover" && actionArguments.execute === false;
      if (action === "recover" && !Object.prototype.hasOwnProperty.call(actionArguments, "recovery_mode")) {
        const sources = ["本次原始输入", "已回收的最终结构"];
        const children = this.tasks.filter(row => this.id(row) !== key && this.linked(task, row)).map(row => this.id(row));
        const choice = await InputDialog.getItem({
          title: previewRecovery ? "预览恢复方案" : "从选定父计算创建新运行",
          label: `父计算：${task.calculation_id || task.run_id || task.current_run_id || key}。` +
            (children.length ? `已有下一轮：${children.join("、")}。可取消并打开已有任务核对。` : "") +
            (previewRecovery ? "只预览，不创建下一轮，不提交。" : "新运行使用独立目录，保留父输入和产物，不提交。") +
            (jobGroup(task) ? "范围为整项计算，不是单个作业成员。" : ""),
          items: sources, current: 0, okLabel: previewRecovery ? "预览恢复方案" : "创建新运行", cancelLabel: "取消"
        });
        if (!choice.button.accept || !choice.value || this.closed || revision !== this.selectionRevision ||
            this.operations.get(key)?.pending) return;
        actionArguments.recovery_mode = choice.value === sources[1] ? "final_geometry" : "original";
      }
      if (artifacts || ["recover", "submit", "cancel"].includes(action)) {
        if (this.loading) await this.loading;
        if (this.closed || revision !== this.selectionRevision || this.operations.get(key)?.pending) return;
        const current = this.tasks.find(row => this.id(row) === key);
        if (!this.listConfirmed || this.receiptsUnavailable || this.api.project?.availability === "unavailable" || this.selectedId !== key ||
            !current || (artifacts && !current.can_choose_artifacts) || this.runKey(current) !== run || current.pending_operations?.[action] ||
            taskActionReason(current, action) || this.argumentsEditor.value !== argumentsText)
          throw new Error("任务来源、运行或操作条件已变化。未执行，请刷新后核对。");
        if (action === "recover") {
          if (this.recoveryWarning(current) !== priorRecovery) throw new Error("恢复回执已变化，未执行。请先刷新核对。");
          if (priorRecovery) {
            const prompt = previewRecovery ? `确认仅预览 ${key} 的恢复方案？` :
              `确认从 ${key} 继续创建：${actionArguments.new_task_id || "另一项独立运行"}？`;
            if (!window.confirm(`${priorRecovery}\n${prompt}`)) return;
          }
        }
        if (!artifacts && action !== "cancel" && this.dirty()) throw new Error("新增未保存输入草稿，未执行。");
      }
      operation = this.beginOperation(key, label);
      const project = this.api.project?.id;
      const autoChild = action === "recover" && !("new_task_id" in actionArguments);
      if (action === "submit" && task.checked_version) operation.previewVersion = task.checked_version;
      const delivery = !preview && (action === "submit" || action === "cancel" || autoChild) && project &&
        !("request_id" in actionArguments) && globalThis.crypto?.randomUUID?.();
      if (delivery) actionArguments.request_id = delivery;
      const url = this.api.url("tasks", `${this.id(task)}/${action}`);
      let id: string;
      try {
        const parent = action === "recover" && task.calculation_id ? { parent_calculation_id: task.calculation_id } : {};
        const check = action === "submit" && task.checked_version ? { checked_version: task.checked_version } : {};
        const result = await this.api.request<{ operation_id: string }>(url, "POST", { ...parent, ...check, arguments: actionArguments });
        id = result.operation_id;
      } catch (error) {
        const status = (error as {status?: number})?.status;
        if (!delivery || (status && status < 500)) throw error;
        // OperationStore.accept binds this freshly generated delivery ID to
        // one project. Recover a lost response by GET; never replay the POST.
        id = await receiptId(project!, delivery);
      }
      this.followOperation(id, key, operation);
    } catch (error) { this.failOperation(key, operation, label, error); }
  }

  private beginOperation(key: string, label: string): OperationView {
    const previous = this.operations.get(key);
    if (previous?.timer) clearTimeout(previous.timer);
    const state: OperationView = { label, envelope: { status: "accepted" }, pending: true };
    if (label === "读取日志") this.logReads.set(key, state);
    this.operations.set(key, state); this.render();
    return state;
  }

  private failOperation(key: string, state: OperationView | undefined, label: string, error: unknown): void {
    const failed = state || { label, envelope: {}, pending: false };
    failed.envelope = { status: "failed", error: { message: errorText(error) } }; failed.pending = false;
    if (label === "读取日志") this.logReads.set(key, failed);
    this.operations.set(key, failed); this.render(); this.notify(errorText(error), true);
  }

  private followOperation(id: string, key: string, state: OperationView,
                          preparation?: {project: string; delivery: string}): void {
    state.envelope = { operation_id: id, status: "accepted" }; this.renderOperation();
    const poll = async () => {
      if (this.closed || this.operations.get(key) !== state) return;
      try {
        const scope = this.api.project?.id ? `?project_id=${encodeURIComponent(this.api.project.id)}` : "";
        const result = await this.api.request<Record<string, any>>(`/api/operations/${encodeURIComponent(id)}${scope}`);
        if (this.closed || this.operations.get(key) !== state) return;
        if (preparation && (preparation.project !== this.api.project.id || result.project_id !== preparation.project ||
            result.request_id !== preparation.delivery || result.operation_id !== id || result.action !== "prepare" ||
            result.task_id !== "workbench-" + id.slice(0, 16))) {
          state.envelope = {operation_id: id, status: "uncertain"};
          state.pending = false; this.render(); return;
        }
        state.envelope = result; state.pending = operationFeedback(state.label, result).pending;
        this.renderOperation();
        if (!state.pending) { await this.refresh(); return; }
      } catch (error) {
        if (this.closed || this.operations.get(key) !== state) return;
        if ((error as { status?: number })?.status === 404) {
          state.envelope = { operation_id: id, status: "uncertain", error: errorText(error) };
          state.pending = false; this.render(); return;
        }
        state.envelope = { operation_id: id, status: "running", observation_error: errorText(error) };
        this.renderOperation();
      }
      state.timer = setTimeout(() => void poll(), 1500);
    };
    void poll();
  }
}
