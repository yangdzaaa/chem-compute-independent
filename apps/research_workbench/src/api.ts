export interface Project {
  id: string;
  name: string;
  root: string;
  engines?: Record<string, unknown> | string[];
  backend?: unknown;
  profile?: unknown;
  capabilities?: Record<string, unknown>;
  blockers?: string[];
  availability?: "available" | "unavailable";
  error?: string | null;
  [key: string]: unknown;
}

export interface ProjectCatalog {
  projects: Project[];
  default_project?: string | null;
  observed_at?: string;
  catalog_errors?: ReadIssue[];
}
export interface ReadIssue { project_id?: string; project_root?: string; source?: string; error: string }
export interface HubTask extends Record<string, any> {
  project_id: string; project_name: string; project_root: string;
  task_id: string;
}
export interface TaskOverview {
  tasks: HubTask[];
  project_errors?: ReadIssue[];
  observed_at?: string;
}

export async function requestJson<T>(url: string, method = "GET", body?: unknown): Promise<T> {
  const response = await fetch(url, {
    method, cache: "no-store", credentials: "same-origin",
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body)
  });
  return responseJson<T>(response);
}

// Only reuse this page's last complete read, and only after fresh authority validation.
export function taskOverviewReader() {
  let snapshot: { tag: string; data: TaskOverview } | undefined;
  return async (): Promise<TaskOverview> => {
    const previous = snapshot;
    const response = await fetch("/api/tasks", {
      cache: "no-store", credentials: "same-origin",
      headers: previous ? { "If-None-Match": previous.tag } : undefined
    });
    const tag = response.headers.get("ETag");
    if (response.status === 304 && previous && previous.tag === tag) {
      return { ...previous.data, observed_at: response.headers.get("X-Workbench-Observed-At") || previous.data.observed_at };
    }
    const data = await responseJson<TaskOverview>(response);
    snapshot = tag && Array.isArray(data?.tasks) && !data.project_errors?.length ? { tag, data } : undefined;
    return data;
  };
}

async function responseJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const detail = typeof data.detail === "object" && data.detail ? { ...data, ...data.detail }
      : typeof data.details === "object" && data.details ? { ...data, ...data.details } : data;
    const message = [detail.message, detail.code, detail.error, Array.isArray(detail.blockers) ? detail.blockers.join(" · ") : null, typeof data.detail === "string" ? data.detail : null].filter(Boolean).join(" · ") || `HTTP ${response.status}`;
    throw new ApiError(response.status, detail, message, response);
  }
  if (response.status === 204) return undefined as T;
  return response.json();
}

export class ApiError extends Error {
  constructor(readonly status: number, readonly detail: Record<string, unknown>, message: string, readonly response: Response) {
    super(message);
    this.name = "ApiError";
  }
}

export function encodePath(path: string): string {
  return path.split("/").map(encodeURIComponent).join("/");
}

export class WorkbenchApi {
  constructor(readonly project: Project) {}

  url(resource: string, path = ""): string {
    const suffix = path ? `/${encodePath(path)}` : "/";
    return `/api/projects/${encodeURIComponent(this.project.id)}/${resource}${suffix}`;
  }

  async outputDownload(url: string): Promise<Blob> {
    const response = await fetch(url + "&download=1", {cache: "no-store", credentials: "same-origin"});
    if (!response.ok) return responseJson<Blob>(response);
    return response.blob();
  }

  async request<T>(url: string, method = "GET", body?: unknown): Promise<T> {
    return requestJson<T>(url, method, body);
  }

  // Keep an immutable response only in this project's open workspace. Never
  // use it on transport failure, or without the server rechecking the list.
  private taskSnapshot?: { scope: string; tag: string; text: string };

  private async taskList<T>(url: string): Promise<T> {
    const scope = JSON.stringify([url, this.project.root]);
    const previous = this.taskSnapshot?.scope === scope ? this.taskSnapshot : undefined;
    this.taskSnapshot = undefined;
    const response = await fetch(url, {
      cache:"no-store", credentials:"same-origin",
      headers: previous ? { "If-None-Match": previous.tag } : undefined
    });
    const tag = response.headers.get("ETag");
    if (response.status === 304 && previous && previous.tag === tag) {
      this.taskSnapshot = previous;
      return JSON.parse(previous.text);
    }
    if (!response.ok || !tag) return responseJson<T>(response);
    const text = await response.text();
    const data = JSON.parse(text);
    if (data?.status === "ok" && !data.has_more && Array.isArray(data.tasks))
      this.taskSnapshot = {scope, tag, text};
    return data;
  }

  get<T>(resource: string, path = ""): Promise<T> {
    const url = this.url(resource, path);
    // Only lists use the combined log text. Old servers may still include
    // the same bytes in files[].text; detail and history keep their full URLs.
    return resource === "tasks" && !path ? this.taskList<T>(url + "?compact_logs=1") : this.request<T>(url);
  }
}

export function errorText(error: unknown): string {
  if (error instanceof ApiError && error.status === 409) {
    return `版本冲突，草稿已保留。${error.message} 磁盘版：${error.detail.current_sha256 ?? "Not provided"}`;
  }
  return error instanceof Error ? error.message : String(error);
}
