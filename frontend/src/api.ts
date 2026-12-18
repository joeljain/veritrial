import type {
  CaseDetail,
  IntakeResponse,
  NavigationResponse,
  OverrideRecord,
  PatientProfile,
  VerdictValue,
} from "./types";

export interface RequestConfig {
  baseUrl: string;
  apiKey: string;
}

function headers(cfg: RequestConfig, extra?: Record<string, string>): Record<string, string> {
  const h: Record<string, string> = { ...(extra ?? {}) };
  if (cfg.apiKey.trim()) {
    h["X-API-Key"] = cfg.apiKey.trim();
  }
  return h;
}

async function parseJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text || res.statusText}`);
  }
  return (await res.json()) as T;
}

export async function intakeClinicalBundle(
  cfg: RequestConfig,
  files: File[],
  clinicalNote: string,
  caseId?: string,
): Promise<IntakeResponse> {
  const form = new FormData();
  for (const f of files) {
    form.append("files", f);
  }
  if (clinicalNote.trim()) {
    form.append("clinical_note", clinicalNote);
  }
  if (caseId && caseId.trim()) {
    form.append("case_id", caseId.trim());
  }
  const res = await fetch(`${cfg.baseUrl}/api/v1/intake`, {
    method: "POST",
    headers: headers(cfg),
    body: form,
  });
  return parseJson<IntakeResponse>(res);
}

export async function runNavigation(
  cfg: RequestConfig,
  query: string,
  topK: number,
  auditTop: number,
  caseId?: string,
  profileOverride?: PatientProfile,
): Promise<NavigationResponse> {
  const payload: Record<string, unknown> = {
    query,
    top_k: topK,
    audit_top: auditTop,
    case_id: caseId || null,
    persist: true,
  };
  if (profileOverride) {
    payload.profile_override = profileOverride;
  }
  const res = await fetch(`${cfg.baseUrl}/api/v1/navigate`, {
    method: "POST",
    headers: headers(cfg, { "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return parseJson<NavigationResponse>(res);
}

export async function fetchCaseDetail(cfg: RequestConfig, caseId: string): Promise<CaseDetail> {
  const res = await fetch(`${cfg.baseUrl}/api/v1/cases/${encodeURIComponent(caseId)}`, {
    headers: headers(cfg),
  });
  return parseJson<CaseDetail>(res);
}

export async function submitCriterionOverride(
  cfg: RequestConfig,
  params: {
    audit_id: string;
    nct_id: string;
    criterion_id: number;
    verdict: VerdictValue;
    overridden_by: string;
    override_note: string;
  },
): Promise<OverrideRecord> {
  const res = await fetch(`${cfg.baseUrl}/api/v1/audits/override`, {
    method: "POST",
    headers: headers(cfg, { "Content-Type": "application/json" }),
    body: JSON.stringify(params),
  });
  return parseJson<OverrideRecord>(res);
}

export function buildReportUrl(
  cfg: RequestConfig,
  caseId: string,
  format: "json" | "csv" | "pdf",
): string {
  const base = `${cfg.baseUrl}/api/v1/cases/${encodeURIComponent(caseId)}/report?format=${format}`;
  if (cfg.apiKey.trim()) {
    return `${base}&api_key=${encodeURIComponent(cfg.apiKey.trim())}`;
  }
  return base;
}
