export type VerdictValue = "MET" | "NOT_MET" | "UNKNOWN";

export interface PatientProfile {
  age: number | null;
  sex: string | null;
  diagnosis: string | null;
  stage: string | null;
  setting: string | null;
  ecog: number | null;
  biomarkers: Record<string, string>;
  prior_lines: number | null;
  source_doc?: string | null;
}

export interface CriterionVerdict {
  criterion_id: number;
  kind: string;
  verdict: VerdictValue;
  confidence?: number;
  evidence_quote?: string;
  reason?: string;
  overridden_by?: string;
  override_note?: string;
  decision_source?: string;
}

export interface TrialAssessment {
  nct_id: string;
  status: string;
  verdicts: CriterionVerdict[];
  missing_evidence?: string[];
}

export interface TrialMatch {
  nct_id: string;
  title?: string;
  brief_title?: string;
  phase?: string;
  phases?: string[] | string;
  rerank_score?: number;
  overall_status?: string;
  score?: number;
  shap_contributions?: Record<string, number>;
  assessment?: TrialAssessment | null;
}

export interface NavigationResponse {
  case_id?: string;
  audit_id?: string;
  patient_profile: PatientProfile;
  results: TrialMatch[];
  injection_warnings?: string[];
  timings_ms?: Record<string, number>;
}

export interface IntakeResponse {
  case_id: string;
  merged_text: string;
  warnings: string[];
  documents: Array<Record<string, unknown>>;
  patient_profile: PatientProfile;
}

export interface OverrideRecord {
  override_id: string;
  audit_id: string;
  nct_id: string;
  criterion_id: number;
  verdict: VerdictValue;
  overridden_by: string;
  override_note: string;
  created_at: string;
}

export interface CaseDetail {
  case_id: string;
  created_at: string;
  updated_at: string;
  query_text: string;
  profile: PatientProfile;
  documents: Array<Record<string, unknown>>;
  latest_audit?: {
    audit_id?: string;
    assessments?: TrialAssessment[];
  } | null;
  overrides: OverrideRecord[];
}
