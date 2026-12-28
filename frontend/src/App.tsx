import React, { useState } from "react";
import {
  buildReportUrl,
  fetchCaseDetail,
  intakeClinicalBundle,
  runNavigation,
  submitCriterionOverride,
} from "./api";
import { AuditHistoryPanel } from "./components/AuditHistoryPanel";
import { IntakeAndProfilePanel } from "./components/IntakeAndProfilePanel";
import { TrialComparisonAndDrawer } from "./components/TrialComparisonAndDrawer";
import type {
  CaseDetail,
  PatientProfile,
  TrialMatch,
  VerdictValue,
} from "./types";

const DEFAULT_CLINICAL_NOTE =
  "54-year-old woman with metastatic HER2-positive breast cancer after 1 prior line of therapy, ECOG 1.";

const EMPTY_PROFILE: PatientProfile = {
  age: null,
  sex: null,
  diagnosis: null,
  stage: null,
  setting: null,
  ecog: null,
  biomarkers: {},
  prior_lines: null,
};

export const App: React.FC = () => {
  const [baseUrl, setBaseUrl] = useState<string>("http://localhost:8000");
  const [apiKey, setApiKey] = useState<string>("");
  const [caseId, setCaseId] = useState<string>("");
  const [auditId, setAuditId] = useState<string | undefined>(undefined);
  const [files, setFiles] = useState<File[]>([]);
  const [clinicalNote, setClinicalNote] = useState<string>(DEFAULT_CLINICAL_NOTE);
  const [mergedPreview, setMergedPreview] = useState<string>("");
  const [warnings, setWarnings] = useState<string[]>([]);
  const [profile, setProfile] = useState<PatientProfile>(EMPTY_PROFILE);
  const [results, setResults] = useState<TrialMatch[]>([]);
  const [caseDetail, setCaseDetail] = useState<CaseDetail | null>(null);
  const [busy, setBusy] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);

  const cfg = { baseUrl, apiKey };

  const syncCase = async (targetCaseId?: string) => {
    const id = targetCaseId ?? caseId;
    if (!id) return;
    const detail = await fetchCaseDetail(cfg, id);
    setCaseDetail(detail);
  };

  const handleFilesChange = async (nextFiles: File[]) => {
    const nextNote =
      nextFiles.length > 0 && clinicalNote === DEFAULT_CLINICAL_NOTE
        ? ""
        : clinicalNote;
    setFiles(nextFiles);
    setCaseId("");
    setAuditId(undefined);
    setProfile(EMPTY_PROFILE);
    setResults([]);
    setMergedPreview("");
    setWarnings([]);
    setCaseDetail(null);
    setErrorMsg(null);
    setClinicalNote(nextNote);

    if (nextFiles.length === 0) return;

    setBusy(true);
    try {
      const res = await intakeClinicalBundle(cfg, nextFiles, nextNote, undefined);
      setCaseId(res.case_id);
      setMergedPreview(res.merged_text);
      setWarnings(res.warnings);
      setProfile(res.patient_profile);
      await syncCase(res.case_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleIntake = async () => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await intakeClinicalBundle(
        cfg,
        files,
        clinicalNote,
        caseId || undefined,
      );
      setCaseId(res.case_id);
      setMergedPreview(res.merged_text);
      setWarnings(res.warnings);
      setProfile(res.patient_profile);
      await syncCase(res.case_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleNavigate = async () => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await runNavigation(
        cfg,
        mergedPreview || clinicalNote,
        10,
        5,
        caseId || undefined,
        profile,
      );
      if (res.case_id) setCaseId(res.case_id);
      if (res.audit_id) setAuditId(res.audit_id);
      setProfile(res.patient_profile);
      setResults(res.results);
      if (res.injection_warnings && res.injection_warnings.length > 0) {
        setWarnings((prev) => [...prev, ...res.injection_warnings!]);
      }
      await syncCase(res.case_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleOverride = async (params: {
    audit_id: string;
    nct_id: string;
    criterion_id: number;
    verdict: VerdictValue;
    overridden_by: string;
    override_note: string;
  }) => {
    setErrorMsg(null);
    try {
      await submitCriterionOverride(cfg, params);
      setResults((prev) =>
        prev.map((trial) =>
          trial.nct_id !== params.nct_id || !trial.assessment
            ? trial
            : {
                ...trial,
                assessment: {
                  ...trial.assessment,
                  verdicts: trial.assessment.verdicts.map((v) =>
                    v.criterion_id === params.criterion_id
                      ? {
                          ...v,
                          verdict: params.verdict,
                          source: "CLINICIAN_OVERRIDE",
                          reason: `Override by ${params.overridden_by}: ${params.override_note}`,
                        }
                      : v,
                  ),
                },
              },
        ),
      );
      if (caseId) {
        await syncCase(caseId);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const activeCaseId = caseDetail?.case_id || caseId;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <h1>VeriTrial — Clinical Trial Eligibility & Audit Workbench</h1>
          <p className="muted">
            Clinical decision-support workspace with calibrated abstention and human-in-the-loop auditing.
          </p>
        </div>
        <div className="settings-wrapper">
          <button
            type="button"
            className="settings-btn"
            onClick={() => setSettingsOpen((prev) => !prev)}
          >
            ⚙ Settings
          </button>
          {settingsOpen && (
            <div className="settings-popover">
              <div className="settings-popover-header">
                <strong>Connection Settings</strong>
                <button
                  type="button"
                  className="settings-close"
                  onClick={() => setSettingsOpen(false)}
                >
                  ✕
                </button>
              </div>
              <label>
                <span>Backend API URL</span>
                <input
                  type="text"
                  placeholder="API Base URL"
                  value={baseUrl}
                  onChange={(e) => setBaseUrl(e.target.value)}
                />
              </label>
              <label>
                <span>X-API-Key (optional)</span>
                <input
                  type="password"
                  placeholder="Enter API key"
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                />
              </label>
            </div>
          )}
        </div>
      </header>

      {errorMsg && <div className="alert error">{errorMsg}</div>}

      <main className="layout-grid">
        <IntakeAndProfilePanel
          files={files}
          onFilesChange={(nextFiles) => void handleFilesChange(nextFiles)}
          clinicalNote={clinicalNote}
          onClinicalNoteChange={setClinicalNote}
          mergedPreview={mergedPreview}
          warnings={warnings}
          profile={profile}
          onProfileChange={setProfile}
          onRunIntake={() => void handleIntake()}
          onRunNavigation={() => void handleNavigate()}
          busy={busy}
        />

        <TrialComparisonAndDrawer
          results={results}
          auditId={auditId}
          busy={busy}
          onOverrideCriterion={handleOverride}
        />

        <AuditHistoryPanel
          caseDetail={caseDetail}
          jsonReportUrl={activeCaseId ? buildReportUrl(cfg, activeCaseId, "json") : null}
          csvReportUrl={activeCaseId ? buildReportUrl(cfg, activeCaseId, "csv") : null}
          pdfReportUrl={activeCaseId ? buildReportUrl(cfg, activeCaseId, "pdf") : null}
          onRefreshCase={() => void syncCase(activeCaseId)}
        />
      </main>
    </div>
  );
};
