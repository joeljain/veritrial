import React from "react";
import type { PatientProfile } from "../types";

interface Props {
  files: File[];
  onFilesChange: (files: File[]) => void;
  clinicalNote: string;
  onClinicalNoteChange: (val: string) => void;
  mergedPreview: string;
  warnings: string[];
  profile: PatientProfile;
  onProfileChange: (next: PatientProfile) => void;
  onRunIntake: () => void;
  onRunNavigation: () => void;
  busy: boolean;
}

function computeProfileAlerts(p: PatientProfile): { contradictions: string[]; missing: string[] } {
  const contradictions: string[] = [];
  const missing: string[] = [];

  if (p.age === null) missing.push("Age not documented");
  else if (p.age < 0 || p.age > 120) contradictions.push(`Implausible age (${p.age})`);

  if (!p.sex) missing.push("Sex not documented");
  if (!p.diagnosis) missing.push("Primary diagnosis missing");
  if (p.ecog === null) missing.push("ECOG performance status missing");
  else if (p.ecog < 0 || p.ecog > 5) contradictions.push(`ECOG out of range (0-5): ${p.ecog}`);

  const her2 = p.biomarkers["HER2"]?.toLowerCase() ?? "";
  const er = p.biomarkers["ER"]?.toLowerCase() ?? "";
  if (her2.includes("pos") && her2.includes("neg")) {
    contradictions.push("Conflicting HER2 positive/negative markers");
  }
  if (er.includes("pos") && er.includes("neg")) {
    contradictions.push("Conflicting ER positive/negative markers");
  }

  return { contradictions, missing };
}

export const IntakeAndProfilePanel: React.FC<Props> = ({
  files,
  onFilesChange,
  clinicalNote,
  onClinicalNoteChange,
  mergedPreview,
  warnings,
  profile,
  onProfileChange,
  onRunIntake,
  onRunNavigation,
  busy,
}) => {
  const { contradictions, missing } = computeProfileAlerts(profile);
  const hasIntakeActivity =
    mergedPreview.trim().length > 0 ||
    warnings.length > 0 ||
    profile.age !== null ||
    Boolean(profile.sex) ||
    Boolean(profile.diagnosis) ||
    profile.ecog !== null ||
    Object.keys(profile.biomarkers).length > 0;

  return (
    <section className="panel">
      <h2>1. Multi-File Intake & Extracted Profile</h2>

      <label className="field-label">
        Clinical Files (PDF, DOCX, TXT, CSV, XLSX, JSON, Images)
        <input
          type="file"
          multiple
          onChange={(e) => onFilesChange(Array.from(e.target.files ?? []))}
        />
      </label>
      {files.length > 0 && (
        <div className="muted">Selected: {files.map((f) => f.name).join(", ")}</div>
      )}

      <label className="field-label">
        Clinical Summary / Note
        <textarea
          rows={4}
          value={clinicalNote}
          onChange={(e) => onClinicalNoteChange(e.target.value)}
        />
      </label>

      <div className="row-actions">
        <button type="button" onClick={onRunIntake} disabled={busy}>
          Extract Profile & Persist Docs
        </button>
        <button type="button" className="primary" onClick={onRunNavigation} disabled={busy}>
          Retrieve & Audit Trials
        </button>
      </div>

      {warnings.length > 0 && (
        <div className="alert warn">
          <strong>Guardrail / Intake Warnings:</strong>
          <ul>
            {warnings.map((w, idx) => (
              <li key={idx}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      {contradictions.length > 0 && (
        <div className="alert error">
          <strong>Profile Contradictions Detected:</strong>
          <ul>
            {contradictions.map((c, idx) => (
              <li key={idx}>{c}</li>
            ))}
          </ul>
        </div>
      )}

      {hasIntakeActivity && missing.length > 0 && (
        <div className="alert info">
          <strong>Missing Fields (UNKNOWN stays UNKNOWN unless verified):</strong>
          <span> {missing.join(" · ")}</span>
        </div>
      )}

      <div className="grid-2">
        <label className="field-label">
          Age
          <input
            type="number"
            value={profile.age ?? ""}
            onChange={(e) =>
              onProfileChange({
                ...profile,
                age: e.target.value === "" ? null : Number(e.target.value),
              })
            }
          />
        </label>
        <label className="field-label">
          Sex
          <select
            value={profile.sex ?? ""}
            onChange={(e) =>
              onProfileChange({ ...profile, sex: e.target.value || null })
            }
          >
            <option value="">Unspecified</option>
            <option value="FEMALE">FEMALE</option>
            <option value="MALE">MALE</option>
            <option value="ALL">ALL</option>
          </select>
        </label>
        <label className="field-label">
          Diagnosis
          <input
            type="text"
            value={profile.diagnosis ?? ""}
            onChange={(e) =>
              onProfileChange({ ...profile, diagnosis: e.target.value || null })
            }
          />
        </label>
        <label className="field-label">
          Stage / Setting
          <input
            type="text"
            value={profile.stage ?? (profile.setting && profile.setting !== "unknown" ? profile.setting : "")}
            onChange={(e) =>
              onProfileChange({ ...profile, stage: e.target.value || null })
            }
          />
        </label>
        <label className="field-label">
          ECOG Status
          <input
            type="number"
            min={0}
            max={5}
            value={profile.ecog ?? ""}
            onChange={(e) =>
              onProfileChange({
                ...profile,
                ecog: e.target.value === "" ? null : Number(e.target.value),
              })
            }
          />
        </label>
        <label className="field-label">
          Prior Lines
          <input
            type="number"
            min={0}
            value={profile.prior_lines ?? ""}
            onChange={(e) =>
              onProfileChange({
                ...profile,
                prior_lines: e.target.value === "" ? null : Number(e.target.value),
              })
            }
          />
        </label>
      </div>

      {mergedPreview && (
        <details className="preview-box">
          <summary>Merged Document Text Preview</summary>
          <pre>{mergedPreview}</pre>
        </details>
      )}
    </section>
  );
};
