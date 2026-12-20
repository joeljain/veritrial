import { ShapAttributionList } from "./VeriTrialPolish";
import React, { useMemo, useState } from "react";
import type { CriterionVerdict, TrialMatch, VerdictValue } from "../types";

interface Props {
  results: TrialMatch[];
  auditId?: string;
  onOverrideCriterion: (params: {
    audit_id: string;
    nct_id: string;
    criterion_id: number;
    verdict: VerdictValue;
    overridden_by: string;
    override_note: string;
  }) => Promise<void>;
}

export const TrialComparisonAndDrawer: React.FC<Props> = ({
  results,
  auditId,
  onOverrideCriterion,
}) => {
  const [phaseFilter, setPhaseFilter] = useState<string>("ALL");
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [activeTrialId, setActiveTrialId] = useState<string | null>(null);
  const activeTrial = useMemo(
    () => results.find((t) => t.nct_id === activeTrialId) ?? null,
    [results, activeTrialId],
  );
  const setActiveTrial = (trial: TrialMatch | null) =>
    setActiveTrialId(trial ? trial.nct_id : null);
  const [reviewerName, setReviewerName] = useState<string>("Dr. Clinician");
  const [overrideNote, setOverrideNote] = useState<string>("Verified against chart");

  const filtered = useMemo(() => {
    return results.filter((t) => {
      if (phaseFilter !== "ALL" && (t.phase ?? "").toUpperCase() !== phaseFilter) {
        return false;
      }
      return true;
    });
  }, [results, phaseFilter]);

  const toggleCompare = (nctId: string) => {
    setSelectedIds((prev) =>
      prev.includes(nctId) ? prev.filter((id) => id !== nctId) : [...prev.slice(-2), nctId],
    );
  };

  const comparedTrials = useMemo(
    () => results.filter((t) => selectedIds.includes(t.nct_id)),
    [results, selectedIds],
  );

  const handleVerdictChange = async (
    trial: TrialMatch,
    v: CriterionVerdict,
    nextVerdict: VerdictValue,
  ) => {
    if (!auditId) return;
    await onOverrideCriterion({
      audit_id: auditId,
      nct_id: trial.nct_id,
      criterion_id: v.criterion_id,
      verdict: nextVerdict,
      overridden_by: reviewerName || "Clinician",
      override_note: overrideNote || "Manual review override",
    });
  };

  return (
    <section className="panel">
      <div className="panel-header">
        <h2>2. Trial Candidates, Side-by-Side Comparison & SHAP Inspector</h2>
        <select value={phaseFilter} onChange={(e) => setPhaseFilter(e.target.value)}>
          <option value="ALL">All Phases</option>
          <option value="PHASE1">PHASE1</option>
          <option value="PHASE2">PHASE2</option>
          <option value="PHASE3">PHASE3</option>
        </select>
      </div>

      {filtered.length === 0 ? (
        <p className="muted">No candidate trials match the current filter.</p>
      ) : (
        <div className="trial-list">
          {filtered.map((t) => {
            const title = t.title ?? t.brief_title ?? t.nct_id;
            const verdicts = t.assessment?.verdicts ?? [];
            const metCount = verdicts.filter((x) => x.verdict === "MET").length;
            const unkCount = verdicts.filter((x) => x.verdict === "UNKNOWN").length;
            return (
              <div key={t.nct_id} className="trial-card">
                <div>
                  <strong>{t.nct_id}</strong> — {title}
                  <div className="muted">
                    Phase: {Array.isArray(t.phases) ? t.phases.join(", ") : (t.phases ?? t.phase ?? "N/A")} · Status: {t.overall_status ?? t.assessment?.status ?? "N/A"} <span aria-hidden="true">|</span> Score: {typeof t.rerank_score === "number" ? t.rerank_score.toFixed(4) : (typeof t.score === "number" ? t.score.toFixed(3) : "-")} · MET: {metCount} ·
                    UNKNOWN: {unkCount}
                  </div>
                </div>
                <div className="row-actions">
                  <button type="button" onClick={() => toggleCompare(t.nct_id)}>
                    {selectedIds.includes(t.nct_id) ? "Remove Compare" : "Compare"}
                  </button>
                  <button type="button" className="primary" onClick={() => setActiveTrial(t)}>
                    Inspect Evidence & SHAP
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {comparedTrials.length >= 2 && (
        <div className="compare-box">
          <h3>Side-by-Side Trial Comparison</h3>
          <table>
            <thead>
              <tr>
                <th>Field</th>
                {comparedTrials.map((ct) => (
                  <th key={ct.nct_id}>{ct.nct_id}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Title</td>
                {comparedTrials.map((ct) => (
                  <td key={ct.nct_id}>{ct.title ?? ct.brief_title ?? "-"}</td>
                ))}
              </tr>
              <tr>
                <td>Phase / Status</td>
                {comparedTrials.map((ct) => (
                  <td key={ct.nct_id}>
                    {ct.phase ?? "-"} / {ct.overall_status ?? "-"}
                  </td>
                ))}
              </tr>
              <tr>
                <td>Audit Status</td>
                {comparedTrials.map((ct) => (
                  <td key={ct.nct_id}>{ct.assessment?.status ?? "UNAUDITED"}</td>
                ))}
              </tr>
            </tbody>
          </table>
        </div>
      )}

      {activeTrial && (
        <div className="drawer">
          <div className="panel-header">
            <h3>
              Evidence & SHAP Drawer — {activeTrial.nct_id}
            </h3>
            <button type="button" onClick={() => setActiveTrial(null)}>
              Close
            </button>
          </div>

          {activeTrial.shap_contributions && (
            <ShapAttributionList
              features={Object.entries(activeTrial.shap_contributions).map(([name, value]) => ({
                name,
                value: Number(value),
              }))}
            />
          )}

          {auditId && (
            <div className="grid-2">
              <label className="field-label">
                Reviewer Name
                <input
                  type="text"
                  value={reviewerName}
                  onChange={(e) => setReviewerName(e.target.value)}
                />
              </label>
              <label className="field-label">
                Override Rationale
                <input
                  type="text"
                  value={overrideNote}
                  onChange={(e) => setOverrideNote(e.target.value)}
                />
              </label>
            </div>
          )}

          {(activeTrial.assessment?.verdicts ?? []).length === 0 && (
            <p className="muted">
              Criterion-level eligibility audit is only generated for the top 5 ranked trials.
            </p>
          )}
          {(activeTrial.assessment?.verdicts ?? []).map((v) => (
            <div key={v.criterion_id} className="criterion-row">
              <div>
                <strong>
                  #{v.criterion_id} [{v.kind}] — {v.verdict}
                </strong>
                {typeof v.confidence === "number" && (
                  <span className="muted"> (conf: {v.confidence.toFixed(2)})</span>
                )}
                <div className="quote">Evidence: "{v.evidence_quote || "No span cited"}"</div>
                {v.reason && <div className="muted">Reason: {v.reason}</div>}
              </div>
              {auditId && (
                <select
                  value={v.verdict}
                  onChange={(e) =>
                    void handleVerdictChange(activeTrial, v, e.target.value as VerdictValue)
                  }
                >
                  <option value="MET">MET</option>
                  <option value="NOT_MET">NOT_MET</option>
                  <option value="UNKNOWN">UNKNOWN</option>
                </select>
              )}
            </div>
          ))}
        </div>
      )}
    </section>
  );
};
