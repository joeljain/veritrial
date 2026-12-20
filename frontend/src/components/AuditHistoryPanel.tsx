import React from "react";
import type { CaseDetail } from "../types";

interface Props {
  caseDetail: CaseDetail | null;
  jsonReportUrl: string | null;
  csvReportUrl: string | null;
  pdfReportUrl: string | null;
  onRefreshCase: () => void;
}

export const AuditHistoryPanel: React.FC<Props> = ({
  caseDetail,
  jsonReportUrl,
  csvReportUrl,
  pdfReportUrl,
  onRefreshCase,
}) => {
  return (
    <section className="panel">
      <div className="panel-header">
        <h2>3. Audit Trail, Overrides & Report Exports</h2>
        <button type="button" onClick={onRefreshCase} disabled={!caseDetail}>
          Refresh Case
        </button>
      </div>

      {!caseDetail ? (
        <p className="muted">Run intake or trial navigation to inspect persisted case history.</p>
      ) : (
        <>
          <div className="meta-line">
            <span>
              Case ID: <code>{caseDetail.case_id}</code>
            </span>
            <span>Documents: {caseDetail.documents.length}</span>
            <span>Overrides: {caseDetail.overrides.length}</span>
          </div>

          <div className="row-actions">
            {jsonReportUrl && (
              <button
                type="button"
                onClick={() => window.open(jsonReportUrl, "_blank", "noopener,noreferrer")}
              >
                Export JSON
              </button>
            )}
            {csvReportUrl && (
              <button
                type="button"
                onClick={() => window.open(csvReportUrl, "_blank", "noopener,noreferrer")}
              >
                Export CSV
              </button>
            )}
            {pdfReportUrl && (
              <button
                type="button"
                onClick={() => window.open(pdfReportUrl, "_blank", "noopener,noreferrer")}
              >
                Export PDF
              </button>
            )}
          </div>

          {caseDetail.overrides.length > 0 && (
            <div className="override-list">
              <strong>Recorded Reviewer Overrides</strong>
              <ul>
                {caseDetail.overrides.map((ov) => (
                  <li key={ov.override_id}>
                    <code>{ov.nct_id}</code> criterion #{ov.criterion_id} →{" "}
                    <strong>{ov.verdict}</strong> by {ov.overridden_by} ({ov.override_note})
                  </li>
                ))}
              </ul>
            </div>
          )}
        </>
      )}
    </section>
  );
};
