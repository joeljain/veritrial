

const SCORE_FEATURE_LABELS: Record<string, string> = {
  hybrid_rr: "Hybrid Retrieval Rank",
  first_line_conflict: "Prior-Line Therapy Mismatch",
  marker_matches: "Biomarker Alignment",
  setting_match: "Disease Setting Match",
};

function formatContributionLabel(key: string): string {
  return SCORE_FEATURE_LABELS[key] ?? key.replaceAll("_", " ");
}

export type Verdict = "MET" | "NOT_MET" | "UNKNOWN";

export interface ShapFeature {
  name: string;
  value: number;
}

const VERDICT_STYLES: Record<Verdict, { bg: string; fg: string; border: string; label: string }> = {
  MET: { bg: "#ecfdf5", fg: "#065f46", border: "#a7f3d0", label: "MET" },
  NOT_MET: { bg: "#fef2f2", fg: "#991b1b", border: "#fecaca", label: "NOT MET" },
  UNKNOWN: { bg: "#fffbeb", fg: "#92400e", border: "#fde68a", label: "UNKNOWN · ABSTAINED" },
};

export function VerdictBadge({ verdict, reason }: { verdict: Verdict; reason?: string }) {
  const s = VERDICT_STYLES[verdict] ?? VERDICT_STYLES.UNKNOWN;
  return (
    <div style={{ display: "inline-flex", flexDirection: "column", gap: 4 }}>
      <span
        style={{
          display: "inline-flex",
          alignItems: "center",
          gap: 6,
          padding: "3px 10px",
          borderRadius: 999,
          fontSize: 12,
          fontWeight: 600,
          letterSpacing: "0.02em",
          background: s.bg,
          color: s.fg,
          border: `1px solid ${s.border}`,
          width: "fit-content",
        }}
      >
        <span style={{ width: 6, height: 6, borderRadius: "50%", background: s.fg }} />
        {s.label}
      </span>
      {verdict === "UNKNOWN" && reason ? (
        <span style={{ fontSize: 12, color: "#78350f" }}>{reason}</span>
      ) : null}
    </div>
  );
}

export function ShapAttributionList({ features }: { features: ShapFeature[] }) {
  const maxAbs = Math.max(0.001, ...features.map((f) => Math.abs(f.value)));
  return (
    <div
      style={{
        display: "grid",
        gap: 8,
        padding: 12,
        borderRadius: 10,
        background: "#f8fafc",
        border: "1px solid #e2e8f0",
      }}
    >
      <div style={{ fontSize: 11, fontWeight: 700, color: "#475569", letterSpacing: "0.05em" }}>
        SCORE CONTRIBUTIONS (ADDITIVE)
      </div>
      {features.map((f) => {
        const pct = Math.min(100, (Math.abs(f.value) / maxAbs) * 100);
        const pos = f.value >= 0;
        return (
          <div
            key={formatContributionLabel(String(f.name))}
            style={{
              display: "grid",
              gridTemplateColumns: "180px 1fr 64px",
              alignItems: "center",
              gap: 10,
              fontSize: 12,
            }}
          >
            <span
                title={f.name}
                style={{ color: "#334155", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
              >
                {formatContributionLabel(f.name)}
              </span>
            <div style={{ height: 8, borderRadius: 999, background: "#e2e8f0", overflow: "hidden" }}>
              <div
                style={{
                  width: `${pct}%`,
                  height: "100%",
                  borderRadius: 999,
                  background: pos ? "#10b981" : "#f43f5e",
                }}
              />
            </div>
            <span
              style={{
                textAlign: "right",
                fontVariantNumeric: "tabular-nums",
                fontWeight: 600,
                color: pos ? "#047857" : "#be123c",
              }}
            >
              {pos ? "+" : ""}
              {f.value.toFixed(3)}
            </span>
          </div>
        );
      })}
    </div>
  );
}

export function PhiRedactedPreview({ jsonText }: { jsonText: string }) {
  return (
    <div
      style={{
        borderRadius: 10,
        overflow: "hidden",
        border: "1px solid #cbd5e1",
        background: "#0f172a",
      }}
    >
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          padding: "8px 12px",
          background: "#1e293b",
          fontSize: 11,
          fontWeight: 600,
          color: "#cbd5e1",
        }}
      >
        <span>EXPORT PREVIEW · SAFE HARBOR-ORIENTED</span>
        <span style={{ color: "#34d399" }}>REGEX-REDACTED · REVIEW</span>
      </div>
      <pre
        style={{
          margin: 0,
          padding: 12,
          fontSize: 12,
          lineHeight: 1.5,
          color: "#e2e8f0",
          overflowX: "auto",
        }}
      >
        {jsonText}
      </pre>
    </div>
  );
}
