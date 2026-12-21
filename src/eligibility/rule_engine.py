"""Deterministic neurosymbolic clinical rule engine run ahead of neural NLI scoring."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from src.ranking.features import extract_markers, extract_settings

VerdictLabel = Literal["MET", "NOT_MET", "UNKNOWN"]

_WORD_TO_INT = {
    "zero": 0,
    "no": 0,
    "none": 0,
    "one": 1,
    "single": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
}

_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:no|not|without|denies|denied|negative\s+for|absence\s+of|"
    r"absent|ruled\s+out|free\s+of|never|neither|nor|no\s+known|"
    r"no\s+history\s+of|no\s+evidence\s+of|no\s+prior)\b",
    re.IGNORECASE,
)
_CLAUSE_BREAK_RE = re.compile(r"[.!?\n;]+|\b(?:but|however|except|although|whereas)\b", re.IGNORECASE)
_FAMILY_HISTORY_RE = re.compile(
    r"\b(?:mother|father|sister|brother|parent|aunt|uncle|grandmother|grandfather|family\s+history)\b",
    re.IGNORECASE,
)

_AGE_EXTRACT_RE = re.compile(
    r"\b(?:(\d{2,3})\s*[-]?\s*(?:year[- ]old|yo\b|y/o\b)|age\s*[:=]?\s*(\d{2,3})\b)",
    re.IGNORECASE,
)
_ECOG_EXTRACT_RE = re.compile(
    r"\bECOG\s*(?:PS|performance\s*status)?\s*(?:of|is|:|=)?\s*([0-4])\b",
    re.IGNORECASE,
)
_PRIOR_LINES_RE = re.compile(
    r"\b(\d+|zero|no|one|single|two|three|four|five)\s+prior\s+lines?\b",
    re.IGNORECASE,
)
_POSTMENOPAUSAL_RE = re.compile(r"\bpost[-\s]?menopausal\b", re.IGNORECASE)

_HGB_RE = re.compile(
    r"\b(?:hemoglobin|haemoglobin|hgb|hb)\b[^\d\n]{0,20}(\d+(?:\.\d+)?)\s*(g/d?l|g/l)\b",
    re.IGNORECASE,
)
_ANC_RE = re.compile(
    r"\b(?:absolute\s+neutrophil\s+count|anc)\b[^\d\n]{0,20}"
    r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(?:(?:x|×|\*)\s*10\^?([39])\s*/\s*l|k\s*/\s*(?:u|µ|μ)?l|/\s*(?:u|µ|μ)l|/\s*mm[3³])?",
    re.IGNORECASE,
)
_PLT_RE = re.compile(
    r"\b(?:platelets?|platelet\s+count|plt)\b[^\d\n]{0,20}"
    r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(?:(?:x|×|\*)\s*10\^?([39])\s*/\s*l|k\s*/\s*(?:u|µ|μ)?l|/\s*(?:u|µ|μ)l|/\s*mm[3³])?",
    re.IGNORECASE,
)
_CREAT_RE = re.compile(
    r"\b(?:serum\s+)?creatinine\b[^\d\n]{0,20}(\d+(?:\.\d+)?)\s*(mg/dl)\b",
    re.IGNORECASE,
)
_BILI_RE = re.compile(
    r"\b(?:total\s+(?:serum\s+)?)?bilirubin\b[^\d\n]{0,20}(\d+(?:\.\d+)?)\s*(mg/dl)\b",
    re.IGNORECASE,
)
_LVEF_RE = re.compile(r"\b(?:lvef|ejection\s+fraction)\b[^\d\n]{0,20}(\d{2})\s*%", re.IGNORECASE)

_SITE_PATTERNS: dict[str, re.Pattern[str]] = {
    "brain": re.compile(
        r"\b(?:brain|cns|central\s+nervous\s+system|intracranial)\s+metastas(?:is|es|tic)?\b",
        re.IGNORECASE,
    ),
    "liver": re.compile(r"\b(?:liver|hepatic)\b", re.IGNORECASE),
    "bone": re.compile(r"\b(?:bone|osseous|skeletal)\b", re.IGNORECASE),
    "lung": re.compile(r"\b(?:lung|pulmonary)\b", re.IGNORECASE),
}
_METASTATIC_SITE_CLAUSE_RE = re.compile(
    r"\b(?:metastatic\s+sites?|metastas(?:is|es)\s+(?:in|to|of)|sites?\s+of\s+metastas(?:is|es))\b",
    re.IGNORECASE,
)

_THERAPY_PATTERNS: dict[str, re.Pattern[str]] = {
    "cdk4/6": re.compile(
        r"\b(?:cdk\s*4\s*/\s*6|palbociclib|ribociclib|abemaciclib)\b", re.IGNORECASE
    ),
    "adc": re.compile(
        r"\b(?:antibody[-\s]drug\s+conjugates?|adcs?|t[-\s]?dxd|trastuzumab\s+deruxtecan|"
        r"t[-\s]?dm1|trastuzumab\s+emtansine|sacituzumab)\b",
        re.IGNORECASE,
    ),
    "immunotherapy": re.compile(
        r"\b(?:immunotherapy|pembrolizumab|atezolizumab|nivolumab|durvalumab|checkpoint\s+inhibitor)\b",
        re.IGNORECASE,
    ),
    "ai": re.compile(
        r"\b(?:aromatase\s+inhibitors?|anastrozole|letrozole|exemestane)\b",
        re.IGNORECASE,
    ),
    "tucatinib": re.compile(r"\btucatinib\b", re.IGNORECASE),
    "anti_her2": re.compile(
        r"\b(?:trastuzumab|pertuzumab|anti[-\s]?her2|her2[-\s]?targeted)\b", re.IGNORECASE
    ),
    "chemotherapy": re.compile(
        r"\b(?:docetaxel|paclitaxel|chemotherapy|capecitabine|carboplatin|cisplatin|doxorubicin)\b",
        re.IGNORECASE,
    ),
}

_COMORBIDITY_PATTERNS: dict[str, re.Pattern[str]] = {
    "heart_failure": re.compile(
        r"\b(?:congestive\s+heart\s+failure|heart\s+failure|\bchf\b)\b", re.IGNORECASE
    ),
    "autoimmune": re.compile(r"\bautoimmune\s+disease\b", re.IGNORECASE),
    "hypertension": re.compile(r"\bhypertension\b", re.IGNORECASE),
    "diabetes": re.compile(r"\bdiabetes\b", re.IGNORECASE),
}

# Criterion-side patterns
_CRIT_AGE_RANGE_RE = re.compile(
    r"\b(?:age[ds]?\s*(?:of\s*)?)?(\d{2})\s*(?:to|-|–)\s*(\d{2})\s*years\b", re.IGNORECASE
)
_CRIT_AGE_MIN_RE = re.compile(
    r"(?:\bage[ds]?\b[^.\n]{0,25}?(?:>=|≥|>|at\s+least)\s*(\d{2})\b|"
    r"\b(?:is|are|aged)\s*(?:>=|≥)\s*(\d{2})\s*years?\b|"
    r"\b(\d{2})\s*years?\s*(?:of\s*age\s*)?or\s*older\b|"
    r"\b(?:>=|≥)\s*(\d{2})\s*years?\s*(?:of\s*age)?\b)",
    re.IGNORECASE,
)
_CRIT_AGE_MAX_RE = re.compile(
    r"\bage[ds]?\b[^.\n]{0,25}?(?:<=|≤|<|no\s+more\s+than|up\s+to)\s*(\d{2})\b",
    re.IGNORECASE,
)
_CRIT_ECOG_RE = re.compile(
    r"\b(?:ecog|eastern\s+cooperative\s+oncology\s+group)\b[^.\n]{0,60}?"
    r"(?:(?:0\s*(?:to|-|–|or|,)\s*(?:1\s*,?\s*or\s*)?([1-4]))|(?:(?:<=|≤)\s*([0-4]))|(?:<\s*([1-4])))",
    re.IGNORECASE,
)
_CRIT_HER2_LOW_RE = re.compile(
    r"\bher2[-\s]*(?:ultra\s*[-\s]*)?low\b", re.IGNORECASE
)
_CRIT_HER2_POS_ALLOWED_RE = re.compile(
    r"\bher2\s*(?:\+|pos(?:itive)?|3\+)\b", re.IGNORECASE
)
_CRIT_HR_POS_RE = re.compile(
    r"\b(?:hr\s*\+|hr[-\s]?positive|hormone\s+receptor[-\s]?positive)\b", re.IGNORECASE
)
_CRIT_HR_NEG_ALLOWED_RE = re.compile(
    r"\b(?:hr\s*-|hr[-\s]?negative|hormone\s+receptor[-\s]?negative|regardless\s+of\s+(?:hr|hormone))\b",
    re.IGNORECASE,
)
_CRIT_EARLY_STAGE_RE = re.compile(
    r"\b(?:dcis|ductal\s+carcinoma\s+in\s+situ|early[-\s]?stage|non[-\s]?metastatic|"
    r"stage\s+(?:i|ii|iii|1|2|3)(?:\s*(?:,|or|/|to|-)\s*(?:i|ii|iii|1|2|3))*)\b",
    re.IGNORECASE,
)
_CRIT_METASTATIC_WORD_RE = re.compile(
    r"\b(?:metastatic|stage\s*iv|stage\s*4|advanced|unresectable|inoperable)\b",
    re.IGNORECASE,
)
_CRIT_BRAIN_MET_REQ_RE = re.compile(
    r"\b(?:with\s+(?:at\s+least\s+one\s+)?(?:progressive|new|active|measurable|confirmed|documented)?\s*"
    r"(?:or\s+new\s+)?brain\s+metastas(?:is|es)|"
    r"at\s+least\s+one\s+(?:progressive|new|measurable)\s+(?:or\s+new\s+)?brain\s+metastas(?:is|es)|"
    r"documented\s+brain\s+metastas(?:is|es))\b",
    re.IGNORECASE,
)
_CRIT_EXCLUSIVE_SITE_RE = re.compile(
    r"\b(?:confined|limited|restricted)\s+(?:exclusively|solely|only)\s+to\s+(?:the\s+)?(liver|bone|lung|brain)\b|"
    r"\b(liver|bone|lung|brain)[-\s]only\s+(?:metastatic\s+)?disease\b",
    re.IGNORECASE,
)
_CRIT_TREATMENT_NAIVE_RE = re.compile(
    r"\b(?:did\s+not\s+receive\s+any\s+(?:prior\s+)?(?:systemic\s+)?therap(?:y|ies)|"
    r"no\s+prior\s+(?:systemic\s+)?(?:anti[-\s]?cancer\s+|anti[-\s]?tumor\s+)?therap(?:y|ies)|"
    r"treatment[-\s]?naive|previously\s+untreated|"
    r"(?:eligible\s+for|scheduled\s+to\s+initiate)\s+(?:a\s+)?first[-\s]?line\s+treatment)\b",
    re.IGNORECASE,
)
_CRIT_CURRENT_AI_RE = re.compile(
    r"\bcurrently\s+receiving\s+(?:adjuvant\s+)?(?:aromatase\s+inhibitor|ai\s+therapy|anastrozole|letrozole|exemestane)\b",
    re.IGNORECASE,
)
_CRIT_AT_LEAST_PRIOR_RE = re.compile(
    r"\bat\s+least\s+(\d+|one|two|three)\s+prior\s+"
    r"(?:standard\s+of\s+care\s+)?(?:lines?\s+of\s+)?(?:systemic\s+)?therap(?:y|ies)\b",
    re.IGNORECASE,
)
_CRIT_EXC_PRIOR_SYSTEMIC_MET_RE = re.compile(
    r"\b(?:previous|prior)\s+systemic\s+(?:treatment|therapy)\s+for\s+metastatic\b",
    re.IGNORECASE,
)
_CRIT_PREGNANCY_RE = re.compile(
    r"\b(?:pregnant|pregnancy|lactating|breastfeeding)\b", re.IGNORECASE
)
_CRIT_PREGNANCY_TEST_OR_CONTRA_RE = re.compile(
    r"\b(?:pregnancy\s+test|contracept|abstain\s+from\s+heterosexual)\b", re.IGNORECASE
)
_CRIT_CONCOMITANT_UNVERIFIED_CARDIAC_RE = re.compile(
    r"\b(?:qtc|qt\s+interval|arrhythmia|myocardial\s+infarction|angina|pulmonary\s+disease|"
    r"kidney\s+disease|liver\s+disease|uncontrolled\s+htn|hypertension)\b",
    re.IGNORECASE,
)
_CRIT_ULN_RE = re.compile(r"\b(?:uln|upper\s+limit\s+of\s+normal)\b", re.IGNORECASE)

# Criteria that require clinical/operational facts never inferred from generic disease terms alone
_UNDOCUMENTED_GUARD_RE = re.compile(
    r"\b(?:"
    r"informed\s+consent|hipaa|ffpe|archived\s+(?:metastatic\s+)?tumor\s+sample|"
    r"eligible\s+to\s+biopsy|accessible\s+for\s+safe\s+biopsy|"
    r"recist|measurable\s+(?:or\s+(?:an?\s+)?(?:clinically\s+)?)?evaluable\s+disease|"
    r"fdg\s+pet|pet/ct|ctdna|safir\s*03|ai\s+resistant|ai\s+sensitive|de[-\s]?novo\s+metastatic|"
    r"lvef|left\s+ventricular\s+ejection|qtc|triplicate\s*12[-\s]?lead|troponin|"
    r"ast\b|alt\b|aminotransferase|serum\s+albumin|blood\s+clotting|prothrombin|inr\b|"
    r"washout|swallow\s+tablets|willing\s+and\s+able\s+to\s+comply|"
    r"national\s+health\s+care\s+system|visceral\s+crisis|curative\s+intent|"
    r"bpi\s+average\s+pain|musculoskeletal\s+pain|analgesic\s+medications|"
    r"hydroxychloroquine|chloroquine|retinopathy|g6pd|porphyria|psoriasis|"
    r"antiepileptic|inflammatory\s+arthritis|corticosteroids|dexamethasone|"
    r"co[-\s]?enroll|psychiatric|suicidality|suicidal|unsuitable\s+for\s+study|"
    r"interstitial\s+lung\s+disease|\bild\b|pneumonitis|hypersensitivity|"
    r"deprived\s+of\s+their\s+liberty|guardianship|geographic\s+factors|"
    r"unresolved\s+toxicities|grade\s*<=?\s*1|other\s+(?:active\s+|invasive\s+)?malignanc|"
    r"prior\s+or\s+concurrent\s+malignanc|malignancies\s+within|"
    r"hepatitis\s+[bc]|hbv|hcv|hiv|tuberculosis|active\s+infection|"
    r"pulmonary\s+compromise|spinal\s+cord\s+compression|leptomeningeal|"
    r"major\s+surgery|radiotherapy|cyp3a4|oatp|pimozide|cisapride|"
    r"live,?\s+attenuated\s+vaccine|therapeutic\s+clinical\s+study|"
    r"investigational\s+drug|substance\s+abuse|dependent\s+relationship|"
    r"peripheral\s+neuropathy|pancreatitis|seizures|mri\s+of\s+the\s+brain|"
    r"adequate\s+(?:organ|bone\s+marrow|hepatic|renal)\s+function|"
    r"contracept|childbearing\s+potential|investigator(?:'s)?\s+(?:opinion|judgment|discretion)|"
    r"intracranial\s+disease\s+only|ovarian\s+suppression"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RuleDecision:
    """Deterministic verdict returned by the neurosymbolic rule engine."""

    verdict: VerdictLabel
    confidence: float
    reason: str
    rule_id: str


@dataclass
class ClinicalFacts:
    """Structured facts extracted deterministically from patient clinical text."""

    age: int | None = None
    sex: str | None = None
    postmenopausal: bool = False
    ecog: int | None = None
    prior_lines: int | None = None
    settings: set[str] = field(default_factory=set)
    markers: dict[str, set[str]] = field(default_factory=dict)
    her2_low: bool = False
    labs: dict[str, float] = field(default_factory=dict)
    affirmed_sites: set[str] = field(default_factory=set)
    negated_sites: set[str] = field(default_factory=set)
    received_therapies: set[str] = field(default_factory=set)
    negated_therapies: set[str] = field(default_factory=set)
    affirmed_comorbidities: set[str] = field(default_factory=set)
    negated_comorbidities: set[str] = field(default_factory=set)


def _window_before(text: str, start: int, max_chars: int = 65) -> str:
    """Return local clause text immediately preceding match start."""
    chunk = text[max(0, start - max_chars) : start]
    breaks = list(_CLAUSE_BREAK_RE.finditer(chunk))
    if breaks:
        chunk = chunk[breaks[-1].end() :]
    return chunk


def is_term_negated(text: str, match_start: int) -> bool:
    """Return True if a negation cue precedes match_start within the same clause."""
    prefix = _window_before(text, match_start, max_chars=65)
    return bool(_NEGATION_PREFIX_RE.search(prefix))


def _is_family_context(text: str, start: int, end: int) -> bool:
    clause_start = max(0, text.rfind(".", 0, start) + 1, text.rfind("\n", 0, start) + 1)
    next_dot = text.find(".", end)
    next_nl = text.find("\n", end)
    ends = [p for p in (next_dot, next_nl) if p != -1]
    clause_end = min(ends) if ends else len(text)
    return bool(_FAMILY_HISTORY_RE.search(text[clause_start:clause_end]))


def _to_cells_per_ul(raw_num: str, raw_unit_span: str, default_small_is_10e9: bool = True) -> float:
    val = float(raw_num.replace(",", ""))
    u = raw_unit_span.lower()
    if any(tok in u for tok in ("10^9", "109", "10^3", "103", "k/")):
        return val * 1000.0
    if "/ul" in u or "/µl" in u or "/μl" in u or "/mm" in u:
        return val
    if default_small_is_10e9 and val < 500.0:
        return val * 1000.0
    return val


def extract_clinical_facts(text: str) -> ClinicalFacts:
    """Parse high-precision clinical facts (with negation scope and normalized units)."""
    raw = text or ""
    low = raw.lower()
    facts = ClinicalFacts()

    age_m = _AGE_EXTRACT_RE.search(raw)
    if age_m:
        facts.age = int(age_m.group(1) or age_m.group(2))

    if re.search(r"\b(?:woman|women|female)\b", low):
        facts.sex = "FEMALE"
    elif re.search(r"\b(?:man|men|male)\b", low):
        facts.sex = "MALE"

    facts.postmenopausal = bool(_POSTMENOPAUSAL_RE.search(raw))

    ecog_m = _ECOG_EXTRACT_RE.search(raw)
    if ecog_m:
        facts.ecog = int(ecog_m.group(1))

    lines_m = _PRIOR_LINES_RE.search(raw)
    if lines_m:
        tok = lines_m.group(1).lower()
        facts.prior_lines = int(tok) if tok.isdigit() else _WORD_TO_INT.get(tok)

    facts.settings = extract_settings(raw)
    facts.markers = {k: set(v) for k, v in extract_markers(raw).items()}
    facts.her2_low = bool(_CRIT_HER2_LOW_RE.search(raw))

    # Derive HR status from ER/PR when not stated directly
    if "hr" not in facts.markers:
        er_signs = facts.markers.get("er", set())
        pr_signs = facts.markers.get("pr", set())
        if "pos" in er_signs or "pos" in pr_signs:
            facts.markers["hr"] = {"pos"}
        elif er_signs == {"neg"} and pr_signs == {"neg"}:
            facts.markers["hr"] = {"neg"}

    # Normalized laboratory values
    hgb_m = _HGB_RE.search(raw)
    if hgb_m:
        val = float(hgb_m.group(1))
        unit = hgb_m.group(2).lower()
        facts.labs["hemoglobin_g_dl"] = val / 10.0 if unit == "g/l" else val

    anc_m = _ANC_RE.search(raw)
    if anc_m:
        facts.labs["anc_per_ul"] = _to_cells_per_ul(anc_m.group(1), anc_m.group(0))

    plt_m = _PLT_RE.search(raw)
    if plt_m:
        facts.labs["platelets_per_ul"] = _to_cells_per_ul(plt_m.group(1), plt_m.group(0))

    creat_m = _CREAT_RE.search(raw)
    if creat_m:
        facts.labs["creatinine_mg_dl"] = float(creat_m.group(1))

    bili_m = _BILI_RE.search(raw)
    if bili_m:
        facts.labs["bilirubin_mg_dl"] = float(bili_m.group(1))

    lvef_m = _LVEF_RE.search(raw)
    if lvef_m:
        facts.labs["lvef_pct"] = float(lvef_m.group(1))

    # Metastatic sites (affirmed vs negated)
    for m in _SITE_PATTERNS["brain"].finditer(raw):
        if is_term_negated(raw, m.start()):
            facts.negated_sites.add("brain")
        else:
            facts.affirmed_sites.add("brain")

    for sent in re.split(r"[.!?\n]+", raw):
        if _METASTATIC_SITE_CLAUSE_RE.search(sent):
            for site in ("liver", "bone", "lung"):
                for m in _SITE_PATTERNS[site].finditer(sent):
                    if is_term_negated(sent, m.start()):
                        facts.negated_sites.add(site)
                    else:
                        facts.affirmed_sites.add(site)

    # Therapies (received vs negated)
    for drug, pat in _THERAPY_PATTERNS.items():
        for m in pat.finditer(raw):
            if is_term_negated(raw, m.start()):
                facts.negated_therapies.add(drug)
            else:
                facts.received_therapies.add(drug)

    # Comorbidities (affirmed vs negated, ignoring family history)
    for cond, pat in _COMORBIDITY_PATTERNS.items():
        for m in pat.finditer(raw):
            if _is_family_context(raw, m.start(), m.end()):
                continue
            if is_term_negated(raw, m.start()):
                facts.negated_comorbidities.add(cond)
            else:
                facts.affirmed_comorbidities.add(cond)

    return facts


def _is_compound_paragraph(criterion_text: str) -> bool:
    """Detect long multi-requirement paragraphs bundling consent/biopsy/labs together."""
    if len(criterion_text) > 320:
        return True
    domains = sum(
        1
        for pat in (
            r"\bage\b",
            r"\becog\b",
            r"\binformed\s+consent\b",
            r"\bbiopsy\b",
            r"\b(?:anc|neutrophil|platelets?|hemoglobin)\b",
            r"\bpregnan",
        )
        if re.search(pat, criterion_text, re.IGNORECASE)
    )
    return domains >= 3


def _eval_lab_criterion(facts: ClinicalFacts, crit: str) -> RuleDecision | None:
    """Evaluate single-focus absolute laboratory threshold criteria with unit conversion."""
    low = crit.lower()

    # Keep ULN-relative criteria UNKNOWN when institutional ULN is unavailable
    if _CRIT_ULN_RE.search(low) and any(
        tok in low for tok in ("creatinine", "bilirubin", "ast", "alt", "aminotransferase", "transaminase", "inr", "pt")
    ):
        return RuleDecision(
            verdict="UNKNOWN",
            confidence=0.95,
            reason="Rule engine: ULN-relative lab threshold requires institutional ULN reference range.",
            rule_id="lab_uln_abstention",
        )

    # Hemoglobin >= X g/dL
    if any(tok in low for tok in ("hemoglobin", "haemoglobin", "hgb")):
        hgb = facts.labs.get("hemoglobin_g_dl")
        m = re.search(r"(?:>=|≥|>)\s*(\d+(?:\.\d+)?)\s*(g/d?l|g/l)", low)
        if hgb is not None and m:
            thresh = float(m.group(1))
            if m.group(2) == "g/l":
                thresh /= 10.0
            ok = hgb >= thresh
            return RuleDecision(
                verdict="MET" if ok else "NOT_MET",
                confidence=0.98,
                reason=f"Rule engine: Hemoglobin {hgb:.1f} g/dL {'meets' if ok else 'fails'} >= {thresh:.1f} g/dL.",
                rule_id="lab_hemoglobin_threshold",
            )
        return RuleDecision(
            verdict="UNKNOWN",
            confidence=0.95,
            reason="Rule engine: Hemoglobin value or absolute cutoff missing.",
            rule_id="lab_hemoglobin_missing",
        )

    # ANC >= X /uL or 10^9/L
    if "neutrophil" in low or re.search(r"\banc\b", low):
        anc = facts.labs.get("anc_per_ul")
        m = re.search(
            r"(?:>=|≥|>)\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*"
            r"(?:(?:x|×|\*)\s*10\^?[39]\s*/\s*l|k\s*/\s*(?:u|µ|μ)?l|/\s*(?:u|µ|μ)l|/\s*mm[3³±])",
            low,
        )
        if anc is not None and m:
            thresh = _to_cells_per_ul(m.group(1), m.group(0))
            ok = anc >= thresh
            return RuleDecision(
                verdict="MET" if ok else "NOT_MET",
                confidence=0.98,
                reason=f"Rule engine: ANC {anc:,.0f}/uL {'meets' if ok else 'fails'} >= {thresh:,.0f}/uL.",
                rule_id="lab_anc_threshold",
            )
        return RuleDecision(
            verdict="UNKNOWN",
            confidence=0.95,
            reason="Rule engine: ANC value or absolute cutoff missing.",
            rule_id="lab_anc_missing",
        )

    # Platelets >= X /uL or 10^9/L
    if "platelet" in low:
        plt = facts.labs.get("platelets_per_ul")
        m = re.search(
            r"(?:>=|≥|>)\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*"
            r"(?:(?:x|×|\*)\s*10\^?[39]\s*/\s*l|k\s*/\s*(?:u|µ|μ)?l|/\s*(?:u|µ|μ)l|/\s*mm[3³±])",
            low,
        )
        if plt is not None and m:
            thresh = _to_cells_per_ul(m.group(1), m.group(0))
            ok = plt >= thresh
            return RuleDecision(
                verdict="MET" if ok else "NOT_MET",
                confidence=0.98,
                reason=f"Rule engine: Platelets {plt:,.0f}/uL {'meets' if ok else 'fails'} >= {thresh:,.0f}/uL.",
                rule_id="lab_platelets_threshold",
            )
        return RuleDecision(
            verdict="UNKNOWN",
            confidence=0.95,
            reason="Rule engine: Platelet value or absolute cutoff missing.",
            rule_id="lab_platelets_missing",
        )

    return None


def evaluate_criterion_rule(
    facts: ClinicalFacts,
    kind: str,
    criterion_text: str,
    *,
    use_abstention_guard: bool = True,
) -> RuleDecision | None:
    """Evaluate deterministic neurosymbolic rules for one trial criterion.

    Returns a RuleDecision (MET, NOT_MET, or abstention-locked UNKNOWN) when a
    high-precision rule applies, or None to delegate to the calibrated neural model.
    """
    crit = (criterion_text or "").strip()
    if not crit:
        return RuleDecision("UNKNOWN", 0.99, "Rule engine: empty criterion text.", "empty_criterion")
    low = crit.lower()
    k = (kind or "unknown").lower()
    compound = _is_compound_paragraph(crit)

    # ------------------------------------------------------------------
    # 1. HIGH-PRECISION CONTRADICTION & CLINICAL LOGIC RULES (run first)
    # ------------------------------------------------------------------

    # 1a. Brain metastasis requirement vs explicit negation
    if k != "exclusion" and _CRIT_BRAIN_MET_REQ_RE.search(crit) and "brain" in facts.negated_sites:
        return RuleDecision(
            verdict="NOT_MET",
            confidence=0.99,
            reason="Rule engine: Criterion requires brain metastasis, but chart explicitly negates brain metastases.",
            rule_id="site_brain_met_negated",
        )

    # 1b. Single-organ metastatic exclusivity vs multi-site disease (e.g., liver-only vs liver+bone)
    excl_site_m = _CRIT_EXCLUSIVE_SITE_RE.search(crit)
    if excl_site_m:
        only_organ = (excl_site_m.group(1) or excl_site_m.group(2)).lower()
        other_sites = facts.affirmed_sites - {only_organ}
        if other_sites:
            return RuleDecision(
                verdict="NOT_MET",
                confidence=0.98,
                reason=(
                    f"Rule engine: Criterion specifies disease confined exclusively to {only_organ}, "
                    f"but chart documents additional site(s): {', '.join(sorted(other_sites))}."
                ),
                rule_id="site_exclusivity_conflict",
            )

    # 1c. Biomarker rules: HER2-low vs HER2+, HR-positive vs ER-/PR-, explicit marker conflicts
    if k != "exclusion":
        if (
            _CRIT_HER2_LOW_RE.search(crit)
            and not _CRIT_HER2_POS_ALLOWED_RE.search(crit)
            and facts.markers.get("her2") == {"pos"}
            and not facts.her2_low
        ):
            return RuleDecision(
                verdict="NOT_MET",
                confidence=0.98,
                reason="Rule engine: Criterion requires HER2-low/ultra-low, but patient is HER2-positive.",
                rule_id="biomarker_her2_low_conflict",
            )

        if (
            _CRIT_HR_POS_RE.search(crit)
            and not _CRIT_HR_NEG_ALLOWED_RE.search(crit)
            and facts.markers.get("hr") == {"neg"}
        ):
            return RuleDecision(
                verdict="NOT_MET",
                confidence=0.99,
                reason="Rule engine: Criterion requires HR-positive disease, but patient is ER-negative and PR-negative.",
                rule_id="biomarker_hr_conflict",
            )

        c_markers = extract_markers(crit)
        if c_markers and not re.search(r"\bregardless\s+of\b|\bany\s+(?:er|pr|her2|hr)\b", low):
            for marker, c_signs in c_markers.items():
                # Skip if criterion allows both positive and negative for this marker
                if len(c_signs) > 1:
                    continue
                # Skip ER/PR "or" clauses if the other hormone receptor could satisfy it
                if marker in ("er", "pr") and re.search(
                    r"\b(?:er|estrogen\s+receptor)[^.\n]{0,25}\bor\b[^.\n]{0,25}(?:pr|progesterone\s+receptor)\b",
                    low,
                ):
                    if facts.markers.get("hr") == {"neg"} and c_signs == {"pos"}:
                        return RuleDecision(
                            verdict="NOT_MET",
                            confidence=0.98,
                            reason="Rule engine: Criterion requires ER+ or PR+, but patient is ER- and PR-.",
                            rule_id="biomarker_er_pr_or_conflict",
                        )
                    continue
                p_signs = facts.markers.get(marker)
                if p_signs and not (p_signs & c_signs):
                    return RuleDecision(
                        verdict="NOT_MET",
                        confidence=0.98,
                        reason=f"Rule engine: {marker.upper()} polarity mismatch between chart and criterion.",
                        rule_id=f"biomarker_{marker}_conflict",
                    )

    # 1d. Early-stage (DCIS / Stage I-III) vs metastatic / Stage IV patient
    if (
        k != "exclusion"
        and _CRIT_EARLY_STAGE_RE.search(crit)
        and not _CRIT_METASTATIC_WORD_RE.search(crit)
        and "metastatic" in facts.settings
    ):
        return RuleDecision(
            verdict="NOT_MET",
            confidence=0.98,
            reason="Rule engine: Criterion restricts to early-stage/DCIS (Stage I-III), but patient has metastatic disease.",
            rule_id="stage_early_vs_metastatic",
        )

    # 1e. Treatment-naive / first-line inclusion vs pretreated patient
    if (
        k != "exclusion"
        and _CRIT_TREATMENT_NAIVE_RE.search(crit)
        and facts.prior_lines is not None
        and facts.prior_lines >= 1
    ):
        return RuleDecision(
            verdict="NOT_MET",
            confidence=0.98,
            reason=f"Rule engine: Criterion requires treatment-naive/first-line setting, but chart documents {facts.prior_lines} prior line(s).",
            rule_id="prior_lines_naive_conflict",
        )

    # 1f. Currently receiving adjuvant aromatase inhibitor vs metastatic patient not on AI
    if (
        k != "exclusion"
        and _CRIT_CURRENT_AI_RE.search(crit)
        and "metastatic" in facts.settings
        and "ai" not in facts.received_therapies
    ):
        return RuleDecision(
            verdict="NOT_MET",
            confidence=0.96,
            reason="Rule engine: Criterion requires ongoing adjuvant aromatase inhibitor therapy, inconsistent with metastatic non-AI history.",
            rule_id="current_adjuvant_ai_conflict",
        )

    # 1g. Exclusion: prior exposure to specific negated drug class(es) (e.g., ADC / CDK4/6i)
    if k == "exclusion":
        if _CRIT_EXC_PRIOR_SYSTEMIC_MET_RE.search(crit):
            if facts.prior_lines is not None and facts.prior_lines >= 1 and "metastatic" in facts.settings:
                return RuleDecision(
                    verdict="MET",
                    confidence=0.97,
                    reason=f"Rule engine: Exclusion applies; chart documents {facts.prior_lines} prior systemic therapy line(s) for metastatic disease.",
                    rule_id="exclusion_prior_systemic_metastatic",
                )
        elif re.search(r"\b(?:prior|previous)\s+(?:exposure|treatment|therapy|use)\b", low):
            mentioned_drugs = [
                drug for drug, pat in _THERAPY_PATTERNS.items() if pat.search(crit)
            ]
            if mentioned_drugs:
                if any(d in facts.received_therapies for d in mentioned_drugs):
                    hit = [d for d in mentioned_drugs if d in facts.received_therapies]
                    return RuleDecision(
                        verdict="MET",
                        confidence=0.97,
                        reason=f"Rule engine: Exclusion applies; chart documents prior {', '.join(hit)}.",
                        rule_id="exclusion_received_prior_therapy",
                    )
                if all(d in facts.negated_therapies for d in mentioned_drugs):
                    return RuleDecision(
                        verdict="NOT_MET",
                        confidence=0.98,
                        reason=(
                            "Rule engine: Exclusion not met; chart explicitly negates prior "
                            f"{', '.join(mentioned_drugs)}."
                        ),
                        rule_id="exclusion_negated_prior_therapy",
                    )

    # 1h. Inclusion: requires specific drug explicitly negated in chart
    if k != "exclusion" and re.search(
        r"\bmust\s+have\s+(?:previously\s+)?received\b|\bprior\s+(?:treatment|therapy)\s+with\b",
        low,
    ):
        mentioned_drugs = [drug for drug, pat in _THERAPY_PATTERNS.items() if pat.search(crit)]
        negated_hits = [d for d in mentioned_drugs if d in facts.negated_therapies]
        if negated_hits:
            if re.search(r"\b(?:waived|intolerab|allerg)\b", low):
                return RuleDecision(
                    verdict="UNKNOWN",
                    confidence=0.95,
                    reason=(
                        f"Rule engine: Chart negates prior {', '.join(negated_hits)}; "
                        "allergy/intolerability waiver requires clinician verification."
                    ),
                    rule_id="inclusion_negated_drug_waiver_check",
                )
            return RuleDecision(
                verdict="NOT_MET",
                confidence=0.97,
                reason=f"Rule engine: Criterion requires prior {', '.join(negated_hits)}, explicitly negated in chart.",
                rule_id="inclusion_negated_prior_therapy",
            )

    # 1i. Single-focus prior lines requirement ("At least 1 prior standard of care therapy...")
    if k != "exclusion" and not compound:
        at_least_m = _CRIT_AT_LEAST_PRIOR_RE.search(crit)
        if at_least_m and facts.prior_lines is not None and not any(
            pat.search(crit) for pat in _THERAPY_PATTERNS.values()
        ):
            tok = at_least_m.group(1).lower()
            req_n = int(tok) if tok.isdigit() else _WORD_TO_INT.get(tok, 1)
            ok = facts.prior_lines >= req_n
            return RuleDecision(
                verdict="MET" if ok else "NOT_MET",
                confidence=0.97,
                reason=f"Rule engine: {facts.prior_lines} prior line(s) {'meets' if ok else 'fails'} >= {req_n} required.",
                rule_id="prior_lines_minimum",
            )

    # 1j. Pregnancy / breastfeeding exclusion for postmenopausal or male patient
    if _CRIT_PREGNANCY_RE.search(crit) and not compound:
        if facts.postmenopausal or facts.sex == "MALE":
            if not _CRIT_PREGNANCY_TEST_OR_CONTRA_RE.search(crit) or "physiologically postmenopausal" in low:
                who = "postmenopausal" if facts.postmenopausal else "male"
                return RuleDecision(
                    verdict="NOT_MET",
                    confidence=0.98,
                    reason=f"Rule engine: Pregnancy/lactation criterion not applicable to {who} patient.",
                    rule_id="pregnancy_not_applicable",
                )

    # 1k. Single-focus congestive heart failure criterion vs negated heart failure
    if (
        not compound
        and _COMORBIDITY_PATTERNS["heart_failure"].search(crit)
        and not _CRIT_CONCOMITANT_UNVERIFIED_CARDIAC_RE.search(crit)
        and "heart_failure" in facts.negated_comorbidities
    ):
        return RuleDecision(
            verdict="NOT_MET",
            confidence=0.98,
            reason="Rule engine: Chart explicitly documents no history of heart failure.",
            rule_id="comorbidity_chf_negated",
        )

    # ------------------------------------------------------------------
    # 2. SINGLE-FOCUS NUMERIC CRITERIA (Age, ECOG, Normalized Labs)
    # ------------------------------------------------------------------
    if not compound:
        # 2a. Age criterion
        if re.search(r"\b(?:age[ds]?|years?\s*(?:of\s*age)?\s*(?:or\s*older)?)\b", low) and not re.search(
            r"\b(?:malignanc|within\s+\d+\s+years|amenorrhea|survival|follow[-\s]?up|therapy|months|gestational|weeks?|resident|residing|living\s+in|study\s+area)\b",
            low,
        ):
            range_m = _CRIT_AGE_RANGE_RE.search(crit)
            min_m = _CRIT_AGE_MIN_RE.search(crit)
            max_m = _CRIT_AGE_MAX_RE.search(crit)
            if range_m or min_m or max_m:
                if facts.age is None:
                    return RuleDecision(
                        "UNKNOWN", 0.95, "Rule engine: Patient age not documented.", "age_missing"
                    )
                min_age = int(range_m.group(1)) if range_m else (
                    int(next(g for g in min_m.groups() if g is not None)) if min_m else None
                )
                max_age = int(range_m.group(2)) if range_m else (int(max_m.group(1)) if max_m else None)
                ok = True
                if min_age is not None and facts.age < min_age:
                    ok = False
                if max_age is not None and facts.age > max_age:
                    ok = False
                bounds = (
                    f"{min_age}-{max_age}"
                    if (min_age is not None and max_age is not None)
                    else (f">={min_age}" if min_age is not None else f"<={max_age}")
                )
                return RuleDecision(
                    verdict="MET" if ok else "NOT_MET",
                    confidence=0.99,
                    reason=f"Rule engine: Age {facts.age} {'meets' if ok else 'fails'} {bounds} years.",
                    rule_id="numeric_age_threshold",
                )

        # 2b. ECOG Performance Status
        ecog_m = _CRIT_ECOG_RE.search(crit)
        if ecog_m:
            if facts.ecog is None:
                return RuleDecision(
                    "UNKNOWN", 0.95, "Rule engine: Patient ECOG status not documented.", "ecog_missing"
                )
            if ecog_m.group(1) is not None:
                max_ecog = int(ecog_m.group(1))
            elif ecog_m.group(2) is not None:
                max_ecog = int(ecog_m.group(2))
            else:
                max_ecog = int(ecog_m.group(3)) - 1
            ok = facts.ecog <= max_ecog
            return RuleDecision(
                verdict="MET" if ok else "NOT_MET",
                confidence=0.99,
                reason=f"Rule engine: ECOG {facts.ecog} {'meets' if ok else 'fails'} <= {max_ecog}.",
                rule_id="numeric_ecog_threshold",
            )

        # 2c. Laboratory thresholds (normalized units + ULN abstention)
        lab_decision = _eval_lab_criterion(facts, crit)
        if lab_decision is not None:
            return lab_decision

    # ------------------------------------------------------------------
    # 3. ABSTENTION LOCK FOR UNDOCUMENTED OPERATIONAL / COMPOUND CRITERIA
    # ------------------------------------------------------------------
    if use_abstention_guard and (_UNDOCUMENTED_GUARD_RE.search(crit) or compound):
        return RuleDecision(
            verdict="UNKNOWN",
            confidence=0.96,
            reason="Rule engine: Criterion requires operational, procedural, or undocumented clinical evidence; abstaining for clinician review.",
            rule_id="undocumented_abstention_guard",
        )

    # ------------------------------------------------------------------
    # 4. DELEGATE REMAINING SEMANTIC CRITERIA TO CALIBRATED NEURAL MODEL
    # ------------------------------------------------------------------
    return None
