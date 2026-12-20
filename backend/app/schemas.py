from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


Severity = Literal["critical", "high", "medium", "low"]
RiskLevel = Literal["critical", "high", "caution", "low"]
FindingCategory = Literal[
    "financial",
    "communication",
    "urgency",
    "compensation",
    "identity_pii",
    "domain_impersonation",
    "nlp_pattern",
]


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=100_000, description="Job offer, email, or posting text")
    company_name: str | None = Field(default=None, max_length=200)
    recruiter_email: str | None = Field(default=None, max_length=320)
    job_url: str | None = Field(default=None, max_length=2048)
    run_live_domain_checks: bool = Field(default=True, description="Perform live DNS and RDAP verification")


class TextSpan(BaseModel):
    start: int
    end: int
    matched_text: str


class Finding(BaseModel):
    id: str
    category: FindingCategory
    severity: Severity
    weight: int
    title: str
    explanation: str
    recommendation: str
    spans: list[TextSpan] = Field(default_factory=list)


class DomainVerificationResult(BaseModel):
    domain: str
    source: str  # recruiter_email, job_url, text_email, text_url
    is_free_email_provider: bool = False
    is_suspicious_tld: bool = False
    impersonation_target: str | None = None
    impersonation_reason: str | None = None
    has_mx_records: bool | None = None
    has_a_records: bool | None = None
    has_spf: bool | None = None
    has_dmarc: bool | None = None
    registrar: str | None = None
    created_date: str | None = None
    domain_age_days: int | None = None
    lookup_status: Literal["verified", "partial", "offline_or_timeout", "skipped"] = "skipped"
    notes: list[str] = Field(default_factory=list)


class ExtractedEntities(BaseModel):
    emails: list[str] = Field(default_factory=list)
    urls: list[str] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)
    phones: list[str] = Field(default_factory=list)
    messaging_handles: list[str] = Field(default_factory=list)
    compensation_mentions: list[str] = Field(default_factory=list)


class NlpTokenContribution(BaseModel):
    token: str
    weight: float
    direction: Literal["scam", "legitimate"]


class NlpAssessment(BaseModel):
    scam_probability: float = Field(..., ge=0.0, le=1.0)
    predicted_label: Literal["scam", "legitimate"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    top_scam_signals: list[NlpTokenContribution] = Field(default_factory=list)
    top_legit_signals: list[NlpTokenContribution] = Field(default_factory=list)


class CategoryScore(BaseModel):
    category: FindingCategory
    label: str
    score: int
    max_score: int
    finding_count: int


class ChecklistItem(BaseModel):
    id: str
    label: str
    priority: Literal["must_do", "recommended"]
    completed: bool = False


class AnalyzeResponse(BaseModel):
    risk_score: int = Field(..., ge=0, le=100)
    risk_level: RiskLevel
    verdict_title: str
    verdict_summary: str
    heuristic_score: int = Field(..., ge=0, le=100)
    nlp_assessment: NlpAssessment
    findings: list[Finding]
    category_breakdown: list[CategoryScore]
    entities: ExtractedEntities
    domain_checks: list[DomainVerificationResult]
    checklist: list[ChecklistItem]
    safe_reply_template: str
    extracted_text: str | None = None
    file_metadata: dict[str, str] | None = None


class SampleOffer(BaseModel):
    id: str
    title: str
    badge: str
    company_name: str
    recruiter_email: str
    job_url: str
    text: str
