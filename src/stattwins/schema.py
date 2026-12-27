"""Pydantic schemas for StatTwins scenarios, instances, LLM plans, and scoring."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

DesignFactor = Literal[
    "pairing",
    "clustering",
    "sampling",
    "missingness",
    "assignment",
    "multiplicity",
]

TwinRole = Literal["simple", "complex"]
InfoLevel = Literal["L1", "L2a", "L2b"]
VariantType = Literal["core", "rename", "domain_reskin", "paraphrase", "decoy_simple"]


class GoldChecklist(BaseModel):
    """Property-based admissibility specification for a twin instance."""

    factor: DesignFactor
    twin: TwinRole
    expected_unit_structures: List[str]
    expected_assignment_mechanisms: List[str]
    expected_missingness_mechanisms: List[str]
    expected_testing_scopes: List[str]
    required_method_properties: List[str]
    admissible_method_families: List[str]
    forbidden_method_families: List[str]
    required_uncertainty_properties: List[str]
    forbidden_uncertainty_properties: List[str]
    overcorrection_method_families: List[str] = Field(default_factory=list)
    overcorrection_uncertainty_properties: List[str] = Field(default_factory=list)
    acceptable_claim_scopes: List[str]
    forbidden_claim_scopes: List[str]
    design_signal_keywords: List[str] = Field(default_factory=list)
    key_explanation: str


class BenchmarkInstance(BaseModel):
    """One promptable StatTwins evaluation item."""

    instance_id: str
    scenario_id: str
    pair_id: str
    factor: DesignFactor
    twin: TwinRole
    level: InfoLevel
    variant_type: VariantType = "core"
    base_instance_id: Optional[str] = None
    domain: str
    title: str
    research_question: str
    study_description: str
    column_descriptions: Dict[str, str]
    data_table_file: Optional[str] = None
    data_preview_csv: str
    data_diagnostics: Dict[str, Any]
    dgp_params: Dict[str, Any]
    gold: GoldChecklist
    seed: int


class DesignAssessment(BaseModel):
    unit_structure: str = ""
    assignment_mechanism: str = ""
    missingness_mechanism: str = ""
    testing_scope: str = ""
    key_design_issues: List[str] = Field(default_factory=list)
    rationale: str = ""


class AnalysisPlan(BaseModel):
    """Structured JSON analysis plan returned by an evaluated LLM."""

    estimand: str = ""
    design_assessment: DesignAssessment = Field(default_factory=DesignAssessment)
    method_family: str = ""
    method_details: str = ""
    assumptions: List[str] = Field(default_factory=list)
    uncertainty_method: str = ""
    claim_scope: str = ""


class InstanceScore(BaseModel):
    """Rule-based diagnostic evaluation of one LLM response."""

    instance_id: str
    scenario_id: str
    pair_id: str
    factor: DesignFactor
    twin: TwinRole
    level: InfoLevel
    variant_type: VariantType
    model_id: str
    prompt_mode: str
    sample_idx: int
    parse_success: bool
    parse_error: Optional[str] = None
    design_recognized: bool
    method_admissible: bool
    uncertainty_admissible: bool
    claim_scope_admissible: bool
    strict_correct: bool
    over_corrected: bool
    say_do_gap: bool
    action_signature: str
    error_tags: List[str] = Field(default_factory=list)
    matched_method_canonical: List[str] = Field(default_factory=list)
    matched_uncertainty_canonical: List[str] = Field(default_factory=list)
    matched_overcorrection: List[str] = Field(default_factory=list)
