from __future__ import annotations

from pydantic import BaseModel, Field


class CreditApplication(BaseModel):
    person_age: float = Field(..., ge=18, le=100)
    person_income: float = Field(..., gt=0)
    person_home_ownership: str
    person_emp_length: float | None = Field(default=None, ge=0, le=60)
    loan_intent: str
    loan_grade: str
    loan_amnt: float = Field(..., gt=0)
    loan_int_rate: float | None = Field(default=None, ge=0)
    loan_percent_income: float = Field(..., ge=0, le=1)
    cb_person_default_on_file: str
    cb_person_cred_hist_length: float = Field(..., ge=0)


class PredictionResponse(BaseModel):
    probability_default: float
    classification: int
    risk_level: str
    recommended_action: str
    threshold_used: float
