from pydantic import BaseModel


class SummaryStats(BaseModel):
    total_patients: int
    total_assessments: int
    critical_count: int
    moderate_count: int
    stable_count: int
    overrides_logged: int
    villages_covered: int


class TriageTrendPoint(BaseModel):
    day: str
    critical: int
    moderate: int
    stable: int


class VillageCaseload(BaseModel):
    village: str
    cases: int


class TriageSplitSlice(BaseModel):
    name: str
    value: int
    color: str
