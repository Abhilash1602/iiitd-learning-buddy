"""Career-trajectory decision tree returned by the trajectory tool and rendered by the UI."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

NodeKind = Literal["root", "scenario", "goal", "courses", "skills", "labs", "plan", "note"]
DataQuality = Literal["ok", "low", "insufficient", "n/a"]


class TrajectoryNode(BaseModel):
    id: str
    label: str
    kind: NodeKind
    rate: Optional[float] = None  # historical rate (0-1), rounded; None when not estimable
    interval: Optional[list[float]] = None  # 80% credible interval
    n_band: str = ""  # sample size band, e.g. "10-24"
    data_quality: DataQuality = "n/a"
    evidence: list[str] = Field(default_factory=list)
    personal_fit: dict[str, Any] = Field(default_factory=dict)  # never mixed into `rate`
    highlighted: bool = False  # the student's likely path
    pruned: bool = False  # ruled out by the student's answers
    children: list["TrajectoryNode"] = Field(default_factory=list)


class TrajectoryTree(BaseModel):
    root: TrajectoryNode
    summary: dict[str, Any] = Field(default_factory=dict)
    methodology: dict[str, Any] = Field(default_factory=dict)
    missing_inputs: list[str] = Field(default_factory=list)
