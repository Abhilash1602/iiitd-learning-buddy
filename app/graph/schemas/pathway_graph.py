from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


NodeGroup = Literal[
    "milestone",
    "program_track",
    "core_course",
    "elective",
    "project",
    "capstone",
    "thesis",
    "career_goal",
    "research_goal",
]

EdgeKind = Literal[
    "branch",
    "term_flow",
    "prerequisite",
    "requires_course",
    "next_step",
]


class PathwayGraphNode(BaseModel):
    id: str
    label: str
    group: NodeGroup
    subtitle: Optional[str] = None
    term: Optional[Literal["monsoon", "winter"]] = None
    meta: Dict[str, Any] = Field(default_factory=dict)


class PathwayGraphEdge(BaseModel):
    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)

    source: str = Field(alias="from")
    target: str = Field(alias="to")
    label: Optional[str] = None
    kind: EdgeKind = "next_step"


class PathwayGraphPayload(BaseModel):
    kind: Literal["pathway_graph"] = "pathway_graph"
    title: str
    summary: Optional[str] = None
    nodes: List[PathwayGraphNode]
    edges: List[PathwayGraphEdge]
    root_node_id: Optional[str] = None
