from pydantic import BaseModel


class SearchResult(BaseModel):
    id: str
    subject: str
    year: str
    season: str
    paper: str
    question_no: int
    qp_pdf_url: str
    ms_pdf_url: str | None
    image_urls: list[str]
    score: float
    score_kind: str
    snippet: str


class SearchResponse(BaseModel):
    total: int
    offset: int
    limit: int
    results: list[SearchResult]
