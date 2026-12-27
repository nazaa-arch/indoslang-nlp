"""Optional FastAPI microservice for IndoSlang-NLP (`pip install "indoslang-nlp[api]"`)."""

from typing import Any

from indoslang._version import __version__
from indoslang.live_commerce import LiveCommerceExtractor, TranscriptCleaner
from indoslang.normalizer import IndoNormalizer
from indoslang.pipeline import IndoPipeline


def create_app(preset: str = "social_media") -> Any:
    """Create a FastAPI application serving IndoSlang-NLP v3 endpoints.

    FastAPI is lazy-imported so core `import indoslang` remains zero-web-dependency.
    """
    try:
        from fastapi import FastAPI
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise ImportError(
            "FastAPI extras not installed. Install with: pip install 'indoslang-nlp[api]'"
        ) from exc

    app = FastAPI(
        title="IndoSlang-NLP API",
        version=__version__,
        description="Deterministic & hybrid Indonesian slang normalization, affect, code-switching, and live-commerce API.",
    )
    default_normalizer = IndoNormalizer.from_preset(preset)

    class NormalizeRequest(BaseModel):
        text: str
        preset: str | None = None
        ambiguity_mode: str | None = None
        trace: bool = False
        extract_features: bool | None = None
        mask_pii: bool | None = None

    class BatchRequest(BaseModel):
        texts: list[str] = Field(default_factory=list)
        preset: str | None = None
        include_docs: bool = True
        extract_commerce: bool = False

    class CommerceRequest(BaseModel):
        text: str
        known_brands: list[str] = Field(default_factory=list)

    class TranscriptRequest(BaseModel):
        segments: list[str] = Field(default_factory=list)
        known_brands: list[str] = Field(default_factory=list)
        mask_pii: bool = True

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "dict_version": default_normalizer.dict_version,
            "preset": preset,
            "disambiguator": default_normalizer.disambiguator_name,
        }

    @app.post("/v1/normalize")
    def normalize_endpoint(req: NormalizeRequest) -> dict[str, Any]:
        overrides: dict[str, Any] = {}
        if req.ambiguity_mode is not None:
            overrides["ambiguity_mode"] = req.ambiguity_mode
        if req.extract_features is not None:
            overrides["extract_features"] = req.extract_features
        if req.mask_pii is not None:
            overrides["mask_pii"] = req.mask_pii

        if req.preset or overrides:
            norm = IndoNormalizer.from_preset(req.preset or preset, **overrides)
        else:
            norm = default_normalizer
        return norm.process(req.text, trace=req.trace).to_dict()

    @app.post("/v1/batch")
    def batch_endpoint(req: BatchRequest) -> dict[str, Any]:
        pipe = IndoPipeline(preset=req.preset or preset)
        docs, report = pipe.run_batch(
            req.texts,
            include_docs=req.include_docs,
            extract_commerce=req.extract_commerce,
        )
        return {
            "report": report.to_dict(),
            "docs": [d.to_dict() for d in docs] if req.include_docs else [],
        }

    @app.post("/v1/live-commerce/extract")
    def commerce_endpoint(req: CommerceRequest) -> dict[str, Any]:
        extractor = LiveCommerceExtractor(known_brands=req.known_brands)
        return extractor.extract(req.text).to_dict()

    @app.post("/v1/transcript/clean")
    def transcript_endpoint(req: TranscriptRequest) -> dict[str, Any]:
        cleaner = TranscriptCleaner(
            normalizer=IndoNormalizer(mask_pii=req.mask_pii),
            known_brands=req.known_brands,
        )
        cleaned, stats = cleaner.clean_batch(req.segments)
        return {"cleaned_segments": cleaned, "stats": stats.to_dict()}

    return app
