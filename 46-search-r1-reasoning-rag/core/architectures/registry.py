from __future__ import annotations

from ..config.schema import AppConfig
from ..generation.generate import Generator
from ..retrieval.pipeline import RetrievalPipeline
from .adaptive import (
    AdaptiveStrategy,
    AstuteStrategy,
    AutoRAGStrategy,
    CoRAGStrategy,
    CorrectiveStrategy,
    FlareStrategy,
    ReFragStrategy,
    RQRAGStrategy,
    SelfRAGStrategy,
    SpeculativeStrategy,
)
from .base import ArchitectureStrategy, BaselineStrategy
from .graphs import (
    GraphReaderStrategy,
    GraphStrategy,
    HippoRAGStrategy,
    KAGStrategy,
    LazyGraphStrategy,
    LightRAGStrategy,
    RaptorStrategy,
)
from .modalities import RecursiveSummaryStrategy, SURGEStrategy, TableAwareStrategy, VisRAGStrategy
from .operational import StreamingStrategy
from .retrieval import (
    AgenticWebStrategy,
    ColRAGStrategy,
    ContextualStrategy,
    DeepResearchStrategy,
    DPRStrategy,
    FewShotStrategy,
    FusionStrategy,
    HydeStrategy,
    IterativeStrategy,
    LongRAGStrategy,
    MemoRAGStrategy,
    TreeOfThoughtStrategy,
)
from .training import (
    AtlasStrategy,
    FusionInDecoderStrategy,
    LearnedRetrievalStrategy,
    RAFTStrategy,
    RetroStrategy,
    SearchR1Strategy,
    WebGPTStrategy,
)


def build_strategy(
    cfg: AppConfig,
    retrieval: RetrievalPipeline,
    generator: Generator,
) -> ArchitectureStrategy | None:
    if not cfg.strategy.enabled:
        return None
    strategies: dict[str, type[ArchitectureStrategy]] = {
        "adaptive": AdaptiveStrategy,
        "corrective": CorrectiveStrategy,
        "self_rag": SelfRAGStrategy,
        "speculative": SpeculativeStrategy,
        "flare": FlareStrategy,
        "auto_rag": AutoRAGStrategy,
        "astute": AstuteStrategy,
        "corag": CoRAGStrategy,
        "rq_rag": RQRAGStrategy,
        "refrag": ReFragStrategy,
        "agentic_web": AgenticWebStrategy,
        "deep_research": DeepResearchStrategy,
        "tree_of_thought": TreeOfThoughtStrategy,
        "graph": GraphStrategy,
        "lightrag": LightRAGStrategy,
        "hipporag": HippoRAGStrategy,
        "kag": KAGStrategy,
        "graph_reader": GraphReaderStrategy,
        "lazy_graph": LazyGraphStrategy,
        "raptor": RaptorStrategy,
        "iterative": IterativeStrategy,
        "longrag": LongRAGStrategy,
        "memorag": MemoRAGStrategy,
        "hyde": HydeStrategy,
        "fusion": FusionStrategy,
        "contextual": ContextualStrategy,
        "colrag": ColRAGStrategy,
        "dpr": DPRStrategy,
        "few_shot": FewShotStrategy,
        "visrag": VisRAGStrategy,
        "table_aware": TableAwareStrategy,
        "realm": LearnedRetrievalStrategy,
        "retro": RetroStrategy,
        "atlas": AtlasStrategy,
        "fusion_in_decoder": FusionInDecoderStrategy,
        "raft": RAFTStrategy,
        "search_r1": SearchR1Strategy,
        "webgpt": WebGPTStrategy,
        "streaming": StreamingStrategy,
        "surge": SURGEStrategy,
        "recursive_summary": RecursiveSummaryStrategy,
        "baseline": BaselineStrategy,
    }
    try:
        strategy_type = strategies[cfg.strategy.kind]
    except KeyError as exc:
        raise ValueError(f"unknown architecture strategy: {cfg.strategy.kind}") from exc
    return strategy_type(cfg, retrieval, generator)
