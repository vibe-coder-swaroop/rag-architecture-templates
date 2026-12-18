from ..adapters.base import Entailment


def faithfulness(claims: list[tuple[str, str]], nli: Entailment) -> float:
    if not claims:
        return 0.0
    return sum(nli.entails(evidence, claim) for claim, evidence in claims) / len(claims)
