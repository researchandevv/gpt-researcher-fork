"""Research quality metrics and assessment.

This module provides quality assessment for research output including:
- Source diversity scoring (unique domains, retriever spread)
- Claim coverage (percentage of sub-questions answered)
- Contradiction detection (flagging disagreeing sources)
- Confidence scoring per claim based on source agreement

These metrics can be computed from a ResearchState instance or from
raw research data, making them usable both during and after research.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


@dataclass
class ContradictionPair:
    """A pair of claims that contradict each other.

    Attributes:
        claim_a_id: ID of the first claim.
        claim_b_id: ID of the second claim.
        claim_a_text: Text of the first claim.
        claim_b_text: Text of the second claim.
        similarity_score: How similar the claims are (topic overlap).
        contradiction_signal: What signal triggered the detection.
    """
    claim_a_id: str = ""
    claim_b_id: str = ""
    claim_a_text: str = ""
    claim_b_text: str = ""
    similarity_score: float = 0.0
    contradiction_signal: str = ""


@dataclass
class CostTracker:
    """Tracks API costs and token usage per source during a research session.

    Wraps the upstream cost_callback to partition costs by source name.
    Use set_current_source() before each retriever call, then pass
    record_cost as the cost_callback.
    """
    costs: dict[str, float] = field(default_factory=dict)
    tokens: dict[str, int] = field(default_factory=dict)
    _current_source: str = field(default="general", repr=False)

    def set_current_source(self, source: str) -> None:
        """Set which source subsequent costs should be attributed to."""
        self._current_source = source

    def record_cost(self, cost: float) -> None:
        """Record a cost against the current source. Use as cost_callback."""
        self.costs[self._current_source] = (
            self.costs.get(self._current_source, 0.0) + cost
        )

    def record_tokens(self, count: int) -> None:
        """Record token usage against the current source."""
        self.tokens[self._current_source] = (
            self.tokens.get(self._current_source, 0) + count
        )

    @property
    def total(self) -> float:
        """Total cost across all sources."""
        return sum(self.costs.values())

    @property
    def total_tokens(self) -> int:
        """Total token usage across all sources."""
        return sum(self.tokens.values())


@dataclass
class QualityReport:
    """Complete quality assessment of a research session.

    Attributes:
        source_diversity: Source diversity metrics.
        claim_coverage: Claim coverage metrics.
        contradictions: List of detected contradictions.
        confidence_distribution: Distribution of claim confidences.
        overall_score: Composite quality score (0.0 to 1.0).
        warnings: List of quality warnings.
        recommendations: List of improvement recommendations.
    """
    source_diversity: dict[str, Any] = field(default_factory=dict)
    source_rankings: list[dict[str, Any]] = field(default_factory=list)
    claim_coverage: dict[str, Any] = field(default_factory=dict)
    contradictions: list[ContradictionPair] = field(default_factory=list)
    confidence_distribution: dict[str, int] = field(default_factory=dict)
    cost_per_source: dict[str, float] = field(default_factory=dict)
    tokens_per_source: dict[str, int] = field(default_factory=dict)
    total_cost: float = 0.0
    total_tokens: int = 0
    overall_score: float = 0.0
    warnings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a plain dictionary for serialization.

        Returns:
            Dictionary representation of the quality report.
        """
        return {
            "source_diversity": self.source_diversity,
            "source_rankings": self.source_rankings,
            "claim_coverage": self.claim_coverage,
            "contradictions": [
                {
                    "claim_a_id": c.claim_a_id,
                    "claim_b_id": c.claim_b_id,
                    "claim_a_text": c.claim_a_text,
                    "claim_b_text": c.claim_b_text,
                    "similarity_score": c.similarity_score,
                    "contradiction_signal": c.contradiction_signal,
                }
                for c in self.contradictions
            ],
            "confidence_distribution": self.confidence_distribution,
            "cost_per_source": self.cost_per_source,
            "tokens_per_source": self.tokens_per_source,
            "total_cost": self.total_cost,
            "total_tokens": self.total_tokens,
            "overall_score": self.overall_score,
            "warnings": self.warnings,
            "recommendations": self.recommendations,
        }


@dataclass
class SourceRank:
    """Ranking information for a single research source.

    Attributes:
        url: The source URL.
        domain: Extracted domain name.
        domain_type: Category of domain (academic, government, news, etc.).
        citation_count: How many claims cite this source.
        authority_score: Composite authority score (0.0 to 1.0).
        rank: Position in the ranked list (1 = highest).
    """
    url: str = ""
    domain: str = ""
    domain_type: str = "unknown"
    citation_count: int = 0
    authority_score: float = 0.0
    rank: int = 0


# Domain authority tiers: domains matching these patterns get boosted scores
DOMAIN_AUTHORITY_TIERS: dict[str, tuple[list[str], float]] = {
    "academic": (
        [".edu", ".ac.uk", "arxiv.org", "scholar.google", "pubmed",
         "ieee.org", "acm.org", "springer.com", "nature.com",
         "sciencedirect.com", "researchgate.net", "ssrn.com"],
        0.9,
    ),
    "government": (
        [".gov", ".gov.uk", ".mil"],
        0.85,
    ),
    "reference": (
        ["wikipedia.org", "britannica.com", "docs.python.org",
         "developer.mozilla.org", "w3.org", "ietf.org", "rfc-editor.org"],
        0.75,
    ),
    "major_news": (
        ["reuters.com", "apnews.com", "bbc.com", "nytimes.com",
         "theguardian.com", "washingtonpost.com"],
        0.70,
    ),
    "tech_authority": (
        ["github.com", "stackoverflow.com", "docs.microsoft.com",
         "cloud.google.com", "aws.amazon.com", "developer.apple.com"],
        0.65,
    ),
}


class QualityAnalyzer:
    """Analyzes research quality across multiple dimensions.

    This class computes quality metrics from research state data.
    It can work with a ResearchState object directly or with raw
    data dictionaries.

    Example:
        from gpt_researcher.state import ResearchState
        from gpt_researcher.quality import QualityAnalyzer

        analyzer = QualityAnalyzer()
        report = analyzer.analyze_state(research_state)
        print(f"Overall quality: {report.overall_score:.2f}")
        for warning in report.warnings:
            print(f"  Warning: {warning}")
    """

    # Negation and contrast patterns for contradiction detection
    NEGATION_PATTERNS = [
        r"\bnot\b", r"\bno\b", r"\bnever\b", r"\bnone\b",
        r"\bhardly\b", r"\brarely\b", r"\bseldom\b",
        r"\bfew\b", r"\blittle\b", r"\bneither\b",
        r"\bcannot\b", r"\bcan't\b", r"\bwon't\b", r"\bdon't\b",
        r"\bdoesn't\b", r"\bisn't\b", r"\baren't\b", r"\bwasn't\b",
    ]
    CONTRAST_PATTERNS = [
        r"\bhowever\b", r"\bconversely\b", r"\bon the contrary\b",
        r"\bwhereas\b", r"\binstead\b", r"\brather than\b",
        r"\bunlike\b", r"\bdespite\b",
    ]

    def __init__(self, min_sources_for_quality: int = 3, min_domains_for_diversity: int = 3):
        """Initialize the quality analyzer.

        Args:
            min_sources_for_quality: Minimum sources for a quality assessment.
            min_domains_for_diversity: Minimum unique domains for good diversity.
        """
        self.min_sources_for_quality = min_sources_for_quality
        self.min_domains_for_diversity = min_domains_for_diversity

    # -- Source diversity --

    def compute_source_diversity(
        self,
        urls: list[str],
        retrievers_used: list[str] | None = None,
    ) -> dict[str, Any]:
        """Compute source diversity score from URLs.

        Measures how diverse the sources are by counting unique domains,
        TLDs, and retriever spread. Higher diversity means less bias risk.

        Args:
            urls: List of source URLs.
            retrievers_used: Optional list of retriever names used.

        Returns:
            Dictionary with diversity metrics and score.
        """
        if not urls:
            return {
                "score": 0.0,
                "unique_domains": 0,
                "total_sources": 0,
                "domain_distribution": {},
                "tld_distribution": {},
                "retriever_spread": 0,
            }

        domains: list[str] = []
        tlds: list[str] = []

        for url in urls:
            try:
                parsed = urlparse(url)
                domain = parsed.netloc
                if domain:
                    domains.append(domain)
                    parts = domain.split(".")
                    if len(parts) >= 2:
                        tlds.append(parts[-1])
            except Exception:
                continue

        unique_domains = set(domains)
        domain_counts: dict[str, int] = {}
        for d in domains:
            domain_counts[d] = domain_counts.get(d, 0) + 1

        tld_counts: dict[str, int] = {}
        for t in tlds:
            tld_counts[t] = tld_counts.get(t, 0) + 1

        unique_retrievers = len(set(retrievers_used)) if retrievers_used else 0

        # Compute diversity score (0.0 to 1.0)
        # Factors: domain uniqueness ratio, TLD spread, retriever spread
        total = len(urls)
        domain_ratio = len(unique_domains) / total if total > 0 else 0
        tld_ratio = min(len(set(tlds)) / 5, 1.0)  # Cap at 5 unique TLDs
        retriever_ratio = min(unique_retrievers / 3, 1.0) if unique_retrievers > 0 else 0.3

        # Weighted composite
        score = (domain_ratio * 0.5) + (tld_ratio * 0.3) + (retriever_ratio * 0.2)

        return {
            "score": round(min(score, 1.0), 3),
            "unique_domains": len(unique_domains),
            "total_sources": total,
            "domain_distribution": domain_counts,
            "tld_distribution": tld_counts,
            "retriever_spread": unique_retrievers,
        }

    # -- Source ranking --

    def rank_sources(
        self,
        urls: list[str],
        claims: list[dict[str, Any]] | None = None,
    ) -> list[SourceRank]:
        """Rank research sources by authority and citation frequency.

        Computes an authority score for each unique source based on:
        - Domain type (academic > government > reference > news > tech > unknown)
        - Citation count (how many claims reference this source)
        - Domain uniqueness bonus (rare domains get slight boost)

        Args:
            urls: List of all source URLs used in research.
            claims: Optional list of claim dicts with 'source_urls' key
                    for computing citation counts.

        Returns:
            List of SourceRank objects sorted by authority_score descending.
        """
        if not urls:
            return []

        # Count URL occurrences and extract domains
        url_counts: dict[str, int] = {}
        url_domains: dict[str, str] = {}
        for url in urls:
            url_counts[url] = url_counts.get(url, 0) + 1
            if url not in url_domains:
                try:
                    parsed = urlparse(url)
                    url_domains[url] = parsed.netloc or "unknown"
                except Exception:
                    url_domains[url] = "unknown"

        # Count citations per URL from claims
        citation_counts: dict[str, int] = {}
        if claims:
            for claim in claims:
                source_urls = claim.get("source_urls", [])
                for su in source_urls:
                    citation_counts[su] = citation_counts.get(su, 0) + 1

        # Classify and score each unique URL
        ranks: list[SourceRank] = []
        max_citations = max(citation_counts.values()) if citation_counts else 1

        for url in set(urls):
            domain = url_domains.get(url, "unknown")
            domain_type, base_authority = self._classify_domain(domain)
            citations = citation_counts.get(url, 0)

            # Citation bonus: normalized to 0.0-0.1 range
            citation_bonus = (citations / max_citations) * 0.1 if max_citations > 0 else 0.0

            # Frequency bonus: appearing multiple times slightly boosts score
            freq = url_counts.get(url, 1)
            freq_bonus = min((freq - 1) * 0.02, 0.05)

            authority = round(min(base_authority + citation_bonus + freq_bonus, 1.0), 3)

            ranks.append(SourceRank(
                url=url,
                domain=domain,
                domain_type=domain_type,
                citation_count=citations,
                authority_score=authority,
            ))

        # Sort by authority descending, assign ranks
        ranks.sort(key=lambda r: r.authority_score, reverse=True)
        for i, rank in enumerate(ranks):
            rank.rank = i + 1

        return ranks

    @staticmethod
    def _classify_domain(domain: str) -> tuple[str, float]:
        """Classify a domain into an authority tier.

        Args:
            domain: The domain string (e.g., 'arxiv.org').

        Returns:
            Tuple of (domain_type, base_authority_score).
        """
        domain_lower = domain.lower()
        for tier_name, (patterns, score) in DOMAIN_AUTHORITY_TIERS.items():
            for pattern in patterns:
                if pattern in domain_lower:
                    return tier_name, score
        return "other", 0.5

    # -- Claim coverage --

    def compute_claim_coverage(
        self,
        sub_queries: list[str],
        claims: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Compute what percentage of sub-questions have been answered.

        Args:
            sub_queries: List of sub-query strings.
            claims: List of claim dicts with 'query_origin' and 'text' keys.

        Returns:
            Dictionary with coverage metrics.
        """
        if not sub_queries:
            return {
                "score": 1.0 if claims else 0.0,
                "total_queries": 0,
                "answered_queries": 0,
                "unanswered_queries": [],
                "claims_per_query": {},
            }

        answered_origins = set()
        claims_per_query: dict[str, int] = {q: 0 for q in sub_queries}

        for claim in claims:
            origin = claim.get("query_origin", "")
            if origin in claims_per_query:
                claims_per_query[origin] += 1
                answered_origins.add(origin)

        answered = len(answered_origins)
        total = len(sub_queries)
        unanswered = [q for q in sub_queries if q not in answered_origins]

        return {
            "score": round(answered / total, 3) if total > 0 else 0.0,
            "total_queries": total,
            "answered_queries": answered,
            "unanswered_queries": unanswered,
            "claims_per_query": claims_per_query,
        }

    # -- Contradiction detection --

    def detect_contradictions(
        self, claims: list[dict[str, Any]]
    ) -> list[ContradictionPair]:
        """Detect potential contradictions between claims.

        Uses keyword overlap and negation patterns to find claims that
        may disagree. This is a heuristic approach -- for production use,
        an LLM-based comparison would be more accurate.

        Args:
            claims: List of claim dicts with 'claim_id', 'text', and
                optionally 'source_ids' keys.

        Returns:
            List of ContradictionPair instances.
        """
        contradictions: list[ContradictionPair] = []

        for i, claim_a in enumerate(claims):
            for claim_b in claims[i + 1:]:
                text_a = claim_a.get("text", "").lower()
                text_b = claim_b.get("text", "").lower()

                # Skip very short claims
                if len(text_a) < 10 or len(text_b) < 10:
                    continue

                # Check keyword overlap (topic similarity)
                words_a = set(re.findall(r"\b\w{4,}\b", text_a))
                words_b = set(re.findall(r"\b\w{4,}\b", text_b))

                if not words_a or not words_b:
                    continue

                overlap = words_a & words_b
                similarity = len(overlap) / min(len(words_a), len(words_b))

                # Only check for contradictions if claims are on similar topics
                if similarity < 0.3:
                    continue

                # Check for negation asymmetry
                signal = self._check_negation_asymmetry(text_a, text_b)
                if signal:
                    contradictions.append(ContradictionPair(
                        claim_a_id=claim_a.get("claim_id", ""),
                        claim_b_id=claim_b.get("claim_id", ""),
                        claim_a_text=claim_a.get("text", ""),
                        claim_b_text=claim_b.get("text", ""),
                        similarity_score=round(similarity, 3),
                        contradiction_signal=signal,
                    ))

        return contradictions

    def _check_negation_asymmetry(self, text_a: str, text_b: str) -> str:
        """Check if two texts have asymmetric negation patterns.

        Args:
            text_a: First text (lowercase).
            text_b: Second text (lowercase).

        Returns:
            Description of the contradiction signal, or empty string if none.
        """
        neg_a = sum(1 for p in self.NEGATION_PATTERNS if re.search(p, text_a))
        neg_b = sum(1 for p in self.NEGATION_PATTERNS if re.search(p, text_b))

        # One text has negation, the other doesn't
        if (neg_a > 0) != (neg_b > 0):
            return "negation_asymmetry"

        # Check for explicit contrast markers
        for pattern in self.CONTRAST_PATTERNS:
            if re.search(pattern, text_a) or re.search(pattern, text_b):
                return f"contrast_marker"

        return ""

    # -- Confidence distribution --

    def compute_confidence_distribution(
        self, claims: list[dict[str, Any]]
    ) -> dict[str, int]:
        """Compute the distribution of claim confidence scores.

        Args:
            claims: List of claim dicts with 'confidence' key.

        Returns:
            Dictionary mapping confidence buckets to counts.
        """
        buckets = {
            "very_low (0.0-0.2)": 0,
            "low (0.2-0.4)": 0,
            "medium (0.4-0.6)": 0,
            "high (0.6-0.8)": 0,
            "very_high (0.8-1.0)": 0,
        }

        for claim in claims:
            conf = claim.get("confidence", 0.5)
            if conf < 0.2:
                buckets["very_low (0.0-0.2)"] += 1
            elif conf < 0.4:
                buckets["low (0.2-0.4)"] += 1
            elif conf < 0.6:
                buckets["medium (0.4-0.6)"] += 1
            elif conf < 0.8:
                buckets["high (0.6-0.8)"] += 1
            else:
                buckets["very_high (0.8-1.0)"] += 1

        return buckets

    # -- Composite analysis --

    def analyze_state(self, state: Any) -> QualityReport:
        """Perform full quality analysis on a ResearchState instance.

        Args:
            state: A ResearchState instance (from gpt_researcher.state).

        Returns:
            A QualityReport with all metrics computed.
        """
        # Extract data from state
        sources = state.get_sources()
        claims = state.get_claims()
        sub_queries = state.sub_queries

        urls = [s.url for s in sources if s.url]
        retrievers_used = [s.retriever for s in sources if s.retriever]

        claim_dicts = [
            {
                "claim_id": c.claim_id,
                "text": c.text,
                "query_origin": c.query_origin,
                "confidence": c.confidence,
                "source_ids": c.source_ids,
            }
            for c in claims
        ]

        return self.analyze_raw(
            urls=urls,
            retrievers_used=retrievers_used,
            sub_queries=sub_queries,
            claims=claim_dicts,
        )

    def analyze_raw(
        self,
        urls: list[str],
        retrievers_used: list[str] | None = None,
        sub_queries: list[str] | None = None,
        claims: list[dict[str, Any]] | None = None,
    ) -> QualityReport:
        """Perform full quality analysis on raw research data.

        Args:
            urls: List of source URLs consulted.
            retrievers_used: Names of retrievers used.
            sub_queries: Sub-queries generated during planning.
            claims: List of claim dictionaries.

        Returns:
            A QualityReport with all metrics computed.
        """
        claims = claims or []
        sub_queries = sub_queries or []

        report = QualityReport()

        # Source diversity
        report.source_diversity = self.compute_source_diversity(urls, retrievers_used)

        # Source rankings
        source_ranks = self.rank_sources(urls, claims)
        report.source_rankings = [
            {
                "url": sr.url,
                "domain": sr.domain,
                "domain_type": sr.domain_type,
                "citation_count": sr.citation_count,
                "authority_score": sr.authority_score,
                "rank": sr.rank,
            }
            for sr in source_ranks
        ]

        # Claim coverage
        report.claim_coverage = self.compute_claim_coverage(sub_queries, claims)

        # Contradictions
        report.contradictions = self.detect_contradictions(claims)

        # Confidence distribution
        report.confidence_distribution = self.compute_confidence_distribution(claims)

        # Warnings
        report.warnings = self._generate_warnings(report, len(urls), len(claims))

        # Recommendations
        report.recommendations = self._generate_recommendations(report)

        # Overall score (weighted composite)
        diversity_score = report.source_diversity.get("score", 0)
        coverage_score = report.claim_coverage.get("score", 0)
        contradiction_penalty = min(len(report.contradictions) * 0.05, 0.3)

        # Average claim confidence
        if claims:
            avg_conf = sum(c.get("confidence", 0.5) for c in claims) / len(claims)
        else:
            avg_conf = 0.0

        report.overall_score = round(
            max(0.0, min(1.0,
                (diversity_score * 0.25)
                + (coverage_score * 0.30)
                + (avg_conf * 0.30)
                + (0.15 * (1.0 - contradiction_penalty))
            )),
            3,
        )

        return report

    def _generate_warnings(
        self, report: QualityReport, source_count: int, claim_count: int
    ) -> list[str]:
        """Generate quality warnings based on metrics.

        Args:
            report: The partially-filled QualityReport.
            source_count: Number of sources.
            claim_count: Number of claims.

        Returns:
            List of warning strings.
        """
        warnings = []

        if source_count < self.min_sources_for_quality:
            warnings.append(
                f"Low source count ({source_count}). "
                f"Minimum {self.min_sources_for_quality} recommended."
            )

        diversity = report.source_diversity
        if diversity.get("unique_domains", 0) < self.min_domains_for_diversity:
            warnings.append(
                f"Low domain diversity ({diversity.get('unique_domains', 0)} unique domains). "
                f"Results may be biased toward a few sources."
            )

        if report.contradictions:
            warnings.append(
                f"Found {len(report.contradictions)} potential contradiction(s) "
                f"between claims. Manual review recommended."
            )

        coverage = report.claim_coverage
        unanswered = coverage.get("unanswered_queries", [])
        if unanswered:
            warnings.append(
                f"{len(unanswered)} sub-question(s) have no supporting claims."
            )

        if claim_count == 0 and source_count > 0:
            warnings.append("Sources were consulted but no claims were extracted.")

        return warnings

    def _generate_recommendations(self, report: QualityReport) -> list[str]:
        """Generate improvement recommendations.

        Args:
            report: The QualityReport with metrics computed.

        Returns:
            List of recommendation strings.
        """
        recs = []

        diversity = report.source_diversity
        if diversity.get("score", 0) < 0.5:
            recs.append("Add more diverse sources from different domains and retrievers.")

        coverage = report.claim_coverage
        if coverage.get("score", 0) < 0.7:
            unanswered = coverage.get("unanswered_queries", [])
            if unanswered:
                recs.append(
                    f"Research the following unanswered questions: "
                    f"{', '.join(unanswered[:3])}"
                    + ("..." if len(unanswered) > 3 else "")
                )

        if report.contradictions:
            recs.append(
                "Review contradicting claims and determine which sources "
                "are more authoritative."
            )

        # Check for low-confidence clusters
        low_conf = report.confidence_distribution.get("very_low (0.0-0.2)", 0)
        low_conf += report.confidence_distribution.get("low (0.2-0.4)", 0)
        total_claims = sum(report.confidence_distribution.values())
        if total_claims > 0 and low_conf / total_claims > 0.5:
            recs.append(
                "More than half of claims have low confidence. "
                "Seek additional corroborating sources."
            )

        return recs
