"""Tests for the quality metrics module."""

import pytest
from gpt_researcher.quality import ContradictionPair, CostTracker, QualityAnalyzer, QualityReport, SourceRank


class TestSourceDiversity:
    """Tests for source diversity scoring."""

    def setup_method(self):
        self.analyzer = QualityAnalyzer()

    def test_empty_urls(self):
        result = self.analyzer.compute_source_diversity([])
        assert result["score"] == 0.0
        assert result["unique_domains"] == 0

    def test_single_domain(self):
        urls = [
            "https://example.com/page1",
            "https://example.com/page2",
            "https://example.com/page3",
        ]
        result = self.analyzer.compute_source_diversity(urls)
        assert result["unique_domains"] == 1
        assert result["total_sources"] == 3
        # Low diversity with single domain
        assert result["score"] < 0.5

    def test_diverse_domains(self):
        urls = [
            "https://example.com/article",
            "https://arxiv.org/paper",
            "https://nature.com/study",
            "https://wikipedia.org/topic",
            "https://bbc.co.uk/news",
        ]
        result = self.analyzer.compute_source_diversity(urls)
        assert result["unique_domains"] == 5
        # Higher diversity
        assert result["score"] > 0.5

    def test_retriever_spread(self):
        urls = ["https://example.com"]
        result = self.analyzer.compute_source_diversity(
            urls, retrievers_used=["tavily", "google", "duckduckgo"]
        )
        assert result["retriever_spread"] == 3

    def test_domain_distribution(self):
        urls = [
            "https://example.com/a",
            "https://example.com/b",
            "https://other.org/c",
        ]
        result = self.analyzer.compute_source_diversity(urls)
        assert result["domain_distribution"]["example.com"] == 2
        assert result["domain_distribution"]["other.org"] == 1


class TestClaimCoverage:
    """Tests for claim coverage scoring."""

    def setup_method(self):
        self.analyzer = QualityAnalyzer()

    def test_no_queries(self):
        result = self.analyzer.compute_claim_coverage([], [])
        assert result["score"] == 0.0

    def test_no_queries_with_claims(self):
        claims = [{"text": "claim", "query_origin": ""}]
        result = self.analyzer.compute_claim_coverage([], claims)
        assert result["score"] == 1.0

    def test_full_coverage(self):
        queries = ["q1", "q2"]
        claims = [
            {"text": "answer 1", "query_origin": "q1"},
            {"text": "answer 2", "query_origin": "q2"},
        ]
        result = self.analyzer.compute_claim_coverage(queries, claims)
        assert result["score"] == 1.0
        assert result["answered_queries"] == 2
        assert len(result["unanswered_queries"]) == 0

    def test_partial_coverage(self):
        queries = ["q1", "q2", "q3"]
        claims = [{"text": "answer", "query_origin": "q1"}]
        result = self.analyzer.compute_claim_coverage(queries, claims)
        assert abs(result["score"] - 1 / 3) < 0.01
        assert len(result["unanswered_queries"]) == 2

    def test_claims_per_query(self):
        queries = ["q1"]
        claims = [
            {"text": "claim1", "query_origin": "q1"},
            {"text": "claim2", "query_origin": "q1"},
        ]
        result = self.analyzer.compute_claim_coverage(queries, claims)
        assert result["claims_per_query"]["q1"] == 2


class TestContradictionDetection:
    """Tests for contradiction detection."""

    def setup_method(self):
        self.analyzer = QualityAnalyzer()

    def test_no_contradictions(self):
        claims = [
            {"claim_id": "1", "text": "The sky is blue in clear weather"},
            {"claim_id": "2", "text": "Water boils at 100 degrees celsius"},
        ]
        result = self.analyzer.detect_contradictions(claims)
        assert len(result) == 0

    def test_negation_asymmetry(self):
        claims = [
            {"claim_id": "1", "text": "Quantum computers can solve optimization problems efficiently"},
            {"claim_id": "2", "text": "Quantum computers cannot solve optimization problems efficiently"},
        ]
        result = self.analyzer.detect_contradictions(claims)
        assert len(result) >= 1
        assert result[0].contradiction_signal == "negation_asymmetry"

    def test_short_claims_ignored(self):
        claims = [
            {"claim_id": "1", "text": "Yes"},
            {"claim_id": "2", "text": "No"},
        ]
        result = self.analyzer.detect_contradictions(claims)
        assert len(result) == 0

    def test_unrelated_claims_not_flagged(self):
        claims = [
            {"claim_id": "1", "text": "Python is a popular programming language for data science"},
            {"claim_id": "2", "text": "The Amazon rainforest spans multiple South American countries"},
        ]
        result = self.analyzer.detect_contradictions(claims)
        assert len(result) == 0


class TestConfidenceDistribution:
    """Tests for confidence distribution computation."""

    def setup_method(self):
        self.analyzer = QualityAnalyzer()

    def test_empty_claims(self):
        result = self.analyzer.compute_confidence_distribution([])
        assert sum(result.values()) == 0

    def test_distribution_buckets(self):
        claims = [
            {"confidence": 0.1},
            {"confidence": 0.3},
            {"confidence": 0.5},
            {"confidence": 0.7},
            {"confidence": 0.9},
        ]
        result = self.analyzer.compute_confidence_distribution(claims)
        assert result["very_low (0.0-0.2)"] == 1
        assert result["low (0.2-0.4)"] == 1
        assert result["medium (0.4-0.6)"] == 1
        assert result["high (0.6-0.8)"] == 1
        assert result["very_high (0.8-1.0)"] == 1


class TestQualityReport:
    """Tests for QualityReport."""

    def test_to_dict(self):
        report = QualityReport(
            source_diversity={"score": 0.5},
            overall_score=0.6,
            warnings=["Low source count"],
        )
        data = report.to_dict()
        assert data["overall_score"] == 0.6
        assert len(data["warnings"]) == 1


class TestQualityAnalyzerComposite:
    """Tests for the composite analyze_raw method."""

    def setup_method(self):
        self.analyzer = QualityAnalyzer()

    def test_analyze_raw_basic(self):
        report = self.analyzer.analyze_raw(
            urls=[
                "https://example.com/a",
                "https://arxiv.org/b",
                "https://nature.com/c",
            ],
            retrievers_used=["tavily", "google"],
            sub_queries=["q1", "q2"],
            claims=[
                {"claim_id": "1", "text": "Claim one", "query_origin": "q1", "confidence": 0.8},
                {"claim_id": "2", "text": "Claim two", "query_origin": "q2", "confidence": 0.6},
            ],
        )
        assert 0.0 <= report.overall_score <= 1.0
        assert report.source_diversity["unique_domains"] == 3
        assert report.claim_coverage["score"] == 1.0

    def test_warnings_for_low_sources(self):
        report = self.analyzer.analyze_raw(urls=["https://example.com"])
        assert any("Low source count" in w for w in report.warnings)

    def test_warnings_for_contradictions(self):
        report = self.analyzer.analyze_raw(
            urls=["https://a.com", "https://b.com", "https://c.com"],
            claims=[
                {"claim_id": "1", "text": "Machine learning models require large datasets for training accuracy", "confidence": 0.8},
                {"claim_id": "2", "text": "Machine learning models do not require large datasets for training accuracy", "confidence": 0.7},
            ],
        )
        assert any("contradiction" in w.lower() for w in report.warnings)

    def test_recommendations_for_unanswered(self):
        report = self.analyzer.analyze_raw(
            urls=["https://a.com", "https://b.com", "https://c.com"],
            sub_queries=["q1", "q2", "q3"],
            claims=[{"claim_id": "1", "text": "Answer", "query_origin": "q1", "confidence": 0.5}],
        )
        assert any("unanswered" in r.lower() for r in report.recommendations)

    def test_analyze_state_integration(self):
        """Test analyze_state with a real ResearchState object."""
        from gpt_researcher.state import ResearchState

        state = ResearchState(query="test query")
        state.add_source("https://example.com", retriever="tavily")
        state.add_source("https://arxiv.org", retriever="arxiv")
        state.add_source("https://nature.com", retriever="tavily")
        state.add_sub_queries(["q1", "q2"])
        state.add_claim(text="Answer to q1", source_ids=[], query_origin="q1", confidence=0.8)

        report = self.analyzer.analyze_state(state)
        assert report.source_diversity["unique_domains"] == 3
        assert report.claim_coverage["answered_queries"] == 1
        assert report.claim_coverage["score"] == 0.5
        assert 0.0 <= report.overall_score <= 1.0


class TestQualityEdgeCases:
    """Edge case tests for quality metrics boundary conditions.

    Subset: subset_opensource_tracking (auto_006)
    """

    def setup_method(self):
        self.analyzer = QualityAnalyzer()

    def test_zero_source_zero_claim_quality_score(self):
        """With no sources and no claims, overall_score should be near 0."""
        report = self.analyzer.analyze_raw(urls=[], claims=[])
        # diversity=0, coverage=0 (no queries no claims -> 0.0), avg_conf=0
        # score = 0.25*0 + 0.30*0 + 0.30*0 + 0.15*1.0 = 0.15
        assert report.overall_score <= 0.2
        assert report.source_diversity["score"] == 0.0
        assert report.source_diversity["total_sources"] == 0

    def test_zero_claims_with_sources_warns(self):
        """Sources but no claims should produce a warning."""
        report = self.analyzer.analyze_raw(
            urls=["https://a.com", "https://b.com", "https://c.com"],
            claims=[],
        )
        assert any("no claims were extracted" in w.lower() for w in report.warnings)

    def test_all_low_confidence_recommends_corroboration(self):
        """When >50% of claims are low confidence, recommend corroboration."""
        claims = [
            {"claim_id": str(i), "text": f"Low confidence claim number {i}", "confidence": 0.1, "query_origin": ""}
            for i in range(10)
        ]
        report = self.analyzer.analyze_raw(
            urls=["https://a.com", "https://b.com", "https://c.com"],
            claims=claims,
        )
        assert any("corroborating" in r.lower() for r in report.recommendations)

    def test_single_url_diversity(self):
        """A single URL should have domain_ratio=1.0 but low overall diversity."""
        result = self.analyzer.compute_source_diversity(
            ["https://example.com/page"], retrievers_used=["tavily"]
        )
        assert result["unique_domains"] == 1
        assert result["total_sources"] == 1
        assert 0.0 < result["score"] <= 1.0

    def test_malformed_urls_handled(self):
        """Malformed URLs should not crash diversity computation."""
        urls = ["not-a-url", "", "://broken", "https://valid.com/page"]
        result = self.analyzer.compute_source_diversity(urls)
        assert result["total_sources"] == 4
        assert result["unique_domains"] >= 1

    def test_contradiction_pair_to_dict(self):
        """ContradictionPair fields should serialize correctly."""
        pair = ContradictionPair(
            claim_a_id="a", claim_b_id="b",
            claim_a_text="X is true", claim_b_text="X is not true",
            similarity_score=0.85, contradiction_signal="negation_asymmetry",
        )
        report = QualityReport(contradictions=[pair])
        data = report.to_dict()
        assert len(data["contradictions"]) == 1
        assert data["contradictions"][0]["similarity_score"] == 0.85

    def test_confidence_boundary_values(self):
        """Test exact boundary values for confidence buckets."""
        claims = [
            {"confidence": 0.0},   # very_low
            {"confidence": 0.2},   # low (boundary)
            {"confidence": 0.4},   # medium (boundary)
            {"confidence": 0.6},   # high (boundary)
            {"confidence": 0.8},   # very_high (boundary)
            {"confidence": 1.0},   # very_high
        ]
        result = self.analyzer.compute_confidence_distribution(claims)
        assert result["very_low (0.0-0.2)"] == 1
        assert result["low (0.2-0.4)"] == 1
        assert result["medium (0.4-0.6)"] == 1
        assert result["high (0.6-0.8)"] == 1
        assert result["very_high (0.8-1.0)"] == 2


class TestSourceRanking:
    """Tests for source ranking and authority scoring."""

    def setup_method(self):
        self.analyzer = QualityAnalyzer()

    def test_empty_urls(self):
        result = self.analyzer.rank_sources([])
        assert result == []

    def test_academic_ranked_higher(self):
        urls = [
            "https://example.com/blog",
            "https://arxiv.org/abs/2024.12345",
            "https://nature.com/articles/study",
        ]
        ranks = self.analyzer.rank_sources(urls)
        assert len(ranks) == 3
        # Academic sources should rank higher
        academic_urls = {r.url for r in ranks if r.domain_type == "academic"}
        assert "https://arxiv.org/abs/2024.12345" in academic_urls
        assert "https://nature.com/articles/study" in academic_urls
        # First rank should be academic
        assert ranks[0].domain_type == "academic"

    def test_government_domain(self):
        urls = ["https://data.gov/dataset", "https://random-blog.com/post"]
        ranks = self.analyzer.rank_sources(urls)
        gov_rank = next(r for r in ranks if "data.gov" in r.domain)
        assert gov_rank.domain_type == "government"
        assert gov_rank.authority_score >= 0.8

    def test_citation_boost(self):
        urls = [
            "https://a.com/page1",
            "https://b.com/page2",
        ]
        claims = [
            {"source_urls": ["https://a.com/page1"]},
            {"source_urls": ["https://a.com/page1"]},
            {"source_urls": ["https://b.com/page2"]},
        ]
        ranks = self.analyzer.rank_sources(urls, claims)
        a_rank = next(r for r in ranks if r.domain == "a.com")
        b_rank = next(r for r in ranks if r.domain == "b.com")
        assert a_rank.citation_count == 2
        assert b_rank.citation_count == 1
        # More citations should boost score
        assert a_rank.authority_score >= b_rank.authority_score

    def test_ranks_assigned_correctly(self):
        urls = [
            "https://arxiv.org/paper",
            "https://example.com/blog",
            "https://data.gov/stats",
        ]
        ranks = self.analyzer.rank_sources(urls)
        rank_numbers = [r.rank for r in ranks]
        assert sorted(rank_numbers) == [1, 2, 3]
        # Scores should be descending
        assert ranks[0].authority_score >= ranks[1].authority_score >= ranks[2].authority_score

    def test_classify_domain_unknown(self):
        dtype, score = QualityAnalyzer._classify_domain("random-site.xyz")
        assert dtype == "other"
        assert score == 0.5

    def test_classify_domain_academic(self):
        dtype, score = QualityAnalyzer._classify_domain("arxiv.org")
        assert dtype == "academic"
        assert score == 0.9

    def test_tech_authority_domains(self):
        urls = ["https://github.com/org/repo", "https://stackoverflow.com/q/123"]
        ranks = self.analyzer.rank_sources(urls)
        for r in ranks:
            assert r.domain_type == "tech_authority"

    def test_integration_with_analyze_raw(self):
        report = self.analyzer.analyze_raw(
            urls=[
                "https://arxiv.org/paper1",
                "https://example.com/blog",
                "https://nature.com/study",
            ],
            claims=[
                {"claim_id": "1", "text": "A claim", "query_origin": "q1",
                 "confidence": 0.8, "source_urls": ["https://arxiv.org/paper1"]},
            ],
        )
        assert len(report.source_rankings) == 3
        assert report.source_rankings[0]["rank"] == 1
        # Academic should be ranked first
        assert report.source_rankings[0]["domain_type"] == "academic"


class TestCostTracker:
    """Tests for CostTracker — per-source cost attribution."""

    def test_record_cost_default_source(self):
        ct = CostTracker()
        ct.record_cost(0.05)
        ct.record_cost(0.03)
        assert ct.costs["general"] == pytest.approx(0.08)
        assert ct.total == pytest.approx(0.08)

    def test_per_source_attribution(self):
        ct = CostTracker()
        ct.set_current_source("tavily")
        ct.record_cost(0.02)
        ct.set_current_source("google")
        ct.record_cost(0.05)
        ct.set_current_source("tavily")
        ct.record_cost(0.01)
        assert ct.costs["tavily"] == pytest.approx(0.03)
        assert ct.costs["google"] == pytest.approx(0.05)
        assert ct.total == pytest.approx(0.08)

    def test_record_tokens_default_source(self):
        ct = CostTracker()
        ct.record_tokens(100)
        ct.record_tokens(250)
        assert ct.tokens["general"] == 350
        assert ct.total_tokens == 350

    def test_record_tokens_per_source(self):
        ct = CostTracker()
        ct.set_current_source("tavily")
        ct.record_tokens(500)
        ct.set_current_source("google")
        ct.record_tokens(300)
        ct.set_current_source("tavily")
        ct.record_tokens(200)
        assert ct.tokens["tavily"] == 700
        assert ct.tokens["google"] == 300
        assert ct.total_tokens == 1000

    def test_mock_llm_call_records_tokens(self):
        """Simulate an LLM call that records both cost and tokens via CostTracker."""
        ct = CostTracker()

        # Mock LLM call: returns a response and records usage
        def mock_llm_call(prompt, cost_tracker):
            response_text = f"Answer to: {prompt}"
            # Simulate token counting (prompt + response)
            prompt_tokens = len(prompt.split()) * 2  # rough token estimate
            response_tokens = len(response_text.split()) * 2
            total = prompt_tokens + response_tokens
            cost_tracker.record_tokens(total)
            cost_tracker.record_cost(total * 0.00001)  # $0.01 per 1000 tokens
            return response_text

        ct.set_current_source("tavily")
        mock_llm_call("What is quantum computing?", ct)
        ct.set_current_source("google")
        mock_llm_call("How does entanglement work?", ct)

        assert ct.total_tokens > 0
        assert ct.total > 0
        assert "tavily" in ct.tokens
        assert "google" in ct.tokens
        assert ct.tokens["tavily"] > 0
        assert ct.tokens["google"] > 0

    def test_quality_report_token_fields(self):
        report = QualityReport(
            tokens_per_source={"tavily": 500, "google": 300},
            total_tokens=800,
        )
        d = report.to_dict()
        assert d["tokens_per_source"] == {"tavily": 500, "google": 300}
        assert d["total_tokens"] == 800

    def test_quality_report_cost_fields(self):
        report = QualityReport(
            cost_per_source={"tavily": 0.03, "google": 0.05},
            total_cost=0.08,
        )
        d = report.to_dict()
        assert d["cost_per_source"] == {"tavily": 0.03, "google": 0.05}
        assert d["total_cost"] == pytest.approx(0.08)
