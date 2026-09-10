"""Tests for the APA reporting rules."""

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.apa_report import (  # noqa: E402
    APAReport, APAReportError, EffectSize, Result,
    fmt_ci, fmt_num, fmt_p, fmt_stats, text_table,
)


class TestPValues:
    def test_below_floor_uses_less_than(self):
        assert fmt_p(0.0000001) == "p < .001"

    def test_no_leading_zero(self):
        assert fmt_p(0.032) == "p = .032"
        assert "0." not in fmt_p(0.032)

    def test_three_decimals_by_default(self):
        assert fmt_p(0.04999) == "p = .050"

    def test_exact_boundary_is_not_rounded_below_floor(self):
        assert fmt_p(0.001) == "p = .001"

    def test_bare_mode_drops_the_label(self):
        assert fmt_p(0.032, bare=True) == ".032"
        assert fmt_p(0.0000001, bare=True) == "< .001"

    def test_high_p_uses_greater_than(self):
        assert fmt_p(0.9999) == "p > .999"

    def test_none_is_not_silently_zero(self):
        assert fmt_p(None) == "p = NA"

    def test_out_of_range_raises(self):
        with pytest.raises(APAReportError):
            fmt_p(1.4)
        with pytest.raises(APAReportError):
            fmt_p(-0.1)


class TestNumberFormatting:
    def test_bounded_statistics_drop_leading_zero(self):
        assert fmt_num(0.21, 2, "cliffs_delta") == ".21"
        assert fmt_num(0.87, 2, "r") == ".87"
        assert fmt_num(0.030, 3, "marginal_r2") == ".030"

    def test_unbounded_statistics_keep_leading_zero(self):
        assert fmt_num(0.42, 2, "b") == "0.42"
        assert fmt_num(0.42, 2) == "0.42"

    def test_negative_bounded_value(self):
        assert fmt_num(-0.34, 2, "cliffs_delta") == "-.34"

    def test_nan_and_none_render_as_na(self):
        assert fmt_num(float("nan")) == "NA"
        assert fmt_num(None) == "NA"

    def test_ci_format(self):
        assert fmt_ci(1.23, 1.88) == "95% CI [1.23, 1.88]"
        assert fmt_ci(0.09, 0.32, name="cliffs_delta") == "95% CI [.09, .32]"

    def test_large_integer_valued_statistic_prints_as_integer(self):
        # A Mann-Whitney U of 4,128,841 must not print as 4128841.00.
        assert fmt_stats({"U": 4128841.0}) == "U = 4,128,841"

    def test_df_prints_without_decimals(self):
        assert fmt_stats({"df": 4.0}) == "df = 4"

    def test_df_pair_renders_as_parentheses(self):
        assert fmt_stats({"F": (2, 88)}) == "F(2, 88)"


# the no-bare-p-value rule

class TestEffectSizeIsMandatory:
    def test_result_without_effect_size_raises(self):
        rep = APAReport("t", rq="rq1")
        with pytest.raises(APAReportError, match="effect size"):
            rep.result("Something predicted something", stats={"b": 1.0}, p=0.01)

    def test_result_dataclass_rejects_non_effectsize(self):
        with pytest.raises(APAReportError):
            Result(label="x", stats={}, p=0.01, effect="d = 0.4")  # type: ignore[arg-type]

    def test_effect_size_with_reversed_ci_raises(self):
        with pytest.raises(APAReportError, match="reversed"):
            EffectSize("OR", 1.5, (1.9, 1.2))

    def test_effect_size_without_value_raises(self):
        with pytest.raises(APAReportError):
            EffectSize("OR", None)  # type: ignore[arg-type]

    def test_missing_ci_is_flagged_by_validate(self):
        rep = APAReport("t", rq="rq1")
        rep.result("X predicted Y", stats={"b": 0.4}, p=0.01,
                   effect=EffectSize("OR", 1.5))
        assert any("confidence interval" in p for p in rep.validate())


# sentence construction

class TestSentences:
    def test_full_apa_sentence(self):
        r = Result(
            label="Divergence significantly predicted task success",
            stats={"b": 0.42, "SE": 0.11, "z": 3.82}, p=0.000133,
            effect=EffectSize("OR", 1.52, (1.23, 1.88)))
        assert r.sentence() == (
            "Divergence significantly predicted task success, b = 0.42, SE = 0.11, "
            "z = 3.82, p < .001, OR = 1.52, 95% CI [1.23, 1.88].")

    def test_sentence_always_ends_with_the_effect_size(self):
        r = Result(label="X predicted Y", stats={"b": 0.1}, p=0.5,
                   effect=EffectSize("OR", 1.05, (0.9, 1.2)))
        assert r.sentence().rstrip(".").endswith("95% CI [0.90, 1.20]")

    def test_significance_flag(self):
        r = Result(label="x", stats={}, p=0.03, effect=EffectSize("d", 0.2, (0.1, 0.3)))
        assert r.is_significant(0.05) is True
        assert r.is_significant(0.01) is False


class TestSignificanceLanguageGuard:
    def test_claiming_significance_above_alpha_warns(self):
        rep = APAReport("t", rq="rq1")
        rep.result("Divergence significantly predicted success", stats={"b": 0.1}, p=0.42,
                   effect=EffectSize("OR", 1.05, (0.92, 1.20)))
        assert any("claims significance" in w for w in rep.validate())

    def test_claiming_null_below_alpha_warns(self):
        rep = APAReport("t", rq="rq1")
        rep.result("Divergence did not significantly predict success",
                   stats={"b": 0.6}, p=0.0001,
                   effect=EffectSize("OR", 1.8, (1.4, 2.3)))
        assert any("claims a null result" in w for w in rep.validate())

    def test_consistent_language_produces_no_warning(self):
        rep = APAReport("t", rq="rq1")
        rep.result("Divergence significantly predicted success", stats={"b": 0.6}, p=0.0001,
                   effect=EffectSize("OR", 1.8, (1.4, 2.3)))
        assert not any("claims" in w for w in rep.validate())


# document structure

@pytest.fixture
def filled_report():
    rep = APAReport("Prospective divergence", rq="rq1",
                    manifest={"script": "run_rq1.py", "git_commit": "a3f9c21", "seed": 20260910})
    rep.sample(n_started=5851, n_sessions=5709,
               exclusions=[("no stated plan", 142, "no prospective span")])
    rep.descriptives([{"variable": "divergence", "n": 5709, "M": 0.41, "SD": 0.22}])
    rep.assumption("VIF", "all VIF < 2.4", passed=True)
    rep.result("Divergence significantly predicted task success",
               stats={"b": 0.42, "SE": 0.11, "z": 3.82}, p=0.000133,
               effect=EffectSize("OR", 1.52, (1.23, 1.88)), n=5709)
    rep.method_paragraph("We fitted a mixed-effects logistic regression.")
    return rep


class TestStructure:
    def test_all_eleven_sections_present_and_ordered(self, filled_report):
        text = filled_report.render()
        positions = [text.index(f"{i}. ") for i in range(1, 12)]
        assert positions == sorted(positions), "sections are out of order"

    def test_empty_sections_are_declared_not_dropped(self):
        rep = APAReport("t", rq="rq1")
        text = rep.render()
        # A never-run assumption check must be visible, not invisible.
        assert "4. ASSUMPTION CHECKS" in text
        assert "not applicable" in text

    def test_run_header_carries_provenance(self, filled_report):
        text = filled_report.render()
        for token in ("run_rq1.py", "a3f9c21", "20260910"):
            assert token in text

    def test_placeholder_snapshot_raises_a_visible_warning(self):
        rep = APAReport("t", rq="rq1",
                        manifest={"extractor_snapshot": "REPLACE_WITH_DATED_SNAPSHOT_ID"})
        assert "not replicable" in rep.render()

    def test_effect_size_table_is_generated_from_results(self, filled_report):
        text = filled_report.render()
        assert "6. EFFECT SIZES WITH CONFIDENCE INTERVALS" in text
        assert "1.52" in text.split("6. EFFECT SIZES")[1]

    def test_exclusion_cascade_totals(self, filled_report):
        assert "Total excluded: 142" in filled_report.render()

    def test_strict_mode_refuses_an_incomplete_report(self):
        rep = APAReport("t", rq="rq1")
        with pytest.raises(APAReportError, match="not submission-grade"):
            rep.render(strict=True)

    def test_strict_mode_accepts_a_complete_report(self, filled_report):
        filled_report.captions(figures=[{"number": "1", "caption": "c", "alt": "a"}])
        assert filled_report.render(strict=True)

    def test_no_bare_p_value_appears_in_prose(self, filled_report):
        """Every p in the inferential section is adjacent to an effect size."""
        section = filled_report.render().split("5. INFERENTIAL")[1].split("6. EFFECT")[0]
        for line in section.splitlines():
            if "p < ." in line or "p = ." in line:
                joined = section.replace("\n", " ")
                assert "CI [" in joined

    def test_save_writes_a_file(self, filled_report, tmp_path):
        out = filled_report.save(tmp_path / "rq1_apa_report.txt")
        assert out.exists() and out.read_text().startswith("=")


class TestFlipsAreStatedPlainly:
    def test_a_flipped_conclusion_gets_its_own_block(self):
        rep = APAReport("t", rq="rq1")
        rep.robustness([{"check": "alternative model", "result": "OR = 1.19",
                         "conclusion_holds": False, "note": "CI crosses 1"}])
        text = rep.render()
        assert "CONCLUSIONS THAT DID NOT HOLD" in text
        assert "FLIPS" in text


class TestTextTable:
    def test_columns_align(self):
        lines = text_table(["a", "bbbb"], [["x", "1"], ["yyyy", "22"]])
        assert len(lines) == 4          # header, rule, two rows
        assert lines[1].strip().startswith("----")

    def test_missing_cells_do_not_crash(self):
        lines = text_table(["a", "b", "c"], [["only one"]])
        assert "only one" in lines[-1]
