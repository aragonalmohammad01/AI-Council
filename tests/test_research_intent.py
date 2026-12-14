import pytest

from backend.research_intent import analyze_intent, plan_query


def test_keeps_product_and_punctuated_version_from_swedish_question():
    intent = analyze_intent("Är CPython 3.13:s free-threaded läge förvalt?")
    assert intent.versions == ("3.13",)
    assert intent.products == ("CPython",)
    plan = plan_query(intent, "cpython documentation gil slot release", "Vilken GIL-regel gäller?", "official_docs")
    assert plan.original_query == "cpython documentation gil slot release"
    assert "CPython 3.13" in plan.query and "free-threaded" in plan.query
    assert any("begränsning" in reason for reason in plan.reasons)


def test_dates_periods_places_and_jurisdictions_remain_explicit():
    intent = analyze_intent(
        "Vilka beslut gällde i Göteborg enligt svensk rätt under 2020–2023, särskilt den 2022-10-12?"
    )
    kinds = {item.kind: item for item in intent.constraints}
    assert kinds["period"].text == "2020–2023"
    assert (kinds["period"].start_date, kinds["period"].end_date) == ("2020-01-01", "2023-12-31")
    assert kinds["date"].text == kinds["date"].start_date == "2022-10-12"
    assert kinds["geography"].text == "Göteborg"
    assert kinds["jurisdiction"].text == "svensk rätt"
    planned = plan_query(intent, "statistik beslut", "Beslut om luftkvalitet", "government")
    assert all(value in planned.query for value in ("2020–2023", "2022-10-12", "Göteborg", "svensk rätt"))


@pytest.mark.parametrize(
    ("question", "kind", "value"),
    [
        ("Did Mozilla Firefox v128.3.0 change TLS support?", "version", "128.3.0"),
        ("Which controls come from ISO 27001:2022?", "standard", "ISO 27001:2022"),
        ("Vad rekommenderar Världshälsoorganisationen om vaccination?", "organization", "Världshälsoorganisationen"),
        ("What changed in “quantum error correction” after 2021?", "topic", "quantum error correction"),
        ("Does the GDPR apply under EU law in France?", "jurisdiction", "EU law"),
        ("Vilka åtgärder vidtogs före 12 oktober 2022?", "date", "12 oktober 2022"),
        ("Which findings were published since October 12, 2022?", "date", "October 12, 2022"),
    ],
)
def test_detects_portable_explicit_scope(question, kind, value):
    assert any(item.kind == kind and item.text == value for item in analyze_intent(question).constraints)


def test_corrective_query_avoids_conflicting_version_and_turns_to_a_primary_source():
    intent = analyze_intent("Does Firefox 115.3 support feature Y?")
    plan = plan_query(intent, "Firefox 128.1 improved feature Y", "Whether feature Y is supported", "official_docs",
                      corrective=True, focus="contradicting")
    assert "Firefox 115.3" in plan.query
    assert "128.1" not in plan.query
    assert "release notes" in plan.query and "limitations" in plan.query
    assert plan.corrective
    assert plan.scope_signature != plan_query(intent, "feature Y", "feature Y", "official_docs").scope_signature


def test_cap_never_truncates_mandatory_anchors_or_search_terms():
    intent = analyze_intent("Do études in Québec cover 2023?")
    plan = plan_query(intent, " ".join(["étude"] * 9 + ["evidence" + str(i) for i in range(40)]),
                      "measurements of reported outcomes", "scientific")
    assert len(plan.query.encode()) <= 180
    assert all(a in plan.query for a in ("Québec", "2023"))
    assert plan.query.split()[-1].startswith("evidence") or plan.query.endswith("original study")


def test_distinct_explicit_anchors_prevent_query_merge():
    intent = analyze_intent("Which policy covers urban trees?")
    canada = plan_query(intent, "urban trees Canada 2024", "urban trees policy", "government")
    france = plan_query(intent, "urban trees France 2023", "urban trees policy", "government")
    assert "Canada" in canada.query and "France" in france.query
    assert canada.scope_signature != france.scope_signature


def test_keeps_technical_flags_and_negation_scope_intact():
    intent = analyze_intent("What changes in CPython 3.13t when starting with -X gil=0?")
    plan = plan_query(intent, "CPython 3.13t without GIL PYTHON_GIL=0", "runtime behavior", "official_docs")
    other = plan_query(intent, "CPython 3.13t with GIL PYTHON_GIL=1", "runtime behavior", "official_docs")
    assert intent.versions == ("3.13t",)
    assert "-X gil=0" in plan.query and "PYTHON_GIL=0" in plan.query
    assert "without GIL" in plan.query
    assert plan.scope_signature != other.scope_signature


def test_keeps_a_major_version_with_product_name():
    intent = analyze_intent("Which features are in PostgreSQL 16?")
    assert intent.products == ("PostgreSQL",)
    assert intent.versions == ("16",)


def test_uses_user_date_when_a_query_substitutes_a_different_year():
    intent = analyze_intent("Vad hände i Göteborg den 2022-10-12?")
    plan = plan_query(intent, "Göteborg 2024 beslut", "Beslut om luftkvalitet", "government")
    assert "2022-10-12" in plan.query and "2024" not in plan.query


def test_keeps_distinct_compatible_time_scopes_for_comparison():
    intent = analyze_intent("Vad hände i Göteborg under 2020–2023?")
    earlier = plan_query(intent, "Göteborg statistik 2020", "Beslut om luftkvalitet", "government")
    later = plan_query(intent, "Göteborg statistik 2023", "Beslut om luftkvalitet", "government")
    assert "2020–2023" in earlier.query and "2020–2023" in later.query
    assert earlier.scope_signature != later.scope_signature
