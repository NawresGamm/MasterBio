from data_quality import (
    classify_water_vapor_metric,
    classify_oxygen_metric,
    apply_unit_policy,
    parse_mean_std_n,
    infer_constituent_roles,
    merge_provenance,
    enrich_record,
)
from value_units import enrich_property_raw_std


def test_classify_water_vapor_metric():
    assert classify_water_vapor_metric("g/m²/day") == "wvtr"
    assert classify_water_vapor_metric("g m-2 day-1") == "wvtr"
    assert classify_water_vapor_metric("g·mm·m⁻²·day⁻¹·kPa⁻¹") == "wvp"
    assert classify_water_vapor_metric("g mm / m2 day kPa") == "wvp"
    assert classify_water_vapor_metric(None) == "unknown"
    assert classify_water_vapor_metric("", "WVTR") == "wvtr"
    assert classify_water_vapor_metric("", "WVP") == "wvp"


def test_classify_oxygen_metric():
    assert classify_oxygen_metric("cm3/m2/day") == "otr"
    assert classify_oxygen_metric("cm³·mm·m⁻²·day⁻¹·kPa⁻¹") == "op"
    assert classify_oxygen_metric("", "OTR") == "otr"
    assert classify_oxygen_metric("", "oxygen permeability") == "op"
    assert classify_oxygen_metric(None) == "unknown"


def test_apply_unit_policy_as_reported_strips_and_unverifies():
    rec = {
        "tensile_strength_mpa": 45.0,
        "tensile_strength_mpa_raw_unit": "MPa",
        "tensile_strength_mpa_std_unit": "as_reported",
        "unit_system_verified": True,
    }
    out = apply_unit_policy(rec)
    assert out["tensile_strength_mpa"] == 45.0
    assert out["tensile_strength_mpa_raw_unit"] == "MPa"
    assert not out.get("tensile_strength_mpa_std_unit")
    assert out["unit_system_verified"] is False


def test_apply_unit_policy_missing_raw_unit():
    rec = {
        "water_vapor_permeability": 1.2,
        "water_vapor_permeability_raw_value": 1.2,
        "water_vapor_permeability_raw_unit": None,
        "water_vapor_permeability_std_unit": "as_reported",
        "unit_system_verified": True,
    }
    out = apply_unit_policy(rec)
    assert out["water_vapor_permeability"] == 1.2
    assert not out.get("water_vapor_permeability_raw_unit")
    assert not out.get("water_vapor_permeability_std_unit")
    assert out["unit_system_verified"] is False


def test_parse_mean_std_n():
    mean, std, n, raw = parse_mean_std_n("12.5 ± 0.3 (n=5)")
    assert mean == 12.5
    assert std == 0.3
    assert n == 5
    assert "12.5" in raw and "0.3" in raw


def test_infer_constituent_roles_matrix_and_plasticizer():
    primary, present = infer_constituent_roles({
        "polymer_matrix": "chitosan",
        "plasticizer_type": "glycerol",
        "plasticizer_raw_value": 30,
    })
    assert primary == "polymer_matrix"
    assert "polymer_matrix" in present
    assert "plasticizer" in present


def test_merge_provenance_sets_formulation_level_fields():
    rec = {}
    out = merge_provenance(rec, provenance={
        "source_page": 7,
        "value_source": "figure",
        "source_table_or_figure": "Fig. 3",
    })
    assert out["source_page"] == 7
    assert out["value_source"] == "figure"
    assert out["source_table_or_figure"] == "Fig. 3"


def test_merge_provenance_writes_property_override_when_different():
    rec = {
        "source_page": 4,
        "value_source": "table",
        "source_table_or_figure": "Table 2",
    }
    out = merge_provenance(rec, provenance={
        "source_page": 4,
        "value_source": "table",
        "source_table_or_figure": "Table 2",
        "property_overrides": {
            "tensile_strength_mpa": {
                "source_page": 5,
                "value_source": "text",
                "source_table_or_figure": "Section 3.2",
            },
        },
    })
    assert out["tensile_strength_mpa_source_page"] == 5
    assert out["tensile_strength_mpa_value_source"] == "text"
    assert out["tensile_strength_mpa_source_table_or_figure"] == "Section 3.2"


def test_merge_provenance_skips_override_when_same_as_formulation_meta():
    rec = {
        "source_page": 4,
        "value_source": "table",
        "source_table_or_figure": "Table 2",
    }
    out = merge_provenance(rec, provenance={
        "source_page": 4,
        "value_source": "table",
        "source_table_or_figure": "Table 2",
        "property_overrides": {
            "tensile_strength_mpa": {
                "source_page": 4,
                "value_source": "table",
                "source_table_or_figure": "Table 2",
            },
        },
    })
    assert "tensile_strength_mpa_source_page" not in out
    assert "tensile_strength_mpa_value_source" not in out
    assert "tensile_strength_mpa_source_table_or_figure" not in out


def test_enrich_property_raw_std_no_as_reported_std_unit():
    rec = {
        "water_vapor_permeability": 1.2,
        "water_vapor_permeability_raw_value": 1.2,
        "water_vapor_permeability_raw_unit": "g/m2/day",
    }
    out = enrich_property_raw_std(rec)
    # as_reported must NOT populate std_unit as if converted
    assert not out.get("water_vapor_permeability_std_unit")


def test_enrich_record_sets_metric_and_stats():
    rec = {
        "water_vapor_permeability": "1.2 +/- 0.1 (n=3)",
        "water_vapor_permeability_raw_unit": "g/m2/day",
        "polymer_matrix": "starch",
    }
    out = enrich_record(rec, provenance={"source_page": 4, "value_source": "table",
                                         "source_table_or_figure": "Table 2"})
    assert out["water_vapor_metric"] == "wvtr"
    assert out["water_vapor_permeability"] == 1.2
    assert out["water_vapor_permeability_std"] == 0.1
    assert out["water_vapor_permeability_n"] == 3
    assert out["source_page"] == 4
    assert out["value_source"] == "table"


def test_enrich_record_uses_water_vapor_label_hint():
    rec = {
        "water_vapor_permeability": 1.5,
        "water_vapor_permeability_raw_value": 1.5,
        "water_vapor_permeability_raw_unit": "g/m2/day",
        "_water_vapor_label_hint": "WVTR",
    }
    out = enrich_record(rec, provenance={
        "value_source": "table",
        "source_table_or_figure": "Table 1",
        "source_page": 3,
    })
    assert out["water_vapor_metric"] == "wvtr"
    assert out["value_source"] == "table"
    assert out["source_table_or_figure"] == "Table 1"
    assert out["source_page"] == 3
