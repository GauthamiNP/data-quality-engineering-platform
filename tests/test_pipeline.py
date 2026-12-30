from __future__ import annotations

import io
import json
import zipfile

import polars as pl
import pytest
from conftest import SAMPLES, column, csv, look

from dqplatform.clean import Step, build_plan
from dqplatform.cli import main
from dqplatform.export import audit_dict, audit_html, bundle, to_csv, to_json, to_zip, typed_frame
from dqplatform.ingest import load_bytes
from dqplatform.metrics import show
from dqplatform.pipeline import run
from dqplatform.rules import load_rules

ORDERS = str(SAMPLES / "messy_orders.csv")
RULES = str(SAMPLES / "orders_rules.yaml")


@pytest.fixture(scope="module")
def result(orders, orders_before):
    plan = build_plan(orders_before.issues, orders_before.profiles)
    return run(orders, orders_before, plan, load_rules(RULES))


def test_recommended_plan_leaves_only_judgement_calls(result):
    left = {i.kind for i in result.after.issues}
    assert left == {"missing", "invalid_format", "outliers", "possible_typos", "constant"}
    assert result.after.scorecard.overall > result.before.scorecard.overall
    assert result.cleaned.filled_cells == 0


def test_blanking_bad_values_costs_completeness(result):
    """The score must not reward hiding problems."""
    data = column(["1"] * 8 + ["bad", "worse"])
    before = look(data)
    after = run(data, before, [Step("type_mismatch", "x", "blank")]).after
    assert after.scorecard.validity > before.scorecard.validity
    assert after.scorecard.completeness < before.scorecard.completeness


def test_exports_agree(result):
    frame = typed_frame(result.after, result.settings)
    assert frame.schema["quantity"] == pl.Int64
    assert frame.schema["order_date"] == pl.Date
    assert frame.schema["pin_code"] == pl.String
    files = bundle(result)
    again = load_bytes(files["messy_orders_cleaned.csv"], "again.csv")
    assert again.frame.height == frame.height == 600
    assert len(json.loads(files["messy_orders_cleaned.json"])) == 600
    assert pl.read_parquet(io.BytesIO(files["messy_orders_cleaned.parquet"])).equals(frame)
    with zipfile.ZipFile(io.BytesIO(to_zip(files))) as archive:
        assert set(archive.namelist()) == set(files)


def test_columns_with_leftover_problems_stay_text():
    data = column(["1"] * 9 + ["bad"])
    after = run(data, look(data), []).after
    assert json.loads(to_json(after, run(data, look(data), []).settings))[-1]["x"] == "bad"
    assert b"bad" in to_csv(after)


def test_report_escapes_uploaded_text():
    data = csv('n,x\n1," <script>alert(1)</script>"\n2,b\n')
    report = audit_html(run(data, look(data), [Step("whitespace", "x", "trim")])).decode()
    assert "<script>alert" not in report
    assert "&lt;script&gt;" in report


def test_scores_never_round_up_to_perfect(result):
    assert show(99.96) == "99.9"
    assert show(100.0) == "100.0"
    assert result.after.scorecard.inconsistent_cells > 0
    assert f"{show(result.after.scorecard.consistency)}%" in audit_html(result).decode()


def test_audit_totals_match_the_logs(result):
    audit = audit_dict(result)
    assert audit["totals"]["cells_changed"] == sum(a["cells_changed"] for a in audit["actions"])
    assert audit["totals"]["rows_removed"] == audit["scores"]["before"]["rows"] - 600
    json.dumps(audit)


def test_removing_everything_is_refused():
    data = csv("n,x\n1,\n2,\n")
    with pytest.raises(ValueError, match="removes all"):
        run(data, look(data), [Step("missing", "x", "drop_rows")])


def test_cli(tmp_path, capsys):
    assert main(["profile", ORDERS]) == 0
    assert main(["suggest-rules", ORDERS]) == 0
    assert main(["validate", ORDERS, "--rules", RULES, "--engine", "pandera"]) == 1
    out = tmp_path / "a"
    main(["clean", ORDERS, "--out", str(out)])
    plan = out / "cleaning_plan.json"
    again = tmp_path / "b"
    assert main(["clean", ORDERS, "--plan", str(plan), "--out", str(again)]) == 0
    name = "messy_orders_cleaned.csv"
    assert (out / name).read_bytes() == (again / name).read_bytes()
    capsys.readouterr()
    assert main(["profile", "absent.csv"]) == 2
    assert "File not found" in capsys.readouterr().err
