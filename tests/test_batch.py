import pandas as pd

from src.data_pipeline import RAW_FEATURES
from src.serving.predict_batch import main


def _write_input(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def _row(i, **over):
    r = {"txn_id": f"b{i}", "Time": 1000.0 + i, "Amount": 20.0}
    r.update({c: 0.0 for c in RAW_FEATURES if c not in ("Time", "Amount")})
    r.update(over)
    return r


def test_batch_scores_and_rejects(tmp_path):
    inp, out = tmp_path / "in.csv", tmp_path / "out.csv"
    _write_input(inp, [_row(0), _row(1, Amount=-1), _row(2, V5=None), _row(3)])
    assert main(["--input", str(inp), "--output", str(out)]) == 0
    res = pd.read_csv(out)
    assert list(res["txn_id"]) == ["b0", "b1", "b2", "b3"]
    assert res.loc[1, "mode"] == "rejected"
    assert (res.loc[[0, 2, 3], "mode"] == "model").all()
    assert res.loc[[0, 2, 3], "fraud_score"].between(0, 1).all()


def test_batch_missing_input_file(tmp_path):
    assert main(["--input", str(tmp_path / "nope.csv"),
                 "--output", str(tmp_path / "o.csv")]) == 1


def test_batch_missing_required_column(tmp_path):
    inp = tmp_path / "in.csv"
    pd.DataFrame([{"txn_id": "x", "Time": 1.0}]).to_csv(inp, index=False)
    assert main(["--input", str(inp), "--output", str(tmp_path / "o.csv")]) == 1