import pandas as pd


def test_required_columns():
    required = {"ID"}
    df = pd.DataFrame({"ID": [1, 2, 3]})
    assert required.issubset(df.columns)
