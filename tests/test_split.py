from src.split import split


def test_no_leakage():
    items = [str(i) for i in range(100)]
    parts = split(items, (0.6, 0.15), seed=42)
    merged = parts["train"] + parts["val"] + parts["test"]
    assert sorted(merged) == sorted(items)