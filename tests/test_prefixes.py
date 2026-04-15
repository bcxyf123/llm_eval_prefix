from eval_prefix.prefixes import load_prefixes


def test_load_prefixes_requires_exactly_eight_entries(tmp_path):
    prefix_file = tmp_path / "prefixes.yaml"
    prefix_file.write_text("- p0\n- p1\n", encoding="utf-8")

    try:
        load_prefixes(prefix_file)
    except ValueError as exc:
        assert "expected exactly 8 prefixes" in str(exc)
    else:
        raise AssertionError("expected ValueError")
