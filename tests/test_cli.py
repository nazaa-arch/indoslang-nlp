"""Unit tests for the CLI."""

import tempfile
from pathlib import Path

from indoslang.cli import main


def test_cli_normalize_txt():
    with tempfile.TemporaryDirectory() as tmpdir:
        in_file = Path(tmpdir) / "input.txt"
        out_file = Path(tmpdir) / "output.txt"
        in_file.write_text("gw mager bgt\nbsk ktmuan yaa\n", encoding="utf-8")

        exit_code = main(["normalize", "--input", str(in_file), "--output", str(out_file)])
        assert exit_code == 0
        assert out_file.exists()

        lines = out_file.read_text(encoding="utf-8").splitlines()
        assert lines[0] == "saya malas gerak banget"
        assert lines[1] == "besok ketemuan ya"


def test_cli_normalize_csv():
    with tempfile.TemporaryDirectory() as tmpdir:
        in_file = Path(tmpdir) / "dataset.csv"
        out_file = Path(tmpdir) / "cleaned.csv"
        in_file.write_text("id,teks\n1,gw mager bgt\n2,produknya bgs bangeeet\n", encoding="utf-8")

        exit_code = main(["normalize", "--input", str(in_file), "--output", str(out_file), "--column", "teks"])
        assert exit_code == 0
        assert out_file.exists()

        content = out_file.read_text(encoding="utf-8")
        assert "saya malas gerak banget" in content
        assert "produknya bagus banget" in content


def test_cli_update_dicts_offline():
    exit_code = main(["update-dicts", "--offline"])
    assert exit_code == 0


def test_cli_jsonl_and_analyze(capsys):
    import json

    with tempfile.TemporaryDirectory() as tmpdir:
        in_jsonl = Path(tmpdir) / "in.jsonl"
        out_jsonl = Path(tmpdir) / "out.jsonl"
        in_jsonl.write_text(
            json.dumps({"id": 1, "text": "gw mager bgt bangeeet"}) + "\n",
            encoding="utf-8",
        )
        rc = main(["normalize", "-i", str(in_jsonl), "-o", str(out_jsonl), "--deduplicate"])
        assert rc == 0
        rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert rows[0]["text_normalized"] == "saya malas gerak banget"

    capsys.readouterr()
    rc2 = main(["analyze", "--text", "tidak bagus banget sih 😡 wkwk"])
    assert rc2 == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["features"]["negation_count"] == 1
    assert payload["features"]["sarcasm_score"] > 0
    assert "code_switching" in payload
