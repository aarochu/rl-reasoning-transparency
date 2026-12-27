import json
import tarfile

import pytest

from scripts.release import collect_files, write_release


@pytest.fixture
def source(tmp_path):
    run = tmp_path / "results" / "main" / "greedy_1024" / "base"
    run.mkdir(parents=True)
    (run / "predictions.jsonl").write_text('{"response": "\\\\boxed{A}"}\n')
    record = {"name": "base", "adapter": None, "hostname": "a-machine", "cwd": "a/folder"}
    (run / "run.json").write_text(json.dumps(record))
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "job.out").write_text("a log")
    return tmp_path


def test_records_are_cleaned_and_logs_left_out(source, tmp_path):
    files = collect_files(tmp_path, source, [], "abc123")
    assert b"from commit abc123 of" in files["DATA.md"]
    assert json.loads(files["results/main/greedy_1024/base/run.json"]) == {
        "name": "base",
        "adapter": None,
    }
    assert not any("logs" in n for n in files)
    target = tmp_path / "archive" / "release.tar.gz"
    write_release(files, target)
    with tarfile.open(target) as tar:
        names = {n.split("/", 1)[1] for n in tar.getnames()}
        assert {m.uname for m in tar.getmembers()} == {""}
    assert names == {*files, "SHA256SUMS"}


# Split up so that this file doesn't stop a release itself.
@pytest.mark.parametrize(
    "text",
    ["saved to /" + "home/abc123/x", "ran on gpu" + "017", "a@" + "school.edu", "hf_" + "a" * 30],
)
def test_private_details_stop_the_release(tmp_path, text):
    target = tmp_path / "release.tar.gz"
    with pytest.raises(ValueError, match="private details"):
        write_release({"notes.md": text.encode()}, target)
    assert not target.exists()


def test_a_listed_word_stops_it_without_being_repeated(tmp_path):
    with pytest.raises(ValueError) as error:
        write_release({"a.csv": b"by XY99"}, tmp_path / "r.tar.gz", ("xy99",))
    assert "a.csv" in str(error.value) and "xy99" not in str(error.value).lower()
