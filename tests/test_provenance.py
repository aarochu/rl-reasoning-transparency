import subprocess
from types import SimpleNamespace

from eval import provenance


def test_commit_is_found_without_the_git_command(tmp_path, monkeypatch):
    commit = "a" * 40
    git = tmp_path / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    (git / "refs" / "heads" / "main").write_text(commit + "\n")
    assert provenance._commit_from_files(tmp_path) == commit

    (git / "refs" / "heads" / "main").unlink()
    (git / "packed-refs").write_text(f"# pack-refs\n{commit} refs/heads/main\n")
    assert provenance._commit_from_files(tmp_path) == commit
    (git / "HEAD").write_text(commit + "\n")
    assert provenance._commit_from_files(tmp_path) == commit
    assert provenance._commit_from_files(tmp_path / "missing") is None

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)
    monkeypatch.setattr(provenance, "ROOT", tmp_path)
    info = provenance.collect({})
    assert info["git_commit"] == commit
    assert info["git_dirty"] is None  # unknown without git, not clean


def test_source_hash_changes_with_the_code(tmp_path):
    (tmp_path / "eval").mkdir()
    code = tmp_path / "eval" / "a.py"
    code.write_text("x = 1\n")
    before = provenance.source_hash(tmp_path)
    assert provenance.source_hash(tmp_path) == before
    code.write_text("x = 2\n")
    assert provenance.source_hash(tmp_path) != before


def test_model_commit_only_trusts_a_full_revision():
    config = SimpleNamespace(_commit_hash=None)
    assert provenance.model_commit(config, "b" * 40) == "b" * 40
    assert provenance.model_commit(config, "main") is None
    assert provenance.model_commit(SimpleNamespace(_commit_hash="c" * 40), "main") == "c" * 40
