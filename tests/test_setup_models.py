"""Model setup: checkpoint installs must never leave a truncated file where a later run would accept it."""

from __future__ import annotations

import hashlib
import http.client
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from persona_flowhmr import cli, setup_models
from persona_flowhmr.paths import resolve_models_dir


def test_interrupted_checkpoint_copy_leaves_nothing_in_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models = tmp_path / "models"
    present = tmp_path / "present.bin"
    present.write_bytes(b"ok")
    ckpt = models / "flowhmr_latest" / "flowhmr_latest.ckpt"
    cached = tmp_path / "hf-cache.ckpt"
    cached.write_bytes(b"x" * 4096)

    monkeypatch.setattr(setup_models, "MODELS_DIR", models)
    for name in ("YOLOX_CKPT_PATH", "FLOWHMR_CFG_PATH", "J_REGRESSOR_PATH"):
        monkeypatch.setattr(setup_models, name, present)
    monkeypatch.setattr(setup_models, "FLOWHMR_CKPT_PATH", ckpt)
    monkeypatch.setattr(setup_models, "hf_hub_download", lambda **_kw: str(cached))

    def copy_until_disk_full(src: str, dst: Path) -> None:
        Path(dst).write_bytes(Path(src).read_bytes()[:1000])
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(setup_models, "shutil", SimpleNamespace(copyfile=copy_until_disk_full))

    with pytest.raises(OSError):
        setup_models.download_missing_models()
    assert not ckpt.exists()  # a retry downloads it again instead of trusting a partial checkpoint


def test_resolve_models_dir_discovers_main_repo_models_from_git_worktree(tmp_path: Path) -> None:
    main_repo = tmp_path / "main-repo"
    main_models = main_repo / "models"
    main_models.mkdir(parents=True)
    (main_models / "motion_stats.json").write_text("{}", encoding="utf-8")

    wt_git_admin = main_repo / ".git" / "worktrees" / "feature-wt"
    wt_git_admin.mkdir(parents=True)
    (wt_git_admin / "commondir").write_text("../..\n", encoding="utf-8")

    worktree = tmp_path / "orca-workspaces" / "feature-wt"
    worktree.mkdir(parents=True)
    (worktree / ".git").write_text(f"gitdir: {wt_git_admin.as_posix()}\n", encoding="utf-8")

    # Fresh worktree with no local `models/` resolves automatically to `main_repo / "models"`.
    assert resolve_models_dir(worktree, env_override="") == main_models.resolve()

    # Explicit environment override still takes precedence when set.
    custom = tmp_path / "custom-models"
    assert resolve_models_dir(worktree, env_override=str(custom)) == custom.resolve()


FACE_CONTENT = {"network.tflite": b"weights" * 3000, "head.npz": b"points" * 200}


@pytest.fixture
def face_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[Path, bytes]:
    """Two small files in place of Google's, and all others in place already."""
    present = tmp_path / "present.bin"
    present.write_bytes(b"ok")
    for name in ("YOLOX_CKPT_PATH", "FLOWHMR_CKPT_PATH", "FLOWHMR_CFG_PATH", "J_REGRESSOR_PATH", "MOTION_STATS_PATH"):
        monkeypatch.setattr(setup_models, name, present)
    monkeypatch.setattr(setup_models, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(setup_models, "is_sam3d_available", lambda: True)
    files = {tmp_path / "gnm" / name: content for name, content in FACE_CONTENT.items()}
    downloads = {
        path: ("google/face", "abc", f"v4/{path.name}", len(content), hashlib.sha256(content).hexdigest())
        for path, content in files.items()
    }
    monkeypatch.setattr(setup_models, "_FACE_DOWNLOADS", downloads)
    return files


def _serve(monkeypatch: pytest.MonkeyPatch, sites: dict[str, object]) -> list[str]:
    """Have each site answer with an exception or with what it makes of a file, and list who was asked for what."""
    asked = []

    def urlopen(request: object, timeout: float) -> io.BytesIO:
        site, _, rest = request.full_url.removeprefix("https://").partition("/")
        name = next(name for name in FACE_CONTENT if rest.endswith(name))
        asked.append(f"{site} {name}")
        answer = sites[site]
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(answer(FACE_CONTENT[name]))

    monkeypatch.setattr(setup_models.urllib.request, "urlopen", urlopen)
    return asked


def test_face_files_are_only_downloaded_on_request(face_files, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _serve(monkeypatch, {"huggingface.co": lambda content: content})
    setup_models.download_missing_models()
    assert asked == [] and not any(path.exists() for path in face_files)
    setup_models.download_missing_models(face=True)
    assert asked == ["huggingface.co network.tflite", "huggingface.co head.npz"]
    assert {path: path.read_bytes() for path in face_files} == face_files
    setup_models.download_missing_models(face=True)
    assert len(asked) == 2  # Both are there now.


@pytest.mark.parametrize(
    "trouble",
    [
        OSError("unreachable"),
        http.client.IncompleteRead(b"half"),
        lambda content: content[:-1],
        lambda content: content[::-1],
    ],
)
def test_face_files_come_from_modelscope_when_hugging_face_fails(face_files, monkeypatch, trouble) -> None:
    asked = _serve(monkeypatch, {"huggingface.co": trouble, "modelscope.cn": lambda content: content})
    setup_models.download_missing_models(face=True)
    assert [line.split()[0] for line in asked] == ["huggingface.co", "modelscope.cn"] * 2
    assert {path: path.read_bytes() for path in face_files} == face_files


@pytest.mark.parametrize("damage", [lambda content: content[:-1], lambda content: content[::-1]], ids=["short", "wrong"])
def test_setup_replaces_a_damaged_face_file(face_files, monkeypatch: pytest.MonkeyPatch, damage) -> None:
    asked = _serve(monkeypatch, {"huggingface.co": lambda content: content})
    setup_models.download_missing_models(face=True)
    head = next(path for path in face_files if path.name == "head.npz")
    head.write_bytes(damage(face_files[head]))
    asked.clear()
    setup_models.download_missing_models(face=True)
    assert asked == ["huggingface.co head.npz"] and head.read_bytes() == face_files[head]


def test_face_tracking_is_ready_once_all_files_are_there_in_full(face_files) -> None:
    *others, last = face_files.items()
    for path, content in others:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
    path, content = last
    for there, ready in ((None, False), (content[:-1], False), (content, True)):
        if there is not None:
            path.write_bytes(there)
        assert setup_models.is_face_available() == setup_models.check_models_status()["face_ready"] == ready


def test_wrong_face_file_is_never_kept(face_files, monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, {"huggingface.co": lambda content: content[::-1], "modelscope.cn": OSError("unreachable")})
    with pytest.raises(RuntimeError, match=r"network\.tflite .*huggingface.co: SHA256.*modelscope.cn: unreachable"):
        setup_models.download_missing_models(face=True)
    assert not list(next(iter(face_files)).parent.iterdir())


def test_setup_command_gets_the_face_files_on_request(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    download = Mock(return_value={"face_ready": True})
    monkeypatch.setattr(cli, "download_missing_models", download)
    assert cli.main(["setup"]) == cli.main(["setup", "--face"]) == 0
    assert [call.kwargs["face"] for call in download.call_args_list] == [False, True]

    download.side_effect = RuntimeError("Could not download network.tflite")
    assert cli.main(["setup", "--face"]) == 1
    assert "Could not download network.tflite" in capsys.readouterr().err
