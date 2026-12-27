from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from subtitledock import nas
from subtitledock.config import Settings
from subtitledock.nas import NasError, NasMounter, friendly_mount_error
from subtitledock.nas_credentials import NasCredentialError


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        inbox_dir=tmp_path / "inbox",
        model_dir=tmp_path / "models",
        llm_api_key="test-key",
        llm_base_url="http://127.0.0.1:9/v1",
        llm_model="test-model",
        nas_unc="//192.168.1.10/share/--NOT YET",
        nas_vers="3.0",
    )


def test_mount_uses_temporary_credentials_file_and_removes_it(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    cred_dir = tmp_path / "shm"
    mounter = NasMounter(settings, cred_dir=cred_dir)
    observed = {}
    state = {"mounted": False}

    monkeypatch.setattr(nas, "is_cifs_mounted", lambda path: state["mounted"])

    def fake_run(cmd, **kwargs):
        joined = " ".join(cmd)
        assert "secret-pw" not in joined
        assert "password=" not in joined
        options = cmd[cmd.index("-o") + 1]
        cred_path = Path(options.split(",")[0].split("=", 1)[1])
        assert cred_path.parent == cred_dir
        if os.name == "posix":
            assert cred_path.stat().st_mode & 0o777 == 0o600
        observed["content"] = cred_path.read_text(encoding="utf-8")
        observed["cmd"] = cmd
        observed["options"] = options
        state["mounted"] = True
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(nas.subprocess, "run", fake_run)
    mounter.mount("alice", "secret-pw", domain="WORKGROUP", vers="3.1.1")

    assert observed["content"].splitlines() == [
        "username=alice",
        "password=secret-pw",
        "domain=WORKGROUP",
    ]
    assert observed["cmd"][:5] == [
        "mount",
        "-t",
        "cifs",
        "//192.168.1.10/share",
        str(settings.inbox_dir),
    ]
    assert "vers=3.1.1" in observed["options"]
    assert "iocharset=utf8" in observed["options"]
    # nosharesock forces a fresh TCP socket so a stale NAS connection is never
    # reused after a dropout (which otherwise fails with "Host is down").
    assert "nosharesock" in observed["options"]
    # The temporary credentials file is gone right after mount returns.
    assert list(cred_dir.iterdir()) == []


def test_mount_failure_is_mapped_and_password_never_leaks(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    cred_dir = tmp_path / "shm"
    mounter = NasMounter(settings, cred_dir=cred_dir)
    monkeypatch.setattr(nas, "is_cifs_mounted", lambda path: False)

    def fake_run(cmd, **kwargs):
        return SimpleNamespace(
            returncode=32,
            stdout="",
            stderr="mount error(13): Permission denied\nRefer to the mount.cifs(8) manual page",
        )

    monkeypatch.setattr(nas.subprocess, "run", fake_run)
    with pytest.raises(NasError) as excinfo:
        mounter.mount("alice", "wrong-pw")

    message = str(excinfo.value)
    assert "用户名或密码错误" in message
    assert "wrong-pw" not in message
    assert list(cred_dir.iterdir()) == []


def test_mount_validates_inputs(tmp_path):
    settings = _settings(tmp_path)
    mounter = NasMounter(settings, cred_dir=tmp_path / "shm")

    with pytest.raises(NasError):
        mounter.mount("alice", "line1\nline2")
    with pytest.raises(NasError):
        mounter.mount("alice", "pw", vers="3.0,evil=1")
    with pytest.raises(NasError):
        mounter.mount("alice\nbob", "pw")
    with pytest.raises(NasError):
        mounter.mount("", "pw")


def test_required_flag_uses_settings(tmp_path):
    settings = _settings(tmp_path)
    mounter = NasMounter(settings, cred_dir=tmp_path)
    assert mounter.required is True
    assert mounter.unc == "//192.168.1.10/share/--NOT YET"
    assert mounter.vers == "3.0"
    assert mounter.mounted() is False  # no cifs entry for the test path

    settings.nas_unc = ""
    assert mounter.required is False
    assert mounter.mounted() is False


def test_share_root_subpath_persistence_and_validation(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    settings.ensure_dirs()
    mounter = NasMounter(settings, cred_dir=tmp_path / "shm")
    assert mounter.share_root == "//192.168.1.10/share"
    assert mounter.default_subpath == "--NOT YET"
    assert mounter.selected_subpath == "--NOT YET"
    target = settings.inbox_dir / "videos" / "2026"
    target.mkdir(parents=True)
    (settings.inbox_dir / "--NOT YET").mkdir()
    monkeypatch.setattr(nas, "is_cifs_mounted", lambda path: True)
    assert mounter.select_subpath("videos/2026") == "videos/2026"
    assert mounter.inbox_path() == target
    state_file = settings.data_dir / "nas_state.json"
    assert state_file.is_file()
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert state == {"share": "//192.168.1.10/share", "subpath": "videos/2026"}
    # No credentials are ever written into the state file.
    assert "password" not in state_file.read_text(encoding="utf-8").lower()

    reloaded = NasMounter(settings, cred_dir=tmp_path / "shm")
    assert reloaded.selected_subpath == "videos/2026"
    assert reloaded.inbox_path() == target

    with pytest.raises(NasError):
        mounter.select_subpath("../escape")
    with pytest.raises(NasError):
        mounter.select_subpath("missing")
    assert mounter.selected_subpath == "videos/2026"
    assert mounter.select_subpath("") == ""
    assert mounter.inbox_path() == settings.inbox_dir


def test_friendly_mount_errors():
    assert "SMB" in friendly_mount_error("mount error(22): Invalid argument")
    assert "超时" in friendly_mount_error("mount error(115)")
    assert "不存在" in friendly_mount_error("mount error(2): No such file or directory")
    assert "无法连接" in friendly_mount_error("mount error(112): Host is down")
    assert "挂载 NAS 失败" in friendly_mount_error("something unexpected")


def test_inbox_mode_controls_whether_nas_is_required(tmp_path):
    settings = _settings(tmp_path)
    mounter = NasMounter(settings, cred_dir=tmp_path)

    settings.inbox_mode = "auto"
    assert settings.nas_required is True
    assert mounter.required is True

    settings.inbox_mode = "local"
    assert settings.nas_required is False
    assert mounter.required is False

    settings.inbox_mode = "nas"
    settings.nas_unc = ""
    assert settings.nas_required is True
    assert mounter.required is True

    with pytest.raises(ValueError):
        Settings(
            data_dir=tmp_path,
            inbox_dir=tmp_path,
            model_dir=tmp_path,
            llm_api_key="test-key",
            inbox_mode="bogus",
        )


def test_remembered_credentials_are_encrypted_at_rest(tmp_path):
    settings = _settings(tmp_path)
    settings.nas_cred_key = "master-passphrase-123456"
    mounter = NasMounter(settings, cred_dir=tmp_path / "shm")
    assert mounter.remember_supported is True
    assert mounter.remembered is False

    assert mounter.save_credentials("alice", "p@ss 汉 字", "WORKGROUP", "2.1") is True
    cred_file = settings.data_dir / "nas_credentials.enc"
    assert cred_file.is_file()
    raw = cred_file.read_text(encoding="utf-8")
    assert "p@ss" not in raw and "alice" not in raw and "WORKGROUP" not in raw
    if os.name == "posix":
        assert stat.S_IMODE(cred_file.stat().st_mode) == 0o600
    # An explicit NAS_CRED_KEY means no generated key file is created.
    assert not (settings.data_dir / "nas_cred_key").exists()
    assert mounter.remembered is True
    assert mounter.load_credentials() == {
        "username": "alice",
        "password": "p@ss 汉 字",
        "domain": "WORKGROUP",
        "vers": "2.1",
    }

    # A different master key cannot decrypt the stored blob.
    other = NasMounter(
        settings.model_copy(update={"nas_cred_key": "different-master-key"}),
        cred_dir=tmp_path / "shm",
    )
    with pytest.raises(NasCredentialError):
        other.load_credentials()

    # Tampering with the stored token is detected.
    document = json.loads(raw)
    document["tag"] = ("A" if document["tag"][0] != "A" else "B") + document["tag"][1:]
    cred_file.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(NasCredentialError):
        mounter.load_credentials()

    assert mounter.clear_credentials() is True
    assert mounter.remembered is False
    assert not cred_file.exists()


def test_generated_key_file_supports_auto_mount(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    settings.ensure_dirs()
    mounter = NasMounter(settings, cred_dir=tmp_path / "shm")
    assert mounter.save_credentials("alice", "good", "", "3.0") is True
    key_file = settings.data_dir / "nas_cred_key"
    assert key_file.is_file()
    if os.name == "posix":
        assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
    # A fresh mounter (simulating a container restart) can decrypt the blob.
    reloaded = NasMounter(settings, cred_dir=tmp_path / "shm")
    assert reloaded.load_credentials()["password"] == "good"

    calls = []

    def fake_mount(username, password, domain="", vers=None):
        calls.append((username, password, domain, vers))

    monkeypatch.setattr(mounter, "mount", fake_mount)
    ok, error = mounter.auto_mount()
    assert ok is True and error is None
    assert calls == [("alice", "good", "", "3.0")]
    assert mounter.auto_mounting is False
    assert mounter.auto_mount_error == ""

    def failing_mount(username, password, domain="", vers=None):
        raise NasError("用户名或密码错误，或该账号没有访问该共享的权限。")

    monkeypatch.setattr(mounter, "mount", failing_mount)
    ok, error = mounter.auto_mount()
    assert ok is False
    assert error and "用户名或密码错误" in error
    assert "good" not in error
    assert "good" not in mounter.auto_mount_error
    assert mounter.auto_mounting is False

    # Clearing also removes the generated key file when no env key is configured.
    assert mounter.clear_credentials() is True
    assert not key_file.exists()


def test_saved_credentials_are_bound_to_current_share(tmp_path):
    settings = _settings(tmp_path)
    settings.nas_cred_key = "master-passphrase-123456"
    mounter = NasMounter(settings, cred_dir=tmp_path / "shm")
    assert mounter.save_credentials("alice", "good") is True
    changed = NasMounter(
        settings.model_copy(update={"nas_unc": "//192.168.1.10/other-share/videos"}),
        cred_dir=tmp_path / "shm",
    )
    with pytest.raises(NasCredentialError):
        changed.load_credentials()
    ok, error = changed.auto_mount()
    assert ok is False
    assert error and "共享路径已变更" in error


def test_host_override_updates_unc_and_persists(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    settings.ensure_dirs()
    mounter = NasMounter(settings, cred_dir=tmp_path / "shm")
    assert mounter.host == "192.168.1.10"
    assert mounter.unc == "//192.168.1.10/share/--NOT YET"

    assert mounter.set_host("192.168.1.99") == "192.168.1.99"
    assert mounter.unc == "//192.168.1.99/share/--NOT YET"
    assert mounter.share_root == "//192.168.1.99/share"
    assert (settings.data_dir / "nas_host.txt").read_text(encoding="utf-8").strip() == "192.168.1.99"

    reloaded = NasMounter(settings, cred_dir=tmp_path / "shm")
    assert reloaded.host == "192.168.1.99"
    assert reloaded.unc == "//192.168.1.99/share/--NOT YET"

    # An explicit hostname with dots/hyphens is accepted; resetting to the
    # NAS_UNC host removes the override file and falls back to .env.
    reloaded.set_host("my-nas.local")
    assert reloaded.unc == "//my-nas.local/share/--NOT YET"
    reloaded.set_host("192.168.1.10")
    assert not (settings.data_dir / "nas_host.txt").exists()
    assert reloaded.unc == "//192.168.1.10/share/--NOT YET"

    for bad in ("", "   ", "192.168.1.10/share", "http://nas", "nas name", "-bad"):
        with pytest.raises(NasError):
            mounter.set_host(bad)


def test_host_override_keeps_selected_subpath_and_mounts_new_host(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    settings.ensure_dirs()
    mounter = NasMounter(settings, cred_dir=tmp_path / "shm")
    state = {"mounted": True}
    target = settings.inbox_dir / "videos"
    target.mkdir(parents=True)
    monkeypatch.setattr(nas, "is_cifs_mounted", lambda path: state["mounted"])
    assert mounter.select_subpath("videos") == "videos"

    mounted_cmd = {}

    umounted = []

    def fake_run(cmd, **kwargs):
        if cmd[0] == "umount":
            umounted.append(cmd[1:])
            state["mounted"] = False
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        mounted_cmd["unc"] = cmd[3]
        mounted_cmd["target"] = cmd[4]
        state["mounted"] = True
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(nas.subprocess, "run", fake_run)
    assert mounter.set_host("10.0.0.8") == "10.0.0.8"
    assert state["mounted"] is False  # old connection detached before switching
    assert umounted == [[str(settings.inbox_dir)]]
    mounter.mount("alice", "pw")
    assert mounted_cmd == {"unc": "//10.0.0.8/share", "target": str(settings.inbox_dir)}
    reloaded = NasMounter(settings, cred_dir=tmp_path / "shm")
    assert reloaded.selected_subpath == "videos"
    assert json.loads((settings.data_dir / "nas_state.json").read_text(encoding="utf-8")) == {
        "share": "//10.0.0.8/share",
        "subpath": "videos",
    }


def test_saved_credentials_must_match_new_host(tmp_path):
    settings = _settings(tmp_path)
    settings.nas_cred_key = "master-passphrase-123456"
    mounter = NasMounter(settings, cred_dir=tmp_path / "shm")
    assert mounter.save_credentials("alice", "good") is True
    mounter.set_host("10.0.0.8")
    with pytest.raises(NasCredentialError):
        mounter.load_credentials()
    assert mounter.save_credentials("alice", "good") is True
    assert mounter.load_credentials()["username"] == "alice"
