"""On-demand SMB/CIFS mount of the NAS inbox.

The NAS username and password are submitted from the login page. By default
they are written to a temporary file on tmpfs (``/dev/shm``) only for the
duration of the ``mount`` call and removed immediately afterwards.

Optionally (explicit checkbox on the login page) the credentials may be saved
encrypted at rest under the data directory so the container can auto-mount on
the next start. The encrypted blob never appears in the database, environment,
logs or the NAS credentials temp file.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import subprocess
import tempfile
import threading
from pathlib import Path

from .config import Settings
from .errors import SubtitleDockError
from .nas_credentials import NasCredentialError, decrypt_bytes, encrypt_bytes

logger = logging.getLogger(__name__)

_UNC_RE = re.compile(r"^//[^/\s]+/[^/]+(?:/[^/]*)*$")
_SMB_VERS_RE = re.compile(r"^\d+(?:\.\d+)*$")
_HOST_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,251}[A-Za-z0-9])?$")
_CONTROL_CHARS = ("\n", "\r", "\x00")


def split_unc(unc: str) -> tuple[str, str]:
    """Split a UNC path into ``(share_root, relative_subpath)``.

    The SMB share root (``//server/share``) can be mounted once and browsed
    in the web UI; the relative path selects the inbox subfolder inside it.
    """
    parts = [part for part in (unc or "").strip().replace("\\", "/").split("/") if part]
    if len(parts) < 2:
        return "", ""
    return "//" + "/".join(parts[:2]), "/".join(parts[2:])


def normalize_subpath(raw: str) -> str:
    """Validate and normalize a folder path relative to the mounted share root."""
    text = (raw or "").strip().replace("\\", "/").strip("/")
    if not text:
        return ""
    if len(text) > 1024 or any(char in text for char in _CONTROL_CHARS):
        raise NasError("文件夹路径无效。")
    parts = text.split("/")
    if len(parts) > 32 or any(part in {"", ".", ".."} for part in parts):
        raise NasError("文件夹路径无效。")
    return "/".join(parts)


class NasError(SubtitleDockError):
    """User-facing NAS mount failure (never contains the submitted password)."""


def is_cifs_mounted(mountpoint: str | Path) -> bool:
    """Return True when ``mountpoint`` is a cifs mount in this namespace."""
    target = str(mountpoint)
    try:
        content = Path("/proc/mounts").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    for line in content.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] == target and parts[2] == "cifs":
            return True
    return False


def _validate_field(label: str, value: str, *, max_len: int, allow_empty: bool = False) -> str:
    if not value and not allow_empty:
        raise NasError(f"请输入{label}。")
    if len(value) > max_len or any(char in value for char in _CONTROL_CHARS):
        raise NasError(f"{label}格式无效。")
    return value


def friendly_mount_error(stderr: str) -> str:
    """Translate mount.cifs stderr into a short, safe Chinese message."""
    text = " ".join((stderr or "").split())
    lowered = text.lower()
    if "mount error(13)" in lowered or "permission denied" in lowered:
        return "用户名或密码错误，或该账号没有访问该共享的权限。"
    if "mount error(112)" in lowered or "host is down" in lowered:
        return "无法连接 NAS 主机，请确认 NAS 已开机且地址正确。"
    if "mount error(2)" in lowered or "no such file or directory" in lowered:
        return "共享路径不存在，请检查 NAS_UNC 配置。"
    if "mount error(22)" in lowered or "invalid argument" in lowered:
        return "挂载参数被拒绝，请尝试调整 SMB 版本（如 2.1 / 3.0 / 3.1.1）。"
    if "mount error(115)" in lowered or "timed out" in lowered:
        return "连接 NAS 超时，请检查网络或尝试其他 SMB 版本。"
    if "mount error(95)" in lowered or "operation not supported" in lowered:
        return "NAS 不支持所选 SMB 版本，请尝试 2.1 或 3.0。"
    detail = text[:300]
    return f"挂载 NAS 失败：{detail}" if detail else "挂载 NAS 失败，请检查配置后重试。"


def _write_private_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp-{secrets.token_hex(6)}")
    try:
        fd = os.open(str(temp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, text.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(temp, path)
    except OSError:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class NasMounter:
    """Mount the configured SMB share at the inbox directory on demand."""

    def __init__(
        self,
        settings: Settings,
        cred_dir: Path | None = None,
        state_path: Path | None = None,
    ):
        self.settings = settings
        self._mountpoint = Path(settings.inbox_dir)
        if cred_dir is not None:
            self._cred_dir = Path(cred_dir)
        else:
            # /dev/shm is tmpfs: credentials never touch disk. Fall back to the
            # temp directory on hosts without /dev/shm (development/tests only).
            shm = Path("/dev/shm")
            self._cred_dir = shm if shm.is_dir() and os.access(shm, os.W_OK) else Path(tempfile.gettempdir())
        self._state_path = (
            Path(state_path) if state_path is not None else settings.data_dir / "nas_state.json"
        )
        self._host_path = self._state_path.with_name("nas_host.txt")
        self._host_override = self._load_host_override()
        self._lock = threading.Lock()
        self._subpath = self._load_selected_subpath()
        self._cred_path = self._state_path.with_name("nas_credentials.enc")
        self._cred_key_path = self._state_path.with_name("nas_cred_key")
        self._auto_lock = threading.Lock()
        self._auto_attempting = False
        self._auto_error: str | None = None

    @property
    def required(self) -> bool:
        return self.settings.nas_required

    @property
    def default_host(self) -> str:
        parts = [p for p in self.settings.nas_unc.strip().replace("\\", "/").split("/") if p]
        return parts[0] if len(parts) >= 2 else ""

    @property
    def host(self) -> str:
        """Effective NAS host: the runtime override (if set) or NAS_UNC's host."""
        return self._host_override or self.default_host

    @property
    def unc(self) -> str:
        raw = self.settings.nas_unc.strip()
        if not raw or not self._host_override:
            return raw
        parts = [p for p in raw.replace("\\", "/").split("/") if p]
        if len(parts) < 2 or parts[0] == self._host_override:
            return raw
        parts[0] = self._host_override
        return "//" + "/".join(parts)

    @property
    def share_root(self) -> str:
        return split_unc(self.unc)[0]

    @property
    def default_subpath(self) -> str:
        raw = split_unc(self.unc)[1]
        try:
            return normalize_subpath(raw)
        except NasError:
            return ""

    @property
    def selected_subpath(self) -> str:
        return self._subpath

    @property
    def vers(self) -> str:
        return (self.settings.nas_vers or "3.0").strip()

    @property
    def remember_supported(self) -> bool:
        return bool(self.required)

    @property
    def remembered(self) -> bool:
        return bool(self.required and self._cred_path.is_file())

    @property
    def auto_mounting(self) -> bool:
        with self._auto_lock:
            return self._auto_attempting

    @property
    def auto_mount_error(self) -> str:
        with self._auto_lock:
            return self._auto_error or ""

    def has_saved_credentials(self) -> bool:
        return self.remembered

    def _master_key(self, *, create: bool) -> str:
        configured = (self.settings.nas_cred_key or "").strip()
        if configured:
            return configured
        path = self._cred_key_path
        if path.is_file():
            try:
                existing = path.read_text(encoding="utf-8").strip()
            except OSError as exc:
                raise NasCredentialError("无法读取 NAS 凭据密钥文件") from exc
            if existing:
                return existing
            if not create:
                raise NasCredentialError("NAS 凭据密钥文件为空")
        if not create:
            raise NasCredentialError("找不到 NAS 凭据密钥（请在 .env 设置 NAS_CRED_KEY）")
        key = secrets.token_urlsafe(32)
        try:
            _write_private_text(path, key + "\n")
        except OSError as exc:
            raise NasCredentialError("无法写入 NAS 凭据密钥文件") from exc
        return key

    def save_credentials(
        self,
        username: str,
        password: str,
        domain: str = "",
        vers: str | None = None,
    ) -> bool:
        """Encrypt and persist credentials for auto-mount on the next start."""
        if not self.required:
            return False
        payload = json.dumps(
            {
                "unc": self.unc,
                "username": username,
                "password": password,
                "domain": domain or "",
                "vers": (vers or self.vers).strip(),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        try:
            key = self._master_key(create=True)
            token = encrypt_bytes(key, payload)
            _write_private_text(self._cred_path, token + "\n")
        except (NasCredentialError, OSError) as exc:
            logger.warning("cannot save encrypted NAS credentials: %s", exc)
            return False
        with self._auto_lock:
            self._auto_error = None
        return True

    def load_credentials(self) -> dict[str, str]:
        if not self.required:
            raise NasCredentialError("未启用 NAS 模式")
        if not self._cred_path.is_file():
            raise NasCredentialError("没有已保存的 NAS 凭据")
        try:
            token = self._cred_path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise NasCredentialError("无法读取已保存的 NAS 凭据") from exc
        key = self._master_key(create=False)
        try:
            raw = decrypt_bytes(key, token)
        except NasCredentialError as exc:
            raise NasCredentialError(
                f"无法解密已保存的 NAS 凭据：{exc}（NAS_CRED_KEY 可能已更改）"
            ) from exc
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise NasCredentialError("已保存的 NAS 凭据格式无效") from exc
        if not isinstance(data, dict):
            raise NasCredentialError("已保存的 NAS 凭据格式无效")
        username = data.get("username")
        password = data.get("password")
        domain = data.get("domain") or ""
        vers = data.get("vers") or self.vers
        if (
            not isinstance(username, str)
            or not username
            or not isinstance(password, str)
            or not password
            or not isinstance(domain, str)
            or not isinstance(vers, str)
        ):
            raise NasCredentialError("已保存的 NAS 凭据格式无效")
        if data.get("unc") != self.unc:
            raise NasCredentialError("NAS 共享路径已变更，需要重新登录")
        return {
            "username": username,
            "password": password,
            "domain": domain,
            "vers": vers,
        }

    def clear_credentials(self) -> bool:
        cleared = False
        try:
            if self._cred_path.exists():
                self._cred_path.unlink()
                cleared = True
            if (
                not (self.settings.nas_cred_key or "").strip()
                and self._cred_key_path.exists()
            ):
                self._cred_key_path.unlink()
        except OSError as exc:
            logger.warning("cannot delete saved NAS credentials: %s", exc)
            raise NasError("无法删除已保存的 NAS 凭据，请检查数据目录权限。") from exc
        with self._auto_lock:
            self._auto_error = None
        return cleared

    def auto_mount(self) -> tuple[bool, str | None]:
        """Try mounting with saved encrypted credentials (call in a thread)."""
        if not self.remembered:
            return False, None
        with self._auto_lock:
            self._auto_attempting = True
            self._auto_error = None
        error: str | None = None
        ok = False
        try:
            creds = self.load_credentials()
            self.mount(
                creds["username"],
                creds["password"],
                creds.get("domain", ""),
                creds.get("vers"),
            )
            ok = True
        except (NasCredentialError, NasError) as exc:
            error = str(exc)
            logger.warning("NAS auto-mount failed: %s", error)
        except Exception as exc:  # noqa: BLE001 - background thread must not die noisily
            error = "自动挂载 NAS 失败，请重新登录"
            logger.error("unexpected NAS auto-mount error: %s", type(exc).__name__)
        finally:
            with self._auto_lock:
                self._auto_attempting = False
                self._auto_error = error
        return ok, error

    def _load_host_override(self) -> str:
        try:
            text = self._host_path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""
        if text and _HOST_RE.match(text):
            return text
        return ""

    def _rebase_state_share(self) -> None:
        """Keep the selected subfolder when the NAS host/address changes."""
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict) or not isinstance(data.get("subpath"), str):
            return
        try:
            subpath = normalize_subpath(data["subpath"])
        except NasError:
            return
        temp = self._state_path.with_suffix(f".tmp-{secrets.token_hex(4)}")
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            temp.write_text(
                json.dumps({"share": self.share_root, "subpath": subpath}, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(temp, self._state_path)
        except OSError as exc:
            logger.warning("cannot rebase NAS state share: %s", exc)

    def set_host(self, host: str) -> str:
        """Persist an alternate NAS IP/hostname, replacing the host part of NAS_UNC."""
        if not self.required:
            raise NasError("未配置 NAS_UNC，无需设置 NAS 地址。")
        text = (host or "").strip()
        if not text:
            raise NasError("请输入 NAS 地址（IP 或主机名）。")
        if len(text) > 253 or not _HOST_RE.match(text):
            raise NasError("NAS 地址格式无效，请填写 IP 或主机名，例如 192.168.1.10。")
        with self._lock:
            old_override = self._host_override
            old_unc = self.unc
            new_override = "" if text == self.default_host else text
            self._host_override = new_override
            new_unc = self.unc
            if not _UNC_RE.match(new_unc):
                self._host_override = old_override
                raise NasError("NAS_UNC 格式无效，应类似 //192.168.1.10/共享名/目录。")
            if new_unc != old_unc and self.mounted() and not self.unmount():
                self._host_override = old_override
                raise NasError("无法断开旧的 NAS 连接，请重启服务后重试。")
            try:
                if new_override:
                    _write_private_text(self._host_path, new_override + "\n")
                else:
                    self._host_path.unlink(missing_ok=True)
            except OSError as exc:
                self._host_override = old_override
                raise NasError("无法保存 NAS 地址，请检查数据目录权限。") from exc
            if new_unc != old_unc:
                self._rebase_state_share()
                logger.info("NAS host set to %s (mounted path %s)", text, new_unc)
            return self.host

    def unmount(self) -> bool:
        """Detach the current CIFS mount so the share can be remounted elsewhere."""
        if not self.mounted():
            return True
        for cmd in (["umount", str(self._mountpoint)], ["umount", "-l", str(self._mountpoint)]):
            try:
                subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                continue
            if not self.mounted():
                return True
        logger.warning("cannot unmount NAS at %s", self._mountpoint)
        return not self.mounted()

    def _load_selected_subpath(self) -> str:
        """Load the persisted inbox subfolder (never credentials)."""
        if not self.required:
            return ""
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return self.default_subpath
        if not isinstance(data, dict) or data.get("share") != self.share_root:
            return self.default_subpath
        try:
            return normalize_subpath(str(data.get("subpath", "")))
        except NasError:
            return self.default_subpath

    def _save_selected_subpath(self) -> None:
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            temp = self._state_path.with_suffix(f".tmp-{secrets.token_hex(4)}")
            temp.write_text(
                json.dumps(
                    {"share": self.share_root, "subpath": self._subpath},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            os.replace(temp, self._state_path)
        except OSError as exc:
            logger.warning("cannot save NAS inbox selection: %s", exc)

    def inbox_path(self) -> Path:
        """Directory scanned as the inbox (selected NAS subfolder or local inbox)."""
        if not self.required:
            return self._mountpoint
        relative = self._subpath
        if not relative:
            return self._mountpoint
        return self._mountpoint.joinpath(*relative.split("/"))

    def mounted(self) -> bool:
        if not self.required:
            return False
        return is_cifs_mounted(self._mountpoint)

    def select_subpath(self, raw: str) -> str:
        """Select (and persist) a folder inside the mounted share as the inbox."""
        if not self.required:
            raise NasError("未配置 NAS_UNC，无需选择文件夹。")
        normalized = normalize_subpath(raw)
        with self._lock:
            if not self.mounted():
                raise NasError("NAS 尚未挂载，请先登录 NAS。")
            target = self._mountpoint.joinpath(*normalized.split("/")) if normalized else self._mountpoint
            if target.is_symlink() or not target.is_dir():
                raise NasError("所选文件夹不存在或不是目录。")
            try:
                resolved = target.resolve()
                resolved.relative_to(self._mountpoint.resolve())
            except (OSError, ValueError) as exc:
                raise NasError("文件夹路径无效。") from exc
            self._subpath = normalized
            self._save_selected_subpath()
        return normalized

    def mount(
        self,
        username: str,
        password: str,
        domain: str = "",
        vers: str | None = None,
    ) -> None:
        if not self.required:
            raise NasError("未配置 NAS_UNC，无需挂载。")
        unc = self.share_root
        if not _UNC_RE.match(self.unc) or any(char in self.unc for char in _CONTROL_CHARS):
            raise NasError("NAS_UNC 格式无效，应类似 //192.168.1.10/共享名/目录。")
        username = _validate_field("用户名", (username or "").strip(), max_len=256)
        # Passwords may legitimately contain spaces; never strip or log them.
        password = _validate_field("密码", password or "", max_len=512)
        domain = _validate_field("域", (domain or "").strip(), max_len=256, allow_empty=True)
        smb_vers = (vers or self.vers or "3.0").strip()
        if not _SMB_VERS_RE.match(smb_vers) or len(smb_vers) > 16:
            raise NasError("SMB 版本格式无效，例如 3.0 或 2.1。")

        with self._lock:
            if self.mounted():
                return
            try:
                self._mountpoint.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise NasError(f"无法创建挂载目录：{exc}") from exc
            cred_path = self._write_credentials(username, password, domain)
            try:
                options = (
                    f"credentials={cred_path},vers={smb_vers},iocharset=utf8,"
                    "uid=0,gid=0,file_mode=0777,dir_mode=0777,"
                    # Force a fresh TCP connection instead of reusing a shared
                    # socket. After a NAS dropout the kernel can cache a dead
                    # socket and reuse it for remounts, which fails with
                    # "Server abruptly closed the connection" (EPIPE/-112)
                    # even though the host is reachable. nosharesock avoids it.
                    "nosharesock"
                )
                completed = subprocess.run(
                    ["mount", "-t", "cifs", unc, str(self._mountpoint), "-o", options],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=45,
                )
            except subprocess.TimeoutExpired as exc:
                raise NasError("挂载 NAS 超时，请检查网络或尝试其他 SMB 版本。") from exc
            except FileNotFoundError as exc:
                raise NasError("容器内缺少 mount/cifs-utils，无法挂载 NAS。") from exc
            except OSError as exc:
                raise NasError(f"执行挂载命令失败：{exc}") from exc
            finally:
                try:
                    cred_path.unlink(missing_ok=True)
                except OSError:
                    logger.warning("cannot remove temporary NAS credentials file")
            if completed.returncode != 0:
                message = friendly_mount_error(completed.stderr)
                logger.warning("NAS mount failed (vers=%s): %s", smb_vers, message)
                raise NasError(message)
            if not self.mounted():
                raise NasError("挂载命令已执行，但未检测到 cifs 挂载。")
            with self._auto_lock:
                self._auto_error = None
            logger.info("NAS mounted at %s (vers=%s)", self._mountpoint, smb_vers)

    def _write_credentials(self, username: str, password: str, domain: str) -> Path:
        self._cred_dir.mkdir(parents=True, exist_ok=True)
        path = self._cred_dir / f".subtitledock-nas-{secrets.token_hex(8)}"
        lines = [f"username={username}", f"password={password}"]
        if domain:
            lines.append(f"domain={domain}")
        payload = ("\n".join(lines) + "\n").encode("utf-8")
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
        return path
