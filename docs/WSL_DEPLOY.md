# WSL2 原生 Docker Engine 部署说明

> **部署建议（重要）**：Windows + WSL2 环境请**优先在 WSL2 发行版内安装原生 Docker Engine**（见 [快速安装](#快速安装wsl2-内安装-docker-engine)），不要使用 Docker Desktop。
> 本次实测 Docker Desktop（WSL2 后端）会把容器进出网络限在 **15–20 MB/s**（宿主直连 NAS 约 100 MB/s），
> 而 WSL2 内原生 Docker Engine 可达 **~99 MB/s**；详见下方[问题记录](#问题记录docker-desktop-导致容器访问-nas-仅-1520-mbs)。

本机运行方式已从 Docker Desktop（WSL2 后端）迁移为 **WSL2 Ubuntu 发行版内直接运行 Docker Engine**，
以绕开 Docker Desktop 用户态网络代理（实测容器访问 NAS 仅 15–20 MB/s，原生 WSL 可达 ~100 MB/s）。

## 问题记录：Docker Desktop 导致容器访问 NAS 仅 15–20 MB/s

**记录时间**：2026-12-20　**环境**：Windows 10 22H2（19045）+ WSL2（内核 6.18）+ 极空间 NAS（192.168.0.114，SMB/NFS）

### 现象
- 宿主机直接访问 NAS：约 **100 MB/s**。
- Docker Desktop（WSL2 后端）容器内挂载 NAS（CIFS）：**15–21 MB/s**；传输时任务极慢，替换模式每个任务要读源 + 写回 + SHA-256 回读（约 6–12 GB），耗时被放大数倍。
- 曾临时设 `REPLACE_VERIFY_SHA256=false` 加速，已恢复为 `true`；**不应通过关闭校验掩盖网络瓶颈**。

### 根因定位（实测证据）
- Docker Desktop 容器网络路径：`容器 eth0 → 192.168.65.3（docker-desktop 发行版）→ 192.168.65.1（Docker Desktop 用户态网络，com.docker.backend 转发）→ Windows 物理网卡 → NAS`。所有进出容器的字节都要经过 `com.docker.backend` 逐字节转发。
- 传输 15 MB/s 时 `com.docker.backend.exe` 持续占用约 **1.7–1.8 个 CPU 核**（空闲 0 核），`vmmem` 约 2.9 核。
- 以下方案均已实测排除，无法提速：
  - `--network host`：约 16.8 MB/s，`com.docker.backend` 仍占 1.67 核；
  - SMB 3.1.1 + multichannel / 调大 rsize、wsize：约 20 MB/s；
  - 容器内 3 个独立 CIFS 挂载（`nosharesock`，各自独立 TCP 连接）并行读：合计仍约 20.5 MB/s，不随连接数扩容；
  - 容器内 NFSv3（该 NAS 的 NFS 仅支持 v3）：16.8–18.3 MB/s，同样受 `com.docker.backend` 限制；
  - 关闭 `vEthernet (WSL)` 网卡 offload、检查 Defender 等均无效；Win10 19045 不支持 `networkingMode=mirrored`。
- **结论**：瓶颈不在 NAS、不在 SMB/NFS 协议，也不在 WSL2 内核，而在 Docker Desktop 的用户态网络代理。因此只要仍用 Docker Desktop 的 Engine，换 NFS/换挂载参数/开 host 网络都解决不了。

### 有效解决方案（已实施）
- 在 WSL2 的 Ubuntu 26.04 发行版内直接安装 **Docker Engine + Docker Compose + NVIDIA Container Toolkit**，绕开 Docker Desktop 的 `com.docker.backend`。
- 实测吞吐：Ubuntu 宿主读 NAS **105–106 MB/s**；WSL 内 Docker 容器读 NAS **99.2 MB/s**；RTX 3070 通过 `nvidia` runtime 正常直通（`ctranslate2.get_cuda_device_count()=1`）。
- `REPLACE_VERIFY_SHA256=true` 保持开启，用带宽提升解决耗时，而非省掉校验。

### 本次踩坑记录
1. **升级 WSL**：原 WSL 2.3.26 无法启动 Ubuntu 26.04，报 `couldn't find any users in NSS database`（`0xd000000d`，`failed to read passwd database`）。执行 `wsl --update` 升到 3.0.5；若报 1603（`WSLService could not be stopped`），先退出/停止 Docker Desktop，结束卡住的 `wsl.exe` / 挂起的 `wslservice.exe` 后重试。
2. **镜像与 apt 源**：`docker.1ms.run` 有 576 MB 层卡在 0B 不动，改用 `docker.m.daocloud.io/nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04`；apt 阿里云在容器内约 17 MB/s 很慢，改用 `mirrors.cloud.tencent.com`（约 67 MB/s）。
3. **运行目录放在 Linux 文件系统**：项目、`data`（约 14 GB，含 `jobs.sqlite3`/输出/加密 NAS 凭据）、`models`（约 5 GB）放到 `/home/yyx11/subtitledock`（ext4），不要放在 `/mnt/d/...`（9P 跨系统文件访问慢）。
4. **WSL 空闲自动停机**：无会话时 WSL2 会自动停止，容器和网页随之中断（`127.0.0.1:18000` 不可访问）。已注册登录触发的计划任务 `SubtitleDock WSL Keepalive` 保持 VM 常驻；Ubuntu 内 `docker` 服务已 enable，compose 中容器 `restart: unless-stopped`。
5. **不要同时运行两套栈**：迁移期间避免 Docker Desktop 旧容器与 WSL 新容器同时占用 18000 端口；迁移完成后已卸载并清理 Docker Desktop（见文末“注意”）。

### 排查清单（后续遇到慢速可先看）
- 先对比宿主与容器读 NAS 速度（`dd iflag=direct`）：宿主 ~100 MB/s、容器内 <30 MB/s，且传输时 `com.docker.backend` 占用 CPU → 属于 Docker Desktop 转发瓶颈，应改用 WSL 内原生 Docker Engine。
- 若 WSL 内原生 Docker 仍慢，再检查物理链路占用（千兆约 125 MB/s 上限；当前有成品写回 NAS 时并行测读会互相分摊带宽）、网卡协商速率与 NAS 负载；不要关闭 `REPLACE_VERIFY_SHA256`。
- 原生 Docker 下默认挂载/构建参数即可跑满千兆，无需额外吞吐调优；重点是把大文件路径放在 WSL2 原生 Docker 而不是 Docker Desktop。

## 快速安装：WSL2 内安装 Docker Engine
1. 在 Windows PowerShell 确认 WSL 版本：`wsl --version`（需 ≥ 3.0，否则 `wsl --update`）。
2. 安装发行版并创建用户：`wsl --install -d Ubuntu`，完成后 `wsl --set-default Ubuntu`。
3. 在发行版内安装 Docker Engine 与 Compose 插件（例如 Ubuntu：`sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2`，或按 Docker 官方 WSL2 安装步骤），确保 `systemctl enable --now docker`。
4. 安装 NVIDIA Container Toolkit 并接入 runtime：`nvidia-container-toolkit` + `nvidia-ctk runtime configure --runtime=docker`，重启 `docker`；容器 compose 需配置 `deploy.resources.reservations.devices`（或 `gpus: all`）才能使用 GPU。
5. 把项目放到 WSL 的 Linux 文件系统（如 `/home/<user>/subtitledock`），执行 `docker compose up -d --build`。
6. 若希望关机/空闲后仍可用，配置 WSL 常驻（本机使用计划任务，见下）并确认 `http://127.0.0.1:18000` 可访问。

## 环境
- Windows 10 22H2（19045.6466），WSL 3.0.5（内核 6.18.58.1-microsoft-standard-WSL2）
- 发行版：Ubuntu 26.04.1 LTS，用户 `yyx11`，默认发行版已设为 Ubuntu
- 容器引擎：Ubuntu 内 Docker Engine 29.1.3 + Docker Compose 2.40.3（systemd 启动，开机自启）
- GPU：NVIDIA Container Toolkit 1.20.3 + Docker `nvidia` runtime（RTX 3070，容器内可见 `/dev/dxg`）
- 运行目录（Linux ext4，含 data/models）：`/home/yyx11/subtitledock`
  - Windows 侧访问：`\\wsl.localhost\Ubuntu\home\yyx11\subtitledock`
  - 原 Windows 目录 `D:\Users\yyx11\Documents\deepseek-harness\default-workspace` 保留为备份/参考

## 自启动
- 计划任务 **SubtitleDock WSL Keepalive**（登录时触发，最高权限，隐藏运行）：
  `conhost.exe --headless "C:\Program Files\WSL\wsl.exe" -d Ubuntu -u root -- sleep infinity`
  作用：保持 WSL2 虚拟机常驻（否则无会话后 WSL 会自动停止，容器随之停止）。
- Ubuntu 内 `docker` systemd 服务已 enable；compose 中 `restart: unless-stopped`，随 Docker 自动拉起。
- 网页访问：<http://127.0.0.1:18000>（WSL localhost 转发到 Windows）。

## 常用命令（在 Windows PowerShell 中）
```powershell
# 查看状态
wsl -d Ubuntu -u root -- docker ps
wsl -d Ubuntu -u root -- docker logs -f --tail 100 subtitledock-app-1

# 重新构建并启动（代码/依赖变更后）
wsl -d Ubuntu -u root -- bash -lc "cd /home/yyx11/subtitledock && docker compose up -d --build"

# 停止 / 启动
wsl -d Ubuntu -u root -- bash -lc "cd /home/yyx11/subtitledock && docker compose down"
wsl -d Ubuntu -u root -- bash -lc "cd /home/yyx11/subtitledock && docker compose up -d"

# GPU 可用性
wsl -d Ubuntu -u root -- docker exec subtitledock-app-1 python -c "import ctranslate2; print(ctranslate2.get_cuda_device_count())"
```

## 镜像源配置（.env，国内网络）
- `BASE_IMAGE=docker.m.daocloud.io/nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04`
  （`docker.1ms.run` 有层会卡在 0B；daocloud 可完整拉取）
- `APT_MIRROR=mirrors.cloud.tencent.com`（阿里云在容器内很慢；腾讯云 ~67MB/s）
- `PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple`
- `HF_ENDPOINT=https://hf-mirror.com`

## 注意
- **Docker Desktop 已卸载并清理**（2026-12-20）：`docker-desktop` WSL 发行版已注销，`%LOCALAPPDATA%\Docker`、`%APPDATA%\Docker`、`C:\Program Files\Docker`、`C:\ProgramData\DockerDesktop`、`~/.docker`、启动项/开始菜单快捷方式/服务 `com.docker.service` 均已删除。Windows 侧不再有 `docker` 命令，请统一用 `wsl -d Ubuntu -u root -- docker ...`（见上方命令）。
- NAS 挂载仍为容器内 CIFS（`//192.168.0.114/sata11-185XXXX5744`），加密记住的凭据随 data 目录迁移后自动挂载成功。
- `REPLACE_VERIFY_SHA256=true` 保持开启，未以关闭校验换速度。
- 极空间上的 NFS 服务可选保留，目前部署未使用。
