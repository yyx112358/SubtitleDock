# SubtitleDock · 字幕坞

**自托管的批量视频字幕处理服务**：本地 Whisper 语音识别 + OpenAI 兼容 LLM 翻译 + 原文/译文/双语三字幕轨 + 安全内嵌替换原视频。  
面向 NAS / 长期批量任务 / 无人值守场景设计，单容器、无 Redis、无前端构建链。

**English**: SubtitleDock is a self-hosted subtitle pipeline for NAS and batch workloads. It combines faster-whisper ASR, OpenAI-compatible LLM translation, source/translation/bilingual subtitle tracks, resumable jobs, duplicate-aware batch submission, per-job option editing, and a crash-safe "embed and atomically replace original video" mode that falls back to sidecar SRT.

> 当前版本：`0.1.0` · 许可证：[MIT](LICENSE)

---

## 功能亮点

- **10 种语言**：简体中文、English、日本語、한국어、Español、Français、Deutsch、Русский、Português、Italiano；源语言支持自动检测或显式指定。
- **本地语音识别**：faster-whisper（CTranslate2），支持 GPU（CUDA 12 / cuDNN 9）和 CPU；默认勾选的**快速模式**会把保守 VAD 与批量推理（`BatchedInferencePipeline`，默认 `ASR_BATCH_SIZE=4`，多个 ≤30 秒语音块并行解码）结合以提速，关闭快速模式则改为完整音频顺序识别；可按任务覆盖 beam、阈值、词级时间戳等高级识别参数。
- **LLM 翻译**：任意 OpenAI 兼容接口（DeepSeek、OpenAI、Ollama 等）；带术语表与前文上下文；提示词说明输入为 ASR 识别结果（可能有同音字、听错词、人名误识别、缺字/重复），要求结合上下文保守校正明显识别错误、不凭空补内容；全文初译后再逐批复核校对（`LLM_REVIEW_PASS=true`，默认开启，可设为 `false` 省 Token），复核支持断点续跑、失败仅警告并保留初译；严格校验 JSON、失败重试、断点续跑；默认关闭思考模式以节省 Token 和时间。
- **多条字幕轨**：已翻译的视频同时生成原文、译文、双语三条轨道（双语为原文在上、译文在下，每边最多 2 行）；`sidecar` 写三份 SRT，`mp4`/`replace` 内嵌三条软字幕轨（默认译文轨），源语言与目标语言相同时只生成原文一条。遇到 AVI/TS 等不支持软字幕的容器，`replace` 会优先转封装为 MP4 内嵌字幕，而不是在原目录散布三个 SRT。
- **单任务调整选项**：可在网页上单独修改任意任务的参数；排队中直接生效，运行中保存后会中断并从受影响的阶段重启，已提取音频和未受影响的识别/翻译检查点会复用；已完成/失败/已取消任务保存后会重新入队。
- **右下角 CPU / GPU 状态小窗**：实时显示 CPU 占用率、GPU 利用率，以及显存、功率和温度；每 2 秒刷新，页面不可见时暂停，可收起为单行小药丸，也可点“放大”展开为更大的面板并绘制最近约 3 分钟的 CPU / GPU 占用曲线（记住折叠/放大状态）；无 NVIDIA GPU 时自动显示未检测到，不影响页面。
- **失败/取消重试不重复识别**：失败或取消的任务保留已完成的识别转录、ASR 分段检查点与翻译检查点；单任务“重试”/已取消任务“重新开始”或“重试失败”会重新入队优先复用这些缓存，保留已完成进度（从 65% 起）、优先排到队列前并跳过音频提取与语音识别，直接进入翻译；等待语音识别的任务不再占用 worker，因此复用转录的任务可立即执行；仅当源视频变化、参数/模型变化或缓存缺失时才回退重新识别。
- **实时预览**：识别过程中按批翻译草稿并滚动展示原文/译文与时间戳；可逐任务关闭，识别结束后仍会全文正式翻译。
- **三种输出方式**：
  1. `sidecar`：只把 SRT 写到原视频同目录（不复制视频）；
  2. `mp4`：在任务输出目录生成带软字幕的新 MP4；
  3. `replace`：**内嵌字幕并原子替换原视频**；AVI/TS 等不支持的容器先自动转封装为同目录 MP4（优先流复制，必要时重编码）再内嵌替换；转封装/校验失败时回退为外挂 SRT，原视频不受影响。
- **可靠的替换原文件**：本地封装（优先读取本地源副本）→ ffprobe 校验 → 顺序复制到同目录隐藏暂存 → 大小 +（默认）SHA-256 + 流信息校验 → 原子重命名；替换前检查剩余空间，失败/取消会清理暂存。替换后默认回读暂存文件做 SHA-256 校验（`REPLACE_VERIFY_SHA256=true`），请保持开启；慢速共享应排查/修复容器到 NAS 的带宽问题，而不是跳过校验。
- **NAS 登录页挂载 + 文件夹选择**：通过 SMB/CIFS 在容器内挂载共享根目录；登录后在收件箱卡片可逐级浏览并选择要处理的 NAS 文件夹（选择结果保存在本地 `data/nas_state.json`，只含路径），密码默认只在内存中用于当次挂载，不写入数据库、`.env`、Docker 配置、日志或宿主机文件。登录页可选勾选“加密记住密码”：凭据经认证加密保存到数据卷并在下次启动自动后台挂载（可用 `.env` 的 `NAS_CRED_KEY` 提供独立密钥，或使用数据卷内自动生成的密钥）。
- **批量与去重**：递归扫描文件夹提交视频；默认跳过已成功处理且文件/参数未变化的视频，可强制重跑。
- **持久化队列与续跑**：SQLite 保存任务、进度、Token 与输出；容器重启后自动重新入队并从 ASR/翻译检查点继续。
- **并发可控**：GPU 语音识别全局串行（同一时间只有 1 个任务占用 ASR，快速模式下该任务内部可批量并行解码多个语音块；另有最多 1 个下一任务提前准备音频）；提取音频、LLM 翻译、本地封装分别按 `EXTRACT_CONCURRENCY` / `TRANSLATE_CONCURRENCY` / `MUX_CONCURRENCY` 并行，互不阻塞。替换模式的暂存写入/校验在封装名额之外执行，封装完的任务上传时可继续封装下一个任务。
- **轻量 Web 界面**：任务进度、原文/译文滚动（10 秒无滚动自动回底）、浮动字幕预览（复制/下载）、页面内确认弹窗；默认选项（语言、输出方式、模型、快速模式、术语表等）保存在浏览器并带服务端备份，清理本地存储后也能恢复。
- **Windows 辅助脚本**：`scripts/start.cmd`、`batch-and-shutdown.cmd` 等可一键启动与批处理后关机；Linux/macOS 直接使用 Docker Compose。

---

## 架构

```text
浏览器 / HTTP API / CLI
          │
          ▼
FastAPI + 静态前端（无前端构建）
          │  任务写入 SQLite（data/jobs.sqlite3），进入进程内队列
          ▼
JobManager Worker（默认 4 个线程）
          │  阶段单飞锁：extracting / transcribing / translating / muxing
          ▼
探测媒体 → FFmpeg 抽 16k 音频 → faster-whisper 识别 → 字幕切分 → LLM 翻译 → SRT / 封装
          │
          ├── data/work/<job>   临时文件与断点检查点（结束清理）
          ├── data/output/<job> 生成的 SRT / MP4 / transcript JSON
          └── 原视频目录         sidecar SRT 或内嵌替换后的原视频
```

更详细的设计说明见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 环境要求

- **Docker**：**Windows 请优先在 WSL2 发行版内安装原生 Docker Engine + Compose**（如 Ubuntu 内安装 `docker.io` + `docker-compose-v2` 与 `nvidia-container-toolkit`，步骤见 [docs/WSL_DEPLOY.md](docs/WSL_DEPLOY.md)）；Linux/macOS 使用 Docker Engine + Compose。不建议用 Docker Desktop 跑 NAS 大文件任务：实测其实例访问 NAS 仅 15–20 MB/s（Docker Desktop 用户态网络转发瓶颈），WSL2 内原生 Docker Engine 约 99 MB/s；详细记录见 [docs/WSL_DEPLOY.md](docs/WSL_DEPLOY.md#问题记录docker-desktop-导致容器访问-nas-仅-1520-mbs)。
- **GPU（推荐）**：NVIDIA GPU，显存 8GB 起（`large-v3` / `int8_float16`）；需要宿主机 NVIDIA 驱动支持 CUDA 12。
  - 无 GPU 时设置 `ASR_DEVICE=cpu`、`ASR_COMPUTE_TYPE=int8`，可使用较小模型（如 `small`/`medium`）但速度较慢。
- **模型**：首次使用会自动下载 Whisper 权重到 `models/`（`large-v3` 约 3GB）。
- **翻译**：能访问所配置的 OpenAI 兼容接口（如 `https://api.deepseek.com/v1`）。
- **NAS（可选）**：支持 SMB/CIFS 的 NAS；容器内挂载需要 `privileged: true`（`docker-compose.yml` 已配置）。

> Linux 服务器也可以直接运行 `python -m subtitledock.cli`，但需要自行准备 FFmpeg、CUDA/cuDNN 9 与 Python 3.11+ 依赖。

---

## 快速开始（Docker）

### 1. 克隆并配置

```bash
git clone git@github.com:yyx112358/SubtitleDock.git subtitledock
cd subtitledock
cp .env.example .env          # Windows: copy .env.example .env
```

编辑 `.env`，至少填写：

```dotenv
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=你的密钥
LLM_MODEL=deepseek-flash
```

中国大陆网络可按 `.env.example` 注释启用镜像源（Docker 镜像 / apt / PyPI / Hugging Face）。

### 2. 启动

Windows：

```bat
scripts\start.cmd
```

Linux / macOS：

```bash
docker compose up -d --build
```

启动后访问 **http://127.0.0.1:18000**（宿主机端口 18000，映射到容器内的 8000，避开 Windows 动态保留端口范围）。

常用脚本（Windows）：

```bat
scripts\start.cmd                 :: 构建并启动
scripts\logs.cmd                  :: 查看日志
scripts\stop.cmd                  :: 停止
scripts\doctor.cmd                :: 检查 FFmpeg、GPU、依赖
scripts\download-model.cmd        :: 预下载默认 Whisper 模型
```

### 3. 收件箱模式：本机文件夹或 NAS

`.env` 中的 `INBOX_MODE` 控制 `/inbox` 的来源：

| 模式 | 行为 |
|---|---|
| `auto`（默认） | 配置了 `NAS_UNC` 就显示 NAS 登录页；否则直接使用 `INBOX_HOST_PATH` 本机目录 |
| `local` | 始终使用本机 `INBOX_HOST_PATH`，不需要密码 |
| `nas` | 始终要求 NAS 登录并挂载 `NAS_UNC` |

⚠️ 容器不能直接读取 Windows 映射的网络盘（如 `Z:`），会看到空目录；NAS 需要在容器内用 SMB 直接挂载。Windows 上推荐按 [docs/WSL_DEPLOY.md](docs/WSL_DEPLOY.md) 在 WSL2 发行版内运行原生 Docker Engine，避免 Docker Desktop 的网络转发瓶颈。

Windows 启动时可临时覆盖：

```bat
scripts\start.cmd --inbox local
scripts\start.cmd --inbox local --inbox-path D:/Videos
scripts\start.cmd --inbox nas
```

#### NAS 登录页（默认不保存密码，可选加密记住密码）

在 `.env` 中只填写路径和协议版本，**不要写账号密码**：

```dotenv
NAS_UNC=//192.168.1.10/share/videos
NAS_VERS=3.0
```

重新创建容器后，页面先显示 NAS 登录页：

1. 输入 NAS 用户名、密码（可选域和 SMB 版本）；
2. 后端把凭据写入 `/dev/shm` 的 `0600` 临时文件（内存盘，不落盘）；
3. 执行 `mount -t cifs` 把共享根（`//主机/共享名`）挂载到 `/inbox`；
4. 立即删除临时文件；密码只在该请求内存中存在，不进入数据库、日志、环境变量或宿主机文件；
5. 挂载成功后唤醒任务 worker 并进入主界面；收件箱卡片顶部显示当前文件夹，点击“选择文件夹”可逐级浏览共享内目录并切换收件箱（默认使用 `NAS_UNC` 中共享名后的子路径，选择结果保存在 `data/nas_state.json`）；默认容器重启后需要重新登录一次，刷新页面不需要。

**可选：加密记住密码。** 勾选登录页“加密记住密码（下次启动自动挂载）”后，凭据会以 `scrypt` 派生密钥 + 认证加密保存到 `data/nas_credentials.enc`（0600），容器重启时后台自动挂载并解锁任务队列（不阻塞健康检查；失败会留在登录页显示原因）。推荐在 `.env` 设置独立的 `NAS_CRED_KEY`（如用 `openssl rand -base64 32` 生成的随机口令，改完需重建/重启容器）：密钥不进入数据卷；若留空，首次保存会自动生成 `data/nas_cred_key`（0600），此时仅防凭据明文泄露，拥有整个数据卷的人仍可解密。取消勾选并登录、点击登录页“忘记已保存的密码”或删除上述文件即可清除已保存凭据。`NAS_UNC` 变更后不会误用旧凭据。

挂载失败会停留在登录页并显示原因（密码错误、SMB 版本不支持等）。建议在 NAS 上创建仅对该共享有读写权限的专用账号。若 `NAS_UNC` 中的共享名不正确或账号无权访问该共享根，挂载会失败；请确保该账号对 `//主机/共享名` 至少有读取权限。

> 提醒：修改 `.env` 中的 `NAS_UNC` 或 `INBOX_MODE` 后，需要重新运行 `scripts\start.cmd` 或 `docker compose up -d --force-recreate` 才会生效。

### 4. 首次模型下载（可选）

容器首次识别时会自动下载模型；也可以提前执行：

```bat
scripts\download-model.cmd large-v3
```

Linux：

```bash
docker compose run --rm --no-deps app python -m subtitledock.cli download-models large-v3
```

---

## 输出方式与可靠性

### 字幕轨命名（三条）

源语言与目标语言不同（发生翻译）时，任务会生成三份 SRT：

| 轨道 | 产出文件名（`<stem>` 为原视频名） | 内容 |
|---|---|---|
| 原文 | `<stem>.<源语言>.srt` | 仅识别原文 |
| 译文 | `<stem>.<目标语言>.srt` | 仅译文（默认字幕轨） |
| 双语 | `<stem>.<目标语言>.bilingual.srt` | 原文在上、译文在下 |

源语言与目标语言相同时只生成一份 `<stem>.<语言>.srt`。

### `sidecar`：仅字幕 SRT（同目录）

- 在 `data/output/<任务ID>/` 生成三条 SRT 与 transcript JSON；
- 同时把三条 SRT 写入原视频同目录（文件名同上表）；
- 不复制原视频、不生成新视频，最省空间。

### `mp4`：生成新 MP4 + SRT

- 在任务输出目录生成带三条 `mov_text` 软字幕轨的新 MP4（原文/译文/双语，默认译文轨）；
- 默认流复制；原编码不兼容 MP4 时自动回退重编码音频/视频（会有警告）。

### `replace`：内嵌字幕并替换原视频（推荐整理 NAS 时使用）

支持容器与字幕编码：

| 容器 | 字幕编码 | 结果 |
|---|---|---|
| MP4 / MOV / M4V | `mov_text` | 内嵌并原子替换原视频 |
| MKV | SRT (`subrip`) | 内嵌并原子替换原视频 |
| AVI / TS / M2TS / WMV / FLV / WebM 等 | `mov_text`（转封装为 MP4） | 优先流复制转封装为同目录 `<原名>.mp4` 并内嵌字幕，校验后删除原文件；编码放不进 MP4 时自动回退重编码音频/视频；目标 MP4 已存在时改用 `<原名>.<目标语言>.mp4`，不覆盖现有文件 |
| 转封装/封装/校验/空间/替换失败，或 `REPLACE_REMUX_TO_MP4=false` | — | 自动回退为外挂 SRT（原视频不动，生成原文/译文/双语三个 SRT） |

可靠性流程：

1. **FFmpeg 只在本地临时目录运行**：从 `/inbox` 读取原视频（默认直读；慢速共享环境可设 `CACHE_SOURCE_LOCAL=true` 先把原视频缓存到本地副本，提取音频和封装复读本地副本），输出写入本地 `data/work/<任务ID>/`，不在 NAS 上跑封装，避免随机 IO 和额外磨损；
2. **只做流复制**，不重编码，保留原画质、音轨、已有字幕轨、附件和章节；仅新增原文/译文/双语三条字幕轨（未翻译时一条原文轨）；
3. **本地 ffprobe 校验**：视频流/音轨数量未减少、时长基本一致、新增字幕轨存在、文件非空；
4. **检查 NAS 剩余空间**：需要约等于新文件大小的空间；不足则回退外挂 SRT；
5. **顺序复制到原视频同目录的隐藏暂存文件**（`.<原名>.subtitledock-tmp-...`），同时计算 SHA-256；此阶段不占用封装并发名额，后续任务可同时本地封装；
6. 校验暂存文件大小、SHA-256（`REPLACE_VERIFY_SHA256=true` 时；否则跳过回读）和 ffprobe 流信息；
7. **原子重命名**覆盖原视频；
8. 成功后删除暂存文件，不在视频旁留下 SRT；失败、取消、断电时原视频保持完整，残留暂存会被清理。

补充：

- 强制重新处理同一视频时，会识别并移除之前由本工具添加的同一目标语言字幕轨（译文/双语轨及对应原文轨），避免叠加重复字幕轨；转封装后的 MP4 任务记录会同步改成新 MP4 路径与文件名，收件箱继续隐藏已处理结果；
- 转封装流程优先保留主视频流、全部音频流与三条新增字幕轨；AVI/TS 原有的非文本字幕、数据流、附件或额外视频流不会带入 MP4（多个视频流时会在任务警告中注明）；
- 浏览器上传的视频走 `replace` 模式时，替换后的文件会移动到任务输出目录供下载，不会被上传副本清理逻辑误删；
- 字幕轨标题形如 `原文 · 日本語 · SubtitleDock`、`译文 · 简体中文 · SubtitleDock`、`双语 · 简体中文 / 日本語 · SubtitleDock`；同时写入 `handler_name` 以便在 MP4 中识别和清理旧轨。

---

## 批量处理与跳过已处理

网页“本地视频文件夹（免上传）”区域：

- 点击 **批量处理全部** 会递归扫描 `/inbox` 下的所有视频并提交；
- **跳过已处理**（默认勾选）：自动跳过已成功处理且文件/参数未变化的视频；取消勾选可忽略历史记录强制重跑；
- **跳过已有目标语言字幕**：同目录已有目标语言外挂字幕（如 `video.zh.srt`、`video.zh-CN.srt`、`video.chs.srt`）或视频内已有目标语言软字幕轨时，单任务/批量/上传都会先跳过或返回冲突提示，只有用户显式确认后才重新处理；批量接口用 `skipped[].reason="existing"` 标出，传入 `confirm_existing: true` 可强制处理；
- 列表会自动隐藏**排队中/运行中**任务的视频，以及**已完成且结果仍有效**（替换后的原视频未改动、外挂字幕/内嵌产物仍存在）的视频：处理完成的视频不会继续留在可处理列表中；任务失败、取消、删除任务记录，或生成的外挂字幕/产物被移除后，候选视频会重新显示；浏览器上传的视频不受影响。
- **跳过任务**：排队中或运行中的任务卡片有“跳过”按钮；跳过后任务记录标记为“已跳过”（`skipped`），视频回到本地视频文件夹列表并显示“已跳过”徽标，可直接重新处理；对应排队任务会立即移出队列，运行中任务会协作式中止。任务栏的 **清空已跳过** 可删除全部已跳过记录并移除徽标。

跳过判定记录在 SQLite 中，依据：

- 视频路径；
- 原文件大小与修改时间（`replace` 模式使用替换后的文件指纹）；
- 目标语言、源语言、模型、输出模式、术语表、快速模式（VAD + 批量推理）/ASR 参数；
- 结果仍有效：`sidecar`/回退模式要求所有 SRT 仍存在；`mp4` 要求产物仍在；`replace` 要求当前文件指纹等于替换后的记录；
- 失败、取消、产物丢失或原视频被改动都不会跳过。

网页“任务”区域还支持：

- 每个任务卡片的 **打开视频**：在新标签页内联播放或打开视频（接口支持 `Range` 分段请求，可拖动进度）；有视频产物（MP4 模式、上传替换）时打开产物，否则打开原视频；浏览器不支持的编码会转为下载。浏览器上传的“仅字幕”任务在上传副本清理后不显示该按钮。
- 每个任务卡片的 **调整选项**：可修改目标/源语言、模型、输出模式、快速模式、实时预览、术语表和高级识别参数。运行中保存会中断并重启受影响阶段（已完成音频提取会复用，未变化的识别/翻译检查点也会复用）；排队中直接生效；已完成/失败/已取消任务保存后重新入队（已完成任务仅修改实时预览不会重跑）。
- **任务排序与插队**：任务列表把运行中的任务固定在最上方，并按当前进度从高到低排列；其后按实际队列顺序显示排队任务（带“排队第 N 位”），终态任务按最新在前；排队中的任务有 **移到队列顶部** 按钮，会优先被下一个空闲 worker 取走。任务列表每页 100 条，可按状态筛选、按文件名/任务 ID 搜索并翻页，筛选与搜索覆盖全部任务而非仅当前页。
- **清空已取消** / **清空失败**：一键删除对应终态任务记录和临时输出；单个任务卡片上也有“删除”。
- **重试失败 / 重新开始已取消**：失败任务卡片提供“重试”按钮，已取消任务卡片提供“重新开始”按钮，任务区顶部提供“重试失败”批量按钮；重试会清空错误状态重新入队，优先复用 `data/output/<任务ID>/` 中保存的识别转录与检查点（无需重新语音识别），源视频已不存在（例如上传临时副本已清理）的任务会被跳过并提示。取消任务不会抹掉已保存的检查点；排队中取消的任务重新开始时会从头处理。

命令行批处理（Windows）：

```bat
scripts\batch-and-shutdown.cmd --target zh --source auto --output-mode sidecar
scripts\batch-and-shutdown.cmd --target ja --source auto --output-mode replace
scripts\batch-and-shutdown.cmd --target zh --source ja --output-mode replace --force
```

参数：

- `--output-mode sidecar|mp4|replace`（默认 `sidecar`）
- `--force`：忽略已处理记录，强制重跑；`--confirm-existing`：即使已有目标语言字幕也重新处理
- `--dry-run --yes`：先跑通流程但不真正关机
- `--limit N`、`--no-recursive`、`--glossary-file`
- 存在失败/取消任务时默认不关机；`--shutdown-on-failure` 可强制关机

Linux 可直接调用 API 或使用 `docker compose exec` 运行 CLI。

---

## 配置项（常用）

完整模板与说明见 [.env.example](.env.example)。

| 变量 | 默认 | 说明 |
|---|---|---|
| `INBOX_MODE` | `auto` | `auto` / `local` / `nas` |
| `INBOX_HOST_PATH` | `./inbox` | 本机视频目录，映射到容器 `/inbox` |
| `NAS_UNC` | 空 | SMB 路径，如 `//192.168.1.10/share/videos`；共享根 `//192.168.1.10/share` 挂载到 `/inbox`，默认收件箱子路径为 `videos`，可在网页“选择文件夹”切换 |
| `NAS_VERS` | `3.0` | SMB 协议版本，可尝试 `2.1` / `3.1.1` |
| `NAS_CRED_KEY` | 空 | 可选主口令：启用后登录页“加密记住密码”以它派生密钥加密凭据（密钥不写入数据卷）；留空时使用数据卷内自动生成的 `data/nas_cred_key` |
| `LLM_BASE_URL` | `https://api.deepseek.com/v1` | OpenAI 兼容接口地址 |
| `LLM_API_KEY` | 空 | API Key；本地 LLM 可留空 |
| `LLM_MODEL` | `deepseek-flash` | 翻译模型 |
| `LLM_PROXY` | 空 | LLM 请求显式 HTTP(S) 代理（如 `http://host.docker.internal:7890`）；留空使用环境代理，但忽略容器内 `127.0.0.1/localhost` 回环代理 |
| `LLM_BATCH_CUES` / `LLM_BATCH_CHARS` | `30` / `3000` | 每批字幕条数 / 字符上限 |
| `LLM_THINKING` | `false` | 是否允许模型思考；`false` 会发送 `thinking: {"type":"disabled"}`，不支持时自动降级 |
| `LLM_REVIEW_PASS` | `true` | 全文初译后逐批复核校对（ASR 原文 + 初译），提升识别有误时的翻译准确性；约多一次翻译的 LLM 调用/Token，设为 `false` 可关闭 |
| `PREVIEW_TRANSLATION` | `true` | 识别中是否启用草稿预览翻译 |
| `PREVIEW_TRANSLATION_SEGMENTS` | `20` | 每累计多少段识别原文触发一次预览翻译 |
| `ASR_MODEL` | `large-v3` | Whisper 模型（也可用 `large-v3-turbo` / `medium` / `small`） |
| `ASR_DEVICE` | `auto` | `auto` / `cuda` / `cpu` |
| `ASR_COMPUTE_TYPE` | `auto` | GPU 默认 `int8_float16`，CPU 默认 `int8` |
| `ASR_BEAM_SIZE` | `5` | 解码 beam 大小 |
| `ASR_VAD_FILTER` | `true` | 快速模式默认开关：开启时启用保守 Silero VAD 并配合批量推理；设 `false` 时网页快速模式默认关闭（完整音频顺序识别，时间更准但更慢） |
| `ASR_BATCH_SIZE` | `4` | 快速模式的批量大小：VAD 切出多个 ≤30 秒语音块并行解码（8GB 显存建议 4，显存充足可试 8；`1` 表示保留 VAD 但关闭批量）。快速模式关闭时始终顺序解码 |
| `ASR_VAD_THRESHOLD` / `ASR_VAD_MIN_SILENCE_MS` / `ASR_VAD_SPEECH_PAD_MS` | `0.25` / `2000` / `800` | 保守 VAD 预设：低阈值多留语音、仅超过 2 秒的静音切块、语音前后各补 800ms，宁可多留不误删 |
| `MAX_CONCURRENT_JOBS` | `8` | 任务 worker 数；ASR 仍全局串行 |
| `EXTRACT_CONCURRENCY` | `2` | 提取音频并发数（含源视频本地缓存复制） |
| `TRANSLATE_CONCURRENCY` | `3` | LLM 翻译并发任务数 |
| `MUX_CONCURRENCY` | `2` | 本地字幕封装并发数；NAS 暂存写入/校验不占用该名额 |
| `CACHE_SOURCE_LOCAL` | `false` | 仅在共享盘明显慢于本地盘时开启：封装类任务先把原视频缓存到本地任务目录，提取与封装复用本地副本，减少 NAS 读取（代价是多一次整文件复制、约 2 倍源文件空闲磁盘；空间不足或失败自动回退共享直读） |
| `REPLACE_VERIFY_SHA256` | `true` | 替换前回读暂存文件校验 SHA-256，保证写入 NAS 的字节与本地成品一致；请保持 `true`（`false` 仅用于极端故障排查，不建议省略校验） |
| `REPLACE_REMUX_TO_MP4` | `true` | 替换模式下把 AVI/TS/WMV/FLV/WebM 等不支持的容器转封装为同目录 MP4 并内嵌字幕（优先流复制，必要时重编码）；`false` 恢复为回退外挂 SRT |
| `MAX_UPLOAD_MB` | `4096` | 浏览器上传大小上限 |

> 慢速 NAS 上，单个任务在替换模式的封装阶段会依次经历：本地 ffmpeg 流复制封装 → 本地 ffprobe 校验 → 写 NAS 隐藏暂存 → 回读 SHA-256 校验 → ffprobe 校验 → 原子替换。校验耗时与容器/共享网络带宽直接相关：请优先检查并修复容器网络吞吐（容器内读 NAS 应与宿主机接近），并保持 `REPLACE_VERIFY_SHA256=true`，不要通过关闭校验来掩盖网络瓶颈。

高级 ASR 阈值等其余选项见 `.env.example` 与网页“高级识别参数”折叠面板。

> 如果新增了 VPN/代理软件后 Docker 内 LLM 全部报 `ConnectError: [Errno 111] Connection refused`：通常是 Windows 系统代理仍指向 `127.0.0.1:7890` 但代理程序未运行，Docker Desktop 会把系统代理静态转发到容器出网。请启动该代理并确认 7890 在监听，或关闭 Windows 系统代理后重启 Docker Desktop；需要显式走宿主机代理时在 `.env` 设置 `LLM_PROXY=http://host.docker.internal:7890`（容器内回环代理会被自动忽略）。

---

## 实时预览、Token 与 ETA

- **识别中预览翻译**：默认每识别 20 段调用一次 LLM，以纯文本块输入/输出（无逐条 JSON/id），按该批原文起止时间显示；识别结束后仍全文正式翻译，不采用草稿。可在网页按任务关闭，减少 Token 和识别停顿。
- **默认关闭思考模式**：实测 `deepseek-flash` 默认思考会让输出 Token 放大约 15 倍、耗时约 4 倍；`LLM_THINKING=false` 使字幕翻译更省更快，服务端不支持 `thinking` 字段时会自动去掉并重试。
- **Token 统计**：任务卡显示输入/输出/合计/缓存命中/请求次数，断点续跑累计；兼容 DeepSeek 与 OpenAI 缓存字段。
- **ETA**：每个任务/阶段保留最近约 30 秒采样，用最小二乘回归估算速率，避免 Whisper 分段突发输出导致剩余时间乱跳；识别阶段直接使用已识别音频位置/总时长。
- **滚动展示**：原文与译文各自使用独立时间轴，避免译文重复；鼠标滚轮可回看历史，停止滚动 10 秒自动回底。

---

## 直接运行 CLI / 本地开发

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

需要本机已安装 FFmpeg 与 ffprobe；GPU 运行需 CUDA 12 + cuDNN 9 运行库。

```bash
python -m subtitledock.cli doctor
python -m subtitledock.cli serve
python -m subtitledock.cli make input.mp4 --target zh
python -m subtitledock.cli make input.mp4 --target zh --sidecar
```

`make` 支持多个输入文件；查看帮助：

```bash
python -m subtitledock.cli make --help
```

### 测试

```bash
pytest
node --check subtitledock/static/app.js
```

测试覆盖识别回调、翻译批次/失败降级、字幕切分与原文/译文/双语三轨输出、任务存储/续跑、单任务改选项与阶段重启、批量去重、清空已取消、替换原视频成功与回退、暂存校验失败/取消保护、NAS 登录门禁与文件夹选择 API。无 FFmpeg 的环境会自动跳过对应集成用例。

---

## HTTP API 摘要

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/health` | 健康检查、ASR/LLM 配置摘要 |
| `GET` | `/api/system` | CPU 占用率（`/proc/stat` 差值）与 NVIDIA GPU 利用率、显存、功率、温度（容器内 `nvidia-smi`，不可用时返回 `gpu_error`），供右下角状态小窗轮询 |
| `GET` | `/api/preferences` | 读取当前浏览器的默认选项备份（无 Cookie 时分配新的浏览器标识） |
| `PUT` | `/api/preferences` | 保存当前浏览器的默认选项备份（上限 64 KiB，仅作为 `localStorage` 的兜底） |
| `GET` | `/api/nas/status` | NAS 是否需要登录、是否已挂载、当前收件箱子路径，以及 `remember_supported` / `remembered` / `auto_mounting` / `auto_mount_error` |
| `POST` | `/api/nas/mount` | 提交 NAS 用户名/密码并挂载共享根（密码不回显；可选 `remember: true/false` 加密保存或清除密码） |
| `POST` | `/api/nas/forget` | 删除已加密保存的 NAS 凭据 |
| `GET` | `/api/nas/dirs?path=` | 列出共享内子文件夹（供网页选择收件箱） |
| `POST` | `/api/nas/inbox` | 选择并保存共享内的收件箱子路径（不涉及凭据） |
| `GET` | `/api/inbox` | 立即列出当前收件箱视频（大小、修改时间、已缓存时长、`duration_pending`、`skipped` 标记；隐藏排队/运行中任务及已完成且结果仍有效的视频） |
| `GET` | `/api/inbox/duration?name=...` | 按需探测单个收件箱视频时长并缓存（前端在列表渲染后并发调用以渐进显示时长） |
| `POST` | `/api/jobs` | 提交收件箱中的单个视频（已有目标语言字幕时返回 409 `existing_subtitle`，加 `confirm_existing: true` 强制处理） |
| `POST` | `/api/jobs/batch` | 批量提交（`skip_processed` 默认 `true`；已有目标字幕的视频记为 `reason="existing"`，`confirm_existing: true` 强制处理；返回 `jobs` + `skipped`） |
| `POST` | `/api/jobs/upload` | 浏览器上传视频（适合小文件；支持 `confirm_existing` 表单字段） |
| `GET` | `/api/jobs?limit=N` | 任务列表（运行中按进度从高到低置顶 → 排队中按队列顺序 → 终态最新在前；含 `queue_position`、`video_url`） |
| `GET` | `/api/jobs/page?status=&q=&limit=&offset=` | 分页任务列表（每页默认 100 条），返回 `jobs` / `total` / `counts` / `active_ids`；状态筛选与文件名/ID 搜索在服务端执行后再分页 |
| `GET` | `/api/jobs/{id}` | 单个任务详情 |
| `GET` | `/api/jobs/{id}/video` | 内联流式打开任务视频（优先视频产物，否则源视频；支持 Range；无可用视频返回 404） |
| `PATCH` | `/api/jobs/{id}` | 修改单个任务选项（运行中会重启受影响阶段，终态任务重新入队） |
| `POST` | `/api/jobs/{id}/move-to-top` | 将排队中的任务移到候选队列顶部（非排队状态返回 409） |
| `POST` | `/api/jobs/{id}/cancel` | 取消任务 |
| `POST` | `/api/jobs/{id}/skip` | 跳过排队中/运行中的任务：标记为 `skipped`，视频回到候选列表并显示“已跳过”（终态任务返回 409） |
| `POST` | `/api/jobs/cancel-all` | 全部停止 |
| `POST` | `/api/jobs/{id}/retry` | 重试单个失败或已取消任务并从断点缓存恢复（返回 `job`、`transcript_reused`；其它状态返回 409，源视频缺失返回 400） |
| `POST` | `/api/jobs/retry-failed` | 批量重试全部失败任务（返回 `retried` / `reused_transcript` / `skipped`） |
| `POST` | `/api/jobs/clear-failed` | 清空失败任务 |
| `POST` | `/api/jobs/clear-canceled` | 清空已取消任务 |
| `POST` | `/api/jobs/clear-skipped` | 清空已跳过任务及其临时输出 |
| `DELETE` | `/api/jobs/{id}` | 删除终态任务及其临时输出 |
| `GET` | `/api/jobs/{id}/artifacts/{name}` | 下载产物（字幕产物带 `track`: `source` / `translation` / `bilingual`） |

`JobParams` 主要字段：

```json
{
  "target_lang": "zh",
  "source_lang": "auto",
  "model": null,
  "output_mode": "replace",
  "preview_translation": true,
  "glossary": "原文=译文"
}
```

`output_mode`：`sidecar` | `mp4` | `replace`（不填时按 `mux` 兼容）。

> 服务默认只监听 `127.0.0.1:18000`，没有用户登录/鉴权。不要直接暴露到公网；局域网共享请自行加反向代理和认证。

---

## 安全模型

- 只把字幕文本发送给翻译服务；视频和音频在本地处理。
- `.env` 已被 `.gitignore` 忽略；请勿提交 API Key。
- NAS 密码默认不落盘：登录页提交后仅用于本次 `mount.cifs`，通过 `/dev/shm` 临时文件传递并立即删除；可选“加密记住密码”使用认证加密保存到 `data/nas_credentials.enc`（密钥来自 `NAS_CRED_KEY` 或数据卷内自动生成的 `data/nas_cred_key`，详见 SECURITY.md）。
- `NAS_UNC` 启用时容器需要 `privileged: true`（仅用于内核挂载）；如不需要 NAS，可将 `INBOX_MODE=local` 并移除 privileges。
- 本项目按 MIT 许可证提供，不附带任何担保；请自行评估数据备份与访问控制。

发现安全问题请按 [SECURITY.md](SECURITY.md) 私下报告，不要公开提交包含密钥或敏感路径的 Issue。

---

## 已知限制

- 只支持 10 种目标语言；自动语种检测在开头无对白或混合语言时仍可能误判，建议内容语言明确时固定源语言。
- 无说话人分离、配音/TTS、视频下载、硬字幕烧录、在线字幕编辑器。
- `replace` 模式对 MP4/MOV/M4V/MKV 直接软字幕内嵌，对 AVI/TS 等先转封装为同目录 MP4（不保留原容器中的非文本字幕、数据流、附件或额外视频流；编码不兼容时可能重编码）；替换/转封装过程会在原视频同目录临时占用接近新视频大小的空间。
- 软字幕是否显示取决于播放器；推荐 VLC / PotPlayer / mpv，并手动选择字幕轨。
- 翻译质量取决于所选 LLM；术语表只是提示而非强制词典。
- 仅支持单用户使用，未内置鉴权；请保持监听 `127.0.0.1` 或置于可信反向代理之后。
- 原生 Windows 独立程序尚未提供，目前以 Docker 为主。

---

## 参与贡献

欢迎 Issue 和 Pull Request！请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。

## 许可证

[MIT](LICENSE) © 2026 SubtitleDock contributors

第三方组件：faster-whisper / CTranslate2（MIT）、FFmpeg（构建时从系统安装）、FastAPI（MIT）、Uvicorn（BSD）、httpx（BSD）等；使用与再分发时请同时遵守各自许可证。NVIDIA CUDA 基础镜像及运行库遵循 NVIDIA 的许可条款。
