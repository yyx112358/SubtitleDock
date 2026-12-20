# 架构与实现说明

## 1. 总览

SubtitleDock 是单进程、单容器服务：FastAPI 提供 API 和静态前端；`JobManager` 维护进程内 `queue.Queue` 和若干 worker 线程；所有任务状态写入 SQLite `data/jobs.sqlite3`。没有 Redis、Celery 或前端构建链。

```text
浏览器 / CLI / HTTP API
        │
        ▼
FastAPI ── JobStore (SQLite, WAL)
        │
        ▼
JobManager worker 池（MAX_CONCURRENT_JOBS，默认 4）
        │
        ▼
run_pipeline：
  探测 → 提取 16k WAV → faster-whisper → 切分 cue → LLM 翻译 → SRT → 输出模式
```

## 2. 任务生命周期与并发

- `jobs` 表保存状态、阶段、进度、参数、错误/警告、产物、最新原文/译文、Token、时间戳、来源指纹与替换结果指纹。
- 进程内队列为可提升优先级的 FIFO（`_JobQueue`）：`POST /api/jobs/{id}/move-to-top` 将排队中的任务移到队首，下一个空闲 worker 优先取走；取消排队任务时同步从队列移除。`/api/jobs` 按“运行中（按进度从高到低）→ 排队（按真实队列顺序，附 `queue_position`）→ 终态最新在前”排序，并保证活动任务不受 `limit` 截断影响。
- 服务启动时把上次残留的 `running` 任务改回 `queued`（`requeue_interrupted`），保留 `data/work/<job>/` 检查点。
- 重阶段通过计数门 `_StageGate` 限流：`extracting`、`translating`、`muxing` 的并发上限分别来自 `EXTRACT_CONCURRENCY`（默认 2）、`TRANSLATE_CONCURRENCY`（默认 3）、`MUX_CONCURRENCY`（默认 2）；`transcribing` 固定 1。等待时任务卡显示 `waiting_for`，不同阶段可重叠执行。替换模式中封装门只覆盖本地 mux 与本地校验，耗时的 NAS 暂存复制/校验/原子替换在门外执行。
- GPU 推理另有全局 `_inference_slot` 信号量串行执行；调度器 ASR 占位上限为 `max(1, min(2, worker_count - 1))`（1 个识别 + 1 个预取准备）。
- 协作式取消：每个任务有 `threading.Event`；ASR 每段、翻译每批、解码/复制/封装循环中都会检查并在安全点退出；取消时清理临时文件和上传副本。

## 3. 断点续跑

- ASR：逐段追加 `work/<job>/asr_checkpoint.jsonl`；重启后从最后一段结束前约 0.2 秒切音频续跑并去重。
- 识别完成后写 `transcript.json` 缓存；重启在切分/翻译/封装阶段直接复用。
- 翻译：每批保存 `translate_checkpoint.json`，指纹由源/目标语言、术语表、字数上限和全部字幕条起止/文本计算；指纹一致时跳过已译批次，并恢复累计 Token。
- 任务结束（完成/失败/取消）后清理 `work/<job>`；`output/<job>` 保留。

## 4. 翻译

- OpenAI 兼容 `chat/completions`；每批最多 `LLM_BATCH_CUES` 条 / `LLM_BATCH_CHARS` 字符。
- 正式翻译输入是字幕字符串 JSON 数组，要求返回 `{"translations": ["..."]}`；解析器校验数量、顺序与非空，失败带纠正提示重试。
- 超长译文有第二轮缩短 pass（`LLM_FIT_OVERLONG`）。
- 默认 `LLM_THINKING=false` 发送 `thinking: {"type": "disabled"}`；服务端返回 400 时按错误信息去掉 `thinking` 或 `response_format` 重试。
- 识别中预览翻译使用纯文本块输入/输出，不要求逐条 JSON/id；按批更新并累计 Token，不改变最终译文。

## 5. 字幕切分与输出

- `subtitles.py` 根据词级时间戳与 `SubtitleConfig`（行长、行数、时长、标点/停顿、CPS）生成 cue。
- 发生翻译时固定生成三份 SRT：原文 `<stem>.<源语言>.srt`、译文 `<stem>.<目标语言>.srt`、双语 `<stem>.<目标语言>.bilingual.srt`；未翻译时只生成一份原文 SRT。产物通过 `Artifact.track` 区分 `source`/`translation`/`bilingual`。
- `sidecar`：三份 SRT 写入输出目录并同时写到原视频同目录。
- `mp4`：FFmpeg 生成三条 `mov_text` 软字幕新 MP4（默认译文轨），按需回退重编码音频/视频。
- `replace`：`MP4/MOV/M4V`（`mov_text`）和 `MKV`（`srt`）直接内嵌三条字幕轨；`AVI/TS/M2TS/WMV/FLV/WebM` 等先转封装为同目录 `<原名>.mp4`（`mux_subtitles_into_mp4`：优先流复制，失败依次回退 AAC 音频 / libx264+AAC 重编码，`mov_text` 字幕），校验并原子发布后删除原文件。目标 MP4 已存在时改用 `<原名>.<目标语言>.mp4` 不覆盖；`REPLACE_REMUX_TO_MP4=false` 或转封装/发布失败时回退 `sidecar` SRT。转封装结果通过 `PipelineResult.result_path` 回传，任务记录同步更新 `input_path/input_name` 到新 MP4，收件箱隐藏与重复检测跟随新路径。转封装只保留主视频、全部音轨与新增字幕轨。

### 替换原视频协议

1. 默认直接从输入路径读取源视频；仅当开启 `CACHE_SOURCE_LOCAL=true`（慢速共享环境）时，先在提取阶段把源视频复制到本地 `work/<job>/source.<ext>`（空间不足自动回退），音频提取与后续本地封装复用该本地副本以避开 NAS 重复读取。在本地 `work/<job>/` 由 FFmpeg 进行流复制封装（`-progress pipe:1`，按 `out_time_us/时长` 回传 92→95 进度）：`-map 0` 保留原视频全部流与章节，追加原文/译文/双语字幕轨；若输入已有属于同一目标语言的 `SubtitleDock` 旧轨（译文/双语轨及原文轨）则先排除，避免重复叠轨。若 `subtitledock-embed.*` 已存在且通过 ffprobe 校验（发布阶段中断重启），直接复用跳过重新封装。
2. 本地 `ffprobe` 校验视频流/音轨数量、时长容差、新增字幕轨数量（95→96）。此步仍在封装门内。
3. 检查原视频所在文件系统剩余空间（新文件大小 + 32MB 余量）。
4. 释放封装门后，将本地文件按 4MB 块顺序复制到原视频同目录的隐藏暂存文件 `.<原名>.subtitledock-tmp-<job>-<rand>`，`fsync`；`REPLACE_VERIFY_SHA256=true` 时同时计算源 SHA-256。
5. 校验暂存文件大小、SHA-256（可关闭）和 `ffprobe` 流信息，进度回调覆盖复制与回读阶段。
6. `os.replace(staging, original)` 同目录原子替换；恢复权限位（忽略失败）。
7. 返回替换后的 `size` 与 `mtime_ns`，写入 `jobs.result_size/result_mtime_ns` 供批量跳过判断。
8. 任意失败/取消都会在 `finally` 删除暂存与本地临时文件，原视频保持不变；`replace` 捕获普通异常后回退 `sidecar` SRT 并记录警告，`JobCancelled`/`JobRestart` 继续向上传播。
9. 转封装分支使用本地 `subtitledock-remux.mp4` 与 `subtitledock-remux.mode`（记录 copy/audio_reencoded/video_reencoded 供警告与中断复用），通过同一 `publish_replaced_video(..., target_path=新MP4, verify_media=remuxed_verification_media(原媒体))` 写入隐藏暂存、校验并原子发布到新 MP4 路径，发布成功后再删除原 AVI/TS；删除失败会保留原文件并追加警告，但新 MP4 与任务记录仍有效。

> 暂存文件不可避免：若直接覆盖原文件，断网/断电会损坏原视频。FFmpeg 的封装始终在本地完成，NAS 上只有一次顺序复制。

## 6. 批量跳过已处理

- `job_options_key(params)`：对目标/源语言、模型、输出模式、术语表、VAD 与 ASR 参数做 SHA-256；预览开关不影响最终结果，不参与。
- `JobManager.submit_or_skip()` 在状态锁内检查：
  - 同路径、同参数且状态为 `queued`/`running` → 跳过（`active`）；
  - 状态为 `done` 且结果仍有效 → 跳过（`done`）：
    - `replace`：当前文件 size/mtime_ns 等于 `result_size/result_mtime_ns`；
    - `sidecar`/`fallback_sidecar`：原文件指纹未变且同目录全部字幕产物存在非空；
    - `mp4`/`output_only`：原文件指纹未变且对应产物存在非空。
  - 失败、取消、产物缺失或文件变化不跳过。

## 6.1 单任务选项修改与阶段重启

- `PATCH /api/jobs/{id}` 提交完整 `JobParams`；`JobManager.update_params()` 判断状态：
  - `queued`：直接更新参数与 `options_key`，下次出队按新参数运行；
  - `running`：写入新参数并置 `_restart_flags`，各阶段 `cancel_check` 以 `JobRestart`（继承 `JobCancelled`，避免被回退逻辑吞掉）协作中断当前流水线；worker 循环保留 `work/<job>` 目录，按变化范围清理缓存后重入流水线：ASR 相关变化清理 transcript/ASR 检查点/翻译检查点；仅翻译相关变化清理翻译检查点与输出；仅输出/预览变化保留已有缓存。音频 `audio16k.wav` 可复用时直接跳过提取，转录缓存用 ASR 参数签名校验；
  - `done` 且仅修改 `preview_translation`：只更新参数，不重跑；
  - 其他终态：清理旧产物与 sidecar，重置状态后重新入队。
- 变化范围由 `param_change_scopes()` 分类为 `asr` / `translation` / `output` / `preview`。

## 7. NAS 安全挂载与文件夹选择

- 配置 `NAS_UNC` 且处于 `auto`/`nas` 模式时，worker 在 `JobManager._nas_ready` 置位前不取任务；除 `/api/health`、`/api/nas/status`、`/api/nas/mount` 以及停止/删除/清空任务接口外，API 返回 423。
- 登录请求手动解析 JSON，避免校验错误回显密码；凭据写入 `/dev/shm` 下 0600 临时文件，执行 `mount -t cifs` 后立即删除。
- 挂载点是共享根 `//主机/共享名`（`NAS_UNC` 的前两段），默认收件箱为共享名后的子路径；`/api/nas/dirs` 列出共享内子目录，`/api/nas/inbox` 选择并持久化到 `data/nas_state.json`（只保存共享与相对路径，不保存凭据）。
- 密码不进入 SQLite、`.env`、Docker 配置、环境变量或日志。
- 容器重启/重建后需重新登录一次；前端收到 423 会切回登录页并暂停轮询。

## 8. 前端

- 原生 HTML/CSS/JS，无构建；`/` 与 `/static/*` 使用 `no-store` 防止更新后旧 JS 缓存。
- 约 0.8 秒轮询 `/api/jobs`，按结构签名增量更新；真实时间显示每秒刷新。
- 原文/译文歌词块各自维护时间轴与历史，10 秒无滚动自动回底。
- ETA 使用每任务/阶段最近约 30 秒采样的最小二乘回归；识别阶段以已识别音频位置/总时长衡量。
- SRT/transcript 支持可拖动缩放的悬浮预览窗（三条字幕轨分别预览/下载）；任务卡片“打开视频”通过 `GET /api/jobs/{id}/video` 在新标签页内联流式播放（优先视频产物，否则源视频；`FileResponse` 支持 `Range`）；停止、清空、删除使用页面内确认弹窗。
- 任务卡片“调整选项”弹窗与 NAS 文件夹选择弹窗复用主表单的选项与高级参数定义。

## 9. 数据目录

```text
data/
  jobs.sqlite3        SQLite 任务库（WAL）
  uploads/            浏览器上传的临时副本（终态/取消时清理）
  work/<job>/         抽取音频、检查点、替换模式本地临时文件（任务结束清理）
  output/<job>/       生成的 SRT / MP4 / transcript JSON（保留）
```

`inbox/` 挂载为 `/inbox`，`models/` 缓存 Whisper 权重，原视频和 sidecar SRT 不会被删除。
