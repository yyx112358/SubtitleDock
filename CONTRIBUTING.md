# 参与贡献

感谢你愿意改进 SubtitleDock！

## 开始之前

- 提交 Issue 前请先搜索是否已有相同问题；
- Bug 报告请说明：操作系统 / Docker 版本、是否使用 GPU 与模型、输入文件类型、复现步骤、相关日志（**请先删除 API Key、NAS 凭据、私人路径等敏感信息**）；
- 功能建议请说明使用场景和期望行为；涉及替换原视频、NAS 挂载等改动时，请重点说明失败与恢复路径。

## 开发环境

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

运行测试前需要本机已安装 `ffmpeg` 和 `ffprobe`（测试中无 FFmpeg 时会自动跳过相关用例）：

```bash
pytest
node --check subtitledock/static/app.js
```

## 代码约定

- Python 3.11+；保持类型标注与现有模块划分（`pipeline.py` 业务流程、`media.py` FFmpeg/替换协议、`jobs.py` SQLite 与队列、`web.py` API、`translate.py` LLM 翻译、`subtitles.py` 切分与 SRT）。
- 外部命令必须使用参数数组调用，不拼 shell 字符串；路径要兼容空格与中文。
- 涉及文件替换、NAS、任务删除的逻辑必须保证失败可恢复，不允许破坏原视频或泄露凭据。
- 前端为原生 JS/CSS，无构建步骤；修改 `app.js` 后运行 `node --check subtitledock/static/app.js`。
- 修复 Bug 时请尽量补回归测试；新增功能请说明兼容性和回退行为。

## 提交 Pull Request

1. 从 `main` 创建分支；
2. 保持提交聚焦，写清楚动机与行为变化（是否影响 NAS、去重、输出格式、配置默认值）；
3. 确保测试通过；
4. 在 PR 描述中关联相关 Issue，并说明已测试的平台（例如 Windows Docker Desktop + RTX 3070 / Linux CPU）。

## 许可证

提交贡献即表示你同意你的贡献以 MIT 许可证授权，并确认你有权提交相关代码。
