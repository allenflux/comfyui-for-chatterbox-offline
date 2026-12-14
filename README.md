<h1 align="center"><img width="100%" src="docs-cn/art/header.svg" alt="For ChatterBox · 用参考语音和台词合成多语言配音"></h1>

<p align="center"><a href="#catalog"><img src="docs-cn/art/catalog.svg" alt="节点索引" width="144"></a>　<a href="#install"><img src="docs-cn/art/setup.svg" alt="安装指南" width="144"></a></p>

用 Chatterbox 将文本合成为语音。选定语言并接入参考音频后，可调整语气表现、采样温度和随机种子，对比同一句台词的不同读法。

## 使用示例

![接入参考音频 → 输入台词并选择语言 → 调节语气表现力 → 试听合成语音](docs-cn/art/workflow.svg)

<a name="install"></a>

## 安装与定位

接口参考版本 **1.0.9**　·　**1** 个节点　·　部署基线 **Linux x86_64 / Python 3.12 / ComfyUI 0.48.1**

配置好对应的 Registry 后，执行以下命令。`--no-deps` 会跳过依赖安装，运行时使用镜像和包内提供的依赖。

```bash
comfy node install comfyui-for-chatterbox-offline@1.0.9 --mode local --no-deps --exit-on-fail
```

重启 ComfyUI 后，在画布上双击并搜索 **Chatterbox TTS (Multilingual)**。导入 API 工作流时，用下表中的 `class_type` 核对节点标识。

<a name="catalog"></a>

## 节点索引

点击节点名查看接线图。实线表示必填输入或输出，虚线表示可选输入。`COMBO` 表示下拉选择。端口较多时，图中每组展示前四项，完整顺序见图下方的表格。

| 节点接线图 | 工作流 class_type | 必填 / 可选 | 输出类型 |
|:---|:---|---:|:---|
| [Chatterbox TTS (Multilingual)](#node-1) | `ChatterboxTTS` | 6 / 1 | `AUDIO` |

<a name="node-1"></a>

### Chatterbox TTS (Multilingual)

工作流标识 `ChatterboxTTS`　·　菜单 `audio/tts`

![Chatterbox TTS (Multilingual) · 接线图](docs-cn/art/node-001.svg)

| 方向 | 端口或参数 | 数据类型 | 说明或取值 |
|:---|:---|:---|:---|
| 必填 | `cfg_weight` | `FLOAT` | 0.0 ～ 1.0 |
| 必填 | `exaggeration` | `FLOAT` | 0.25 ～ 2.0 |
| 必填 | `language` | `COMBO` | 下拉选项 |
| 必填 | `seed` | `INT` | 整数 |
| 必填 | `temperature` | `FLOAT` | 0.05 ～ 5.0 |
| 必填 | `text` | `STRING` | 文本 |
| 可选 | `reference_audio` | `AUDIO` | 音频 |
| 输出 1 | `audio` | `AUDIO` | 音频 |

## 参考资料

[打包说明](PACKAGING.md)　 / 　[许可协议](LICENSE)　 / 　[原版说明](#original)

<a name="original"></a>

## 原版说明

<details>
<summary>展开查看原有文档、来源与版本说明</summary>

# comfyui-for-chatterbox-offline

Offline-ready, memory-guarded repackaging of [ComfyUI-For-ChatterBox](https://github.com/lufei-monkey/ComfyUI-For-ChatterBox-main.git) (`unknown`) for air-gapped ComfyUI deployments and memory-bounded containers.

## Offline & Stability Hardening

- **Preflight RAM/VRAM OOM protection (`_offline_memory.py`)**: Guards large (`>= 64 MiB`) tensor allocations, concatenations, upscales, and batch repeats inside ComfyUI node classes (`0` guarded call sites) via ComfyUI's `comfy.memory_management.check_cpu_allocation` (with cgroup v2/v1 fallback) and GPU free VRAM budget.
- **Zero startup/runtime pip installs**: Removed `install.py` / `requirements.txt` (`dependencies = []` in `pyproject.toml`) and neutralized `0` runtime pip call(s).
- **Offline-first model loading**: Enforced signature-safe `local_files_only=True` on `7` HuggingFace loader/download call(s) (overridable with `COMFYUI_OFFLINE_ALLOW_DOWNLOAD=1`).
- **CPU-only & headless safety**: Guarded `0` `torch.cuda.empty_cache()` call(s) and `0` top-level `PromptServer.instance` reference(s).
- **Local static assets**: all local / no remote runtime assets; stripped `0` remote `<img>` tag(s) from node descriptions.
- **Built-in offline fallbacks**: none required.


</details>
