# For ChatterBox

简体中文 · [English](README.en.md)

## 简介

用 Chatterbox 将文本合成为语音。

**主要功能**

- 支持多语言文本转语音与可选参考录音
- 独立调节语气表现力和采样温度
- 可指定随机种子与引导权重

<details>
<summary>常用参数的可选值</summary>

- [Chatterbox TTS (Multilingual)](#node-1) · `language`  
  `ar (Arabic)` · `da (Danish)` · `de (German)` · `el (Greek)` · `en (English)` · `es (Spanish)` · `fi (Finnish)` · `fr (French)` · `he (Hebrew)` · `hi (Hindi)` · `it (Italian)` · `ja (Japanese)` · `ko (Korean)` · `ms (Malay)` · `nl (Dutch)` · `no (Norwegian)` · `pl (Polish)` · `pt (Portuguese)` · `ru (Russian)` · `sv (Swedish)` · `sw (Swahili)` · `tr (Turkish)` · `zh (Chinese)`

</details>

<a name="catalog"></a>

[查看参数与接线图](#ports)

## 示例

<details>
<summary>调整多语言配音的语气</summary>

相关节点　[Chatterbox TTS (Multilingual)](#node-1)

![调整多语言配音的语气](docs-cn/art/workflow.svg)

![Chatterbox TTS (Multilingual) 接线图](docs-cn/art/node-001.svg)

</details>

## ComfyUI 工作流

在画布上添加 [Chatterbox TTS (Multilingual)](#node-1)。

输入台词并选择语言。默认音色无需参考录音。先固定随机种子，只调节语气表现力，试听同一句话的不同读法，再选择合适的采样温度。

## 离线包的模型管理 · 1.1.1

T3、S3Gen 和音色编码器由 ComfyUI 一起管理。每个请求结束或中断时，清理参考音色、重采样缓存和注意力钩子，模型返回 CPU。

把 [6 个多语言模型文件和 1 个 Perth 水印文件](OFFLINE-RUNTIME.md) 放入 `models/tts/chatterbox/resembleai_multilingual/`。1.1.1 在加载前校验水印权重。缺失或摘要错误时会停止合成，不会联网下载。

默认音色的中英文合成已在 RTX 5090 通过离线检查。两段音频都是 24 kHz 单声道，Whisper 转写与原句一致，均可检测到水印。测试未覆盖所有语言、声音克隆和长音频。详见[音频组件与许可](AUDIO-SOURCES.md)。

[PR #1](https://github.com/allenflux/comfyui-for-chatterbox-offline/pull/1)

<a name="install"></a>

## 安装

先安装 [ComfyUI](https://github.com/Comfy-Org/ComfyUI) 和 `comfy-cli`，将 CLI 指向提供此版本的 Registry。

```bash
comfy node install comfyui-for-chatterbox-offline@1.1.1 --mode local --no-deps --exit-on-fail
```

`--no-deps` 会跳过依赖安装，运行时使用镜像和包中已有的依赖。重启 ComfyUI 后，双击画布搜索 `Chatterbox TTS (Multilingual)`。

参考环境为 Linux x86_64、Python 3.12 和 ComfyUI 0.49.0。

<a name="ports"></a>

## 参数与接线图

<a name="node-1"></a>

<details>
<summary>Chatterbox TTS (Multilingual)</summary>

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

</details>

---

[打包说明](PACKAGING.md) · [许可协议](LICENSE)

<a name="original"></a>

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
