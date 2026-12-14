# For ChatterBox

用 Chatterbox 将文本合成为语音。选定语言并接入参考音频后，可调整语气表现、采样温度和随机种子，对比同一句台词的不同读法。

[节点索引](#catalog)　·　[打包说明](PACKAGING.md)　·　[许可协议](LICENSE)　·　[原版说明](#original)

## 使用示例

```mermaid
flowchart LR
    A["接入参考音频"] --> B["输入台词并选择语言"] --> C["调节语气表现力"] --> D["试听合成语音"]
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style B fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style C fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style D fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

## 安装与定位

接口参考版本 **1.0.9**　·　**1** 个节点　·　部署基线 **Linux x86_64 / Python 3.12 / ComfyUI 0.48.1**

在已配置对应 Registry 的 ComfyUI 环境中，使用以下命令安装指定版本。`--no-deps` 会跳过依赖安装，运行时使用镜像和包内提供的依赖。

```bash
comfy node install comfyui-for-chatterbox-offline@1.0.9 --mode local --no-deps --exit-on-fail
```

重启 ComfyUI 后，在画布上双击并搜索 **Chatterbox TTS (Multilingual)**。导入 API 工作流时，用下表中的 `class_type` 核对节点标识。

<a name="catalog"></a>

## 节点索引

点击节点名查看接线图。蓝色表示必填项，橙色表示可选项，绿色表示输出。`COMBO` 表示下拉选择。端口较多时，图中每组展示前四项，完整顺序见图下方的表格。

| 节点接线图 | 工作流 class_type | 必填 / 可选 | 输出类型 |
|:---|:---|---:|:---|
| [Chatterbox TTS (Multilingual)](#node-1) | `ChatterboxTTS` | 6 / 1 | `AUDIO` |

<a name="node-1"></a>

### Chatterbox TTS (Multilingual)

工作流标识 `ChatterboxTTS`　·　菜单 `audio/tts`

```mermaid
flowchart LR
    N["Chatterbox TTS (Multilingual)"]
    A["cfg_weight · FLOAT<br/>exaggeration · FLOAT<br/>language · COMBO<br/>seed · INT<br/>另有 2 项"] -->|必填| N
    B["reference_audio · AUDIO"] -->|可选| N
    N -->|输出| Z["audio · AUDIO"]
    style N fill:#ede9fe,stroke:#8b5cf6,color:#4c1d95
    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style B fill:#fef3c7,stroke:#d97706,color:#78350f
    style Z fill:#ccfbf1,stroke:#0d9488,color:#134e4a
```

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
