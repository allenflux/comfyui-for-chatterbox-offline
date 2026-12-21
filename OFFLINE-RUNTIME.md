# ChatterboxTTS 1.1.1

## 本地模型

把以下 7 个文件放在 `ComfyUI/models/tts/chatterbox/resembleai_multilingual/`。节点只读本地文件。启动、注册和推理均不安装依赖。所有权重均在节点 ZIP 之外。

| 来源 | 文件 |
| --- | --- |
| [ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox/tree/main) | `t3_mtl23ls_v2.safetensors`、`s3gen.pt`、`ve.pt`、`conds.pt`、`grapheme_mtl_merged_expanded_v1.json`、`Cangjie5_TC.json` |
| [resemble-perth 1.0.1](https://pypi.org/project/resemble-perth/1.0.1/) | 取出 wheel 中的 `perth/perth_net/pretrained/implicit/perth_net_250000.pth.tar`，以原文件名放入上述目录 |

水印模型是 37,429,684 字节，SHA-256 为 `a15bce457ebc53ce5e6c9c3f11df78cf7ee2bf9cdab0a798902135b4c4027670`。节点在反序列化前检查摘要，缺失或损坏时会停止合成。详见 [Perth 来源和许可](_vendor/perth/SOURCES.json) 及[音频实现](AUDIO-SOURCES.md)。

## 使用与验证

在 ComfyUI 添加 `ChatterboxTTS`，选择语言并输入短句。使用默认音色时将 `reference_audio` 留空，连接音频预览或保存节点。输出是 24 kHz 单声道 AUDIO。输入按原接口截取前 300 个字符。

在 Linux x86_64、Python 3.12、ComfyUI 0.49、PyTorch 2.14.1+cu130 和 Transformers 5.27.1 下，节点复用宿主的 PyTorch、SciPy、NumPy、einops、tokenizers、safetensors 等基础库。重采样优先使用系统 libsoxr，备用 SciPy 路径的采样值可能略有差异。中文可直接使用仓颉字表，未安装可选的 pkuseg 时跳过分词。其他语言的可选文本规范化依赖沿用上游行为。

在节点根目录的独立进程执行以下命令，输出目录应为新的空目录。完整合成脚本为测试预留了超过 18 GiB 的空闲 CUDA 显存，并将进程显存上限设为设备容量的 40%。这些是测试时的保护条件，正常使用时的显存需求随输入变化。脚本生成默认音色的中英文 WAV，检查水印和模型卸载。脚本只使用本地模型。

```sh
python -B tests/verify_perth.py --package . --models-root "$COMFYUI_ROOT/models"
python -B tests/check_real_synthesis.py --root "$COMFYUI_ROOT" --output "$OUTPUT_DIR"
```

## Local setup

Place all seven files listed above in `ComfyUI/models/tts/chatterbox/resembleai_multilingual/`. Extract only the named checkpoint from the official Perth wheel. The checkpoint digest is verified before loading. A missing or invalid checkpoint stops synthesis. No weights are bundled with the node.

Select `ChatterboxTTS`, enter a short sentence and leave the reference input empty to use the default voice. Output is 24 kHz mono AUDIO. Run the commands from the package root. The synthesis test requires more than 18 GiB of free CUDA memory and limits its allocator to 40% of device capacity. These checks apply only to the test. It generates two local WAVs and verifies the watermark and model offload. System libsoxr is preferred. If unavailable, SciPy resampling can differ slightly. The checks cover English and Chinese default voices. Other languages, optional normalization libraries and voice cloning require separate validation.
