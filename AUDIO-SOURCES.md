# Chatterbox 音频处理

- S3TokenizerV2 使用 [s3tokenizer 0.3.0](https://pypi.org/project/s3tokenizer/0.3.0/) 的 PyTorch 编码器、量化、掩码和分段拼接。纯 Python 轮子 SHA-256 为 `c9e93b1892a124a2c4d958ab53610a1b4433fcb4172056e2f2bd3c09cfe249a6`。源码及 Apache 2.0 许可在 `src/chatterbox/models/s3tokenizer/_vendor`。仅保留推理所需代码，改为相对导入。参数由现有 S3Gen 权重统一加载，不附上游独立模型、示例音频、下载器和 ONNX 转换工具。
- 说话人特征使用 [TorchAudio 2.6.0 的 Kaldi fbank](https://github.com/pytorch/audio/blob/v2.6.0/src/torchaudio/compliance/kaldi.py)。原文件 SHA-256 为 `5cbea1a584ddea748f6f68a621d794e13334e88d9faa1d40986f7af32f196d29`。保留 fbank 及相关的纯 PyTorch 实现，移除无关的 MFCC 和 TorchAudio 导入。许可在 `LICENSE-torchaudio`。S3Gen 对 16 kHz 和 24 kHz 的信号转换使用 ComfyUI 0.49 的 Hann 加窗 sinc 重采样器。
- 频谱使用 Slaney 归一化的三角滤波器、周期 Hann 窗和原模型指定的帧长、步长、边界填充与对数压缩。说话人编码器保留中心帧 RMS 静音裁剪。内置参考音频使用 16 位 PCM WAV，按通道平均，再使用与 Perth 共用的 SOXR HQ 接口。系统没有 libsoxr 时该接口可使用 SciPy 多相重采样，采样值会有小幅差异。外部调用者传入其他音频格式时仍需相应的 librosa 解码环境。
- 单独调用 VoiceEncoder 并输入非 16 kHz 音频时，使用 [resampy 0.4.3](https://pypi.org/project/resampy/0.4.3/) 的 Kaiser fast 参数和左右插值方法。原始轮子 SHA-256 为 `ad2ed64516b140a122d96704e32bc0f92b23f45419e8b8f478e5a05f83edcebd`。NumPy 分块实现按公式生成滤波器，无需 Numba 和二进制滤波表。许可在 `LICENSE-resampy`。
