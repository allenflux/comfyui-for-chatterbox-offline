# comfyui-for-chatterbox-offline 1.1.1

基于 [1.1.0 的模型装卸修复](https://github.com/allenflux/comfyui-for-chatterbox-offline/commit/3e53486cfb7a316f34d5cdaa6ed2516dc062e6f3)。原安装包 SHA-256 为 `0ab7f4e75dffc11a5459f5347f79faa1799921c0af545ad438d278d7438d102b`。

- 节点 ID、端口和 23 个语言选项保持原样。注册时不加载模型或音频依赖。安装方式为 `--mode local --no-deps --exit-on-fail`。
- S3Gen 固定的自注意力和 GELU 使用原生 PyTorch 实现，复用已有的 Conformer 编码器和配置。与 Diffusers 0.43.0 对照了相同参数下的输出。T3 按 Transformers 接口处理缓存，在异常和正常返回时都释放对齐钩子。
- [音频组件及许可](AUDIO-SOURCES.md)和 [Perth 1.0.1 组件](_vendor/perth/SOURCES.json)使用包内导入。[模型清单](OFFLINE-RUNTIME.md)独立于节点。保留水印生成与检测。
- 首次装载前检查主机内存，推理预留设备空间。模型在请求之间回到 CPU。默认音色使用模型自带条件，单次请求结束后恢复原始条件。
- 在 Linux x86_64、Python 3.12、ComfyUI 0.49 和 RTX 5090 环境实测离线合成。中英文默认音色 24 kHz WAV 均通过水印检测与 Whisper 回读。未验证所有语言、声音克隆和高并发负载。
- 最终制品摘要、安装与拒绝错误摘要测试、隔离注册、显存与运行时验证记录保存在版本配套的外部验收报告中。
