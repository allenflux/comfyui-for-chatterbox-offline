# For ChatterBox

[简体中文](README.md) · English

## About

Generate multilingual speech from text and a reference recording using Chatterbox, with controls for expressiveness, temperature and seed.

**Features**

- Synthesize multilingual speech with an optional reference recording
- Tune expressiveness and sampling temperature independently
- Set the random seed and guidance weight

<details>
<summary>Supported options for common parameters</summary>

- [Chatterbox TTS (Multilingual)](#node-1) · `language`  
  `ar (Arabic)` · `da (Danish)` · `de (German)` · `el (Greek)` · `en (English)` · `es (Spanish)` · `fi (Finnish)` · `fr (French)` · `he (Hebrew)` · `hi (Hindi)` · `it (Italian)` · `ja (Japanese)` · `ko (Korean)` · `ms (Malay)` · `nl (Dutch)` · `no (Norwegian)` · `pl (Polish)` · `pt (Portuguese)` · `ru (Russian)` · `sv (Swedish)` · `sw (Swahili)` · `tr (Turkish)` · `zh (Chinese)`

</details>

<a name="catalog"></a>

[View parameters and wiring diagram](#ports)

## Examples

<details>
<summary>Tune expression in multilingual speech</summary>

Nodes · [Chatterbox TTS (Multilingual)](#node-1)

![Tune expression in multilingual speech (Chinese diagram)](docs-cn/art/workflow.svg)

![Chatterbox TTS (Multilingual) wiring diagram](docs-cn/art/node-001.svg)

</details>

## ComfyUI workflow

Start with [Chatterbox TTS (Multilingual)](#node-1).

1. Leave the reference input empty for the default voice.
2. Enter dialogue and select a language.
3. Adjust vocal expressiveness.
4. Listen to the generated speech.

## Model management in the offline package · 1.1.1

ComfyUI manages T3, S3Gen and the voice encoder together. Inference releases per-request conditioning, resampling caches and attention hooks on completion or interruption. The model returns to the CPU.

Put the [six multilingual files and one Perth checkpoint](OFFLINE-RUNTIME.md) in `models/tts/chatterbox/resembleai_multilingual/`. The node checks the watermark model digest before loading and stops if the file is absent or damaged. It does not download missing weights.

English and Chinese default-voice synthesis passed offline on an RTX 5090. Both outputs were 24 kHz mono, contained detectable watermarks, and matched the input text on Whisper transcription. Other languages, cloning and long-form audio have separate validation needs. See [audio components and licenses](AUDIO-SOURCES.md).

[PR #1](https://github.com/allenflux/comfyui-for-chatterbox-offline/pull/1)

<a name="install"></a>

## Installation

Install [ComfyUI](https://github.com/Comfy-Org/ComfyUI) and `comfy-cli`, then configure the CLI to use the registry that hosts this version.

```bash
comfy node install comfyui-for-chatterbox-offline@1.1.1 --mode local --no-deps --exit-on-fail
```

`--no-deps` skips dependency installation. The package uses the libraries in the image and the bundle. Restart ComfyUI, double-click the canvas and search for `Chatterbox TTS (Multilingual)`.

Reference environment · Linux x86_64 · Python 3.12 · ComfyUI 0.49.0

<a name="ports"></a>

## Parameters and wiring

<a name="node-1"></a>

<details>
<summary>Chatterbox TTS (Multilingual)</summary>

Workflow ID `ChatterboxTTS` · Menu `audio/tts`

![Chatterbox TTS (Multilingual) · wiring diagram](docs-cn/art/node-001.svg)

| Direction | Port or parameter | Type | Values or description |
|:---|:---|:---|:---|
| Required | `cfg_weight` | `FLOAT` | 0.0 to 1.0 |
| Required | `exaggeration` | `FLOAT` | 0.25 to 2.0 |
| Required | `language` | `COMBO` | Dropdown |
| Required | `seed` | `INT` | Integer |
| Required | `temperature` | `FLOAT` | 0.05 to 5.0 |
| Required | `text` | `STRING` | Text |
| Optional | `reference_audio` | `AUDIO` | Audio |
| Output 1 | `audio` | `AUDIO` | Audio |

</details>

---

[Packaging](PACKAGING.md) · [License](LICENSE) · [Original documentation](README.md#original)
