# Local vendored version of chatterbox
__version__ = "0.1.6-local"

from .mtl_tts import ChatterboxMultilingualTTS, SUPPORTED_LANGUAGES

def __getattr__(name):
    if name == "ChatterboxTTS":
        from .tts import ChatterboxTTS
        return ChatterboxTTS
    if name == "ChatterboxVC":
        from .vc import ChatterboxVC
        return ChatterboxVC
    raise AttributeError(name)
