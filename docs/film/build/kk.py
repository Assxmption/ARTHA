# Kokoro bootstrap: the bundled espeak data path is too long for espeak's buffer, so point
# espeak at a short symlink (~/.cache/esd) via ESPEAK_DATA_PATH.
import os, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("ESPEAK_DATA_PATH", os.path.expanduser("~/.cache/esd"))
import misaki.espeak  # noqa: sets a long data path at import
from phonemizer.backend.espeak.wrapper import EspeakWrapper
EspeakWrapper.set_data_path(None)
from kokoro import KPipeline
