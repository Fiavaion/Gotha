"""Video ingest: probe a clip and import it into a take."""

from gotha.ingest.importer import import_video
from gotha.ingest.probe import VideoInfo, probe

__all__ = ["VideoInfo", "import_video", "probe"]
