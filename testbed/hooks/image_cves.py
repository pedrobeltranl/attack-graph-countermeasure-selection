"""Image -> {port, cves} map, loaded from image_cves.json (shared by the hooks)."""
import json
from pathlib import Path

IMAGE_CVES = {k: v for k, v in json.loads((Path(__file__).resolve().parent / "image_cves.json").read_text()).items()
              if not k.startswith("_")}
PORT_OF = {img: spec["port"] for img, spec in IMAGE_CVES.items()}
