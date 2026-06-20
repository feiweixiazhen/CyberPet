from __future__ import annotations

import json

from .events import VisionEvent


class JsonLinePublisher:
    def publish(self, event: VisionEvent) -> None:
        print(json.dumps(event.to_dict(), ensure_ascii=False, separators=(",", ":")))
