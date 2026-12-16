"""Print the current private code-dataset version. Does not upload."""

from __future__ import annotations

import json

from kaggle.api.kaggle_api_extended import KaggleApi


def main() -> int:
    api = KaggleApi()
    api.authenticate()
    payload = json.loads(api.dataset_status("sergeysmirnov2311/whoi-plankton-course-subset", format="json"))
    print(json.dumps({
        "status": payload.get("status"),
        "current_version_number": payload.get("current_version_number"),
        "usability_rating": payload.get("usabilityRating"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
