"""Download breast cancer trials from the ClinicalTrials.gov API v2."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

API_URL = "https://clinicaltrials.gov/api/v2/studies"
CONDITION = "breast cancer"
STATUSES = "RECRUITING|NOT_YET_RECRUITING|ENROLLING_BY_INVITATION"
PAGE_SIZE = 100
MAX_TRIALS = 4200
OUT_FILE = Path("data/raw/breast_cancer_trials.jsonl")

FetchPage = Callable[[str | None], dict]


def make_session() -> requests.Session:
    """Create an HTTP session that retries failed requests with backoff."""
    session = requests.Session()
    retry = Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def make_fetcher(session: requests.Session) -> FetchPage:
    """Return a function that fetches one page of results."""

    def fetch_page(page_token: str | None = None) -> dict:
        params: dict[str, str | int] = {
            "query.cond": CONDITION,
            "filter.overallStatus": STATUSES,
            "pageSize": PAGE_SIZE,
            "format": "json",
        }
        if page_token:
            params["pageToken"] = page_token
        response = session.get(API_URL, params=params, timeout=30)
        response.raise_for_status()
        return response.json()

    return fetch_page


def download_trials(
    fetch_page: FetchPage, out_file: Path, max_trials: int, delay: float = 0.5
) -> int:
    """Download trials page by page and write them as JSON lines."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    token = None
    with out_file.open("w") as f:
        while total < max_trials:
            data = fetch_page(token)
            for study in data.get("studies", []):
                if total >= max_trials:
                    break
                f.write(json.dumps(study) + "\n")
                total += 1
            logger.info("Downloaded %d trials", total)
            token = data.get("nextPageToken")
            if not token:
                break
            time.sleep(delay)  # be polite to a free public API
    return total


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    fetcher = make_fetcher(make_session())
    total = download_trials(fetcher, OUT_FILE, MAX_TRIALS)
    logger.info("Done: %d trials saved to %s", total, OUT_FILE)


if __name__ == "__main__":
    main()
