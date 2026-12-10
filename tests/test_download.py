from src.ingest.download_trials import download_trials


def make_fake_fetch():
    pages = {
        None: {"studies": [{"id": 1}, {"id": 2}], "nextPageToken": "t2"},
        "t2": {"studies": [{"id": 3}, {"id": 4}]},
    }

    def fake_fetch(token=None):
        return pages[token]

    return fake_fetch


def test_follows_page_tokens_until_done(tmp_path):
    out = tmp_path / "trials.jsonl"
    n = download_trials(make_fake_fetch(), out, max_trials=10, delay=0)
    assert n == 4
    assert len(out.read_text().splitlines()) == 4


def test_stops_at_max_trials(tmp_path):
    out = tmp_path / "trials.jsonl"
    n = download_trials(make_fake_fetch(), out, max_trials=3, delay=0)
    assert n == 3
