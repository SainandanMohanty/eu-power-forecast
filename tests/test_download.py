from imbalance.download import DATASETS, download


class FakeResponse:
    content = b'{"price": [1.5]}'

    def raise_for_status(self):
        pass


class FakeSession:
    """Stands in for the web: records each request and always returns the same reply."""

    def __init__(self):
        self.requests = []

    def get(self, url, params, timeout):
        self.requests.append((url, params))
        return FakeResponse()


def test_saves_an_untouched_copy_of_each_dataset(tmp_path):
    download(FakeSession(), tmp_path)

    for name in DATASETS:
        (path,) = tmp_path.glob(f"{name}_*.json")
        assert path.read_bytes() == FakeResponse.content


def test_asks_for_the_whole_study_period(tmp_path):
    session = FakeSession()
    download(session, tmp_path)

    for _, params in session.requests:
        assert (params["start"], params["end"]) == ("2025-10-01", "2026-09-30")


def test_does_not_download_a_saved_dataset_again(tmp_path):
    download(FakeSession(), tmp_path)
    session = FakeSession()
    download(session, tmp_path)

    assert session.requests == []
