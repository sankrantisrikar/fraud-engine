import os
import threading

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from fraud.features import stream  # noqa: E402
from fraud.server import start  # noqa: E402
from fraud.world import make_world  # noqa: E402


@pytest.fixture(scope="session")
def world():
    """A smaller world: 90 days, 500 payments a day."""
    return make_world(seed=501, days=90, per_day=500)


@pytest.fixture(scope="session")
def features(world):
    table = stream(world)
    table.setflags(write=False)
    return table


@pytest.fixture
def rng():
    return np.random.default_rng(7)


@pytest.fixture(scope="session")
def link():
    server = start()  # already listening here
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()
    server.server_close()
