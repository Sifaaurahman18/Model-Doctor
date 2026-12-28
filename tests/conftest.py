import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).parents[1] / "skills" / "model-doctor" / "scripts"
sys.path.insert(0, str(SCRIPTS))


@pytest.fixture
def rng():
    return np.random.default_rng(7)


@pytest.fixture
def healthy(rng):
    """A clean two-class problem with honest, moderate signal."""

    def make(n=1500):
        a, b = rng.normal(size=n), rng.normal(size=n)
        city = rng.choice(["jakarta", "bandung", "medan"], n)
        logit = 1.1 * a - 0.8 * b + (city == "medan") * 0.7
        y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
        return pd.DataFrame({"a": a, "b": b, "city": city, "y": y})

    return make


@pytest.fixture
def checkup(tmp_path):
    """Run the real command on in-memory tables and return the report."""
    import checkup as command

    def run(train, *flags, test=None, target="y"):
        train.to_csv(tmp_path / "train.csv", index=False)
        argv = ["--train", str(tmp_path / "train.csv"), "--target", target, *map(str, flags)]
        if test is not None:
            test.to_csv(tmp_path / "test.csv", index=False)
            argv += ["--test", str(tmp_path / "test.csv")]
        return command.run(command.parse_args(argv))

    return run


def ids(report):
    return {f.id for f in report.findings}


def severity(report, finding_id):
    return next(f.severity for f in report.findings if f.id == finding_id)
