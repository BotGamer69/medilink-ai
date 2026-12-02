"""Run every experiment. `python -m ai.evaluate smoke` is a quick bug check on val (2 epochs, 50 patients, nothing kept);
`python -m ai.evaluate` is the final evaluation on the test split, which refuses to run twice."""
import sys

from ai.experiments import accuracy, conformal_exp, federated_exp, population_exp, questions, system
from ai.experiments.common import MODE, ROOT, Run, claim_test, finish_test


def main(smoke=False):
    if smoke:
        MODE.update(epochs=2, limit=50, cache=ROOT / "logs" / "smoke_cache")
    else:
        claim_test()
    run = Run("val" if smoke else "test")
    for step in (accuracy.e1, accuracy.e2, conformal_exp.e3, conformal_exp.e3b, questions.e4, population_exp.e5,
                 population_exp.e6, system.e7, questions.e8, population_exp.e10):
        step(run)
    federated_exp.e9(run, smoke)
    if not smoke:
        finish_test()


if __name__ == "__main__":
    main("smoke" in sys.argv)
