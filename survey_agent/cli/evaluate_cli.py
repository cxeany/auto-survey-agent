"""Console entry for the evaluation suite (``survey-eval``)."""

from __future__ import annotations

from survey_agent.eval_suite import main
from survey_agent.logutil import configure_logging


def run() -> None:
    configure_logging()
    main()


if __name__ == "__main__":
    run()
