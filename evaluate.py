"""CLI shim: run ``python evaluate.py`` from the repo root (delegates to survey_agent.eval_suite)."""

from survey_agent.eval_suite import main
from survey_agent.logutil import configure_logging

if __name__ == "__main__":
    configure_logging()
    main()
