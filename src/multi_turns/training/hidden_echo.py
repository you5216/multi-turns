"""Compatibility entry point for the moved HiddenEcho trainer."""

from ..baseline.hidden_echo.train import *  # noqa: F401,F403
from ..baseline.hidden_echo.train import main

if __name__ == "__main__":
    main()
