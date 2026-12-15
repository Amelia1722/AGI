"""Fit and freeze only. Use branch_driver.py for the second parent."""

from policy import freeze_model

if __name__ == "__main__":
    freeze_model()
