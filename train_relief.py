"""Compatibility entry point for train_relief."""
import runpy


if __name__ == "__main__":
    runpy.run_module("relief.training.train_relief", run_name="__main__", alter_sys=True)
