"""Publish a completed file on the same volume without replacing another result."""

import os


def publish_new(temp, target):
    # Windows rename is atomic and refuses an existing name.
    if os.name == "nt":
        os.rename(temp, target)
        return
    target.touch(exist_ok=False)
    try:
        os.replace(temp, target)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
