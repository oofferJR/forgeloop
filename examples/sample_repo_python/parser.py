def parse(text):
    """Return the leading integer of a comma-separated string.

    BUG: raises ValueError on empty input instead of returning None.
    """
    return int(text.split(",")[0])
