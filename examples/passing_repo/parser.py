def parse(text):
    """Return the leading integer of a comma-separated string, or None if empty."""
    if not text:
        return None
    return int(text.split(",")[0])
