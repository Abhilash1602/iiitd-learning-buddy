import os

# Unit tests never need live services.
os.environ.setdefault("NEO4J_ENABLED", "false")
