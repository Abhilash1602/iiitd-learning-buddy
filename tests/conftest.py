import os
import tempfile

# Unit tests never need live services, and never touch the real session database.
os.environ.setdefault("NEO4J_ENABLED", "false")
os.environ.setdefault("SESSION_DB_PATH", os.path.join(tempfile.mkdtemp(prefix="advisor_tests_"), "sessions.db"))
