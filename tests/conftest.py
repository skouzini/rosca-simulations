import os
import tempfile

# keep test runs out of the real results cache
os.environ.setdefault("ROSCA_CACHE_DB", os.path.join(tempfile.mkdtemp(), "cache.sqlite"))
