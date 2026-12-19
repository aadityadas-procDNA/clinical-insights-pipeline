"""Clinical text insights pipeline.

Modules are added one at a time, each answering one measured question:
  data      corpus download and readers
  context   (phase 1+) present / absent / uncertain for each entity mention
  api       (phase 5) FastAPI service exposing the modules
"""
__version__ = "0.1.0"
