"""Context detection: is each entity mention present, absent or uncertain?"""
LABELS = ("present", "absent", "uncertain")

# The published model, pinned to the uploaded weights' commit (never "main"):
# the final test evaluation, the out-of-domain runs and the API all use exactly this.
HUB_MODEL = "intrinsicvardhan/clinical-context-pubmedbert"
HUB_REVISION = "2b1879d193b688d0ea8013bb6ea04de99a8cf789"
