"""Context detection: is each entity mention present, absent or uncertain?"""
LABELS = ("present", "absent", "uncertain")

# The published model, pinned to the uploaded weights' commit (never "main"):
# the final test evaluation, the out-of-domain runs and the API all use exactly this.
HUB_MODEL = "intrinsicvardhan/clinical-context-pubmedbert"
HUB_REVISION = "2b1879d193b688d0ea8013bb6ea04de99a8cf789"

# The distilled 6-layer student (phase 5), pinned the same way.
STUDENT_HUB_MODEL = "intrinsicvardhan/clinical-context-pubmedbert-6l"
STUDENT_HUB_REVISION = "65f1f56ea17df1fe39e315168e2d264048f7ddc1"
