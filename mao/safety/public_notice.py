"""What every visitor to the public app is told, and whether this process is the public app."""
from __future__ import annotations

import os

#: Shown at the top of the Chat and report tabs, and above an answer to a question about an emergency. This, not the
#: phrase check in `mao.safety.emergency`, is the main protection: the check is a best-effort backstop.
EMERGENCY_NOTICE = (
    "**Not for emergencies.** If someone may be having a stroke or another emergency, even if it has passed, or may "
    "harm themselves, call your local emergency number now (112, 911 or 999). Do not wait for this app."
)

NO_REAL_PATIENT_DATA = "Do not enter real patient information."

RESEARCH_DISCLAIMER = (
    "This is a research demo, not medical advice. It was written by AI and can be wrong. Do not start, stop or "
    "change any treatment because of it; ask a doctor or pharmacist."
)

#: The `filename` the built-in invented report is sent under: the only one a public Space accepts.
BUILT_IN_REPORT_NAME = "demo_neurology_report.txt"

ATTACHMENTS_REFUSED = (
    "This public demo does not accept files, recordings or patient details. " + NO_REAL_PATIENT_DATA
    + " You can ask a general question, or try the invented report in the Patient Report tab."
)


def on_public_space() -> bool:
    from mao.providers.registry import HOSTED_SPACE_ENV_VARS

    return any(name in os.environ for name in HOSTED_SPACE_ENV_VARS)


def refuses_attachments(metadata: dict) -> bool:
    """Whether this request carries something the public Space does not take: any metadata key that is not known
    to be harmless, except the name of the built-in report."""
    from mao.safety.policy import has_attachment

    if not on_public_space():
        return False
    rest = {k: v for k, v in metadata.items() if (k, v) != ("filename", BUILT_IN_REPORT_NAME)}
    return has_attachment(rest)
