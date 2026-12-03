"""User-facing, PHI-safe error types.

Messages on these exceptions are safe to show to a patient: they never include
record contents and never distinguish "unknown patient" from "wrong date of
birth", which would allow an attacker to enumerate records.
"""

from __future__ import annotations


class ClinicError(Exception):
    """Base class for errors that can be shown to a patient."""


class ValidationError(ClinicError):
    """The request is malformed or outside clinic policy."""


class DoctorNotFound(ClinicError):
    """No practitioner matches the supplied name."""


class PatientNotFound(ClinicError):
    """No patient record matches the supplied credentials."""


class SlotUnavailable(ClinicError):
    """The requested slot does not exist, is booked, or is in the past."""


class AppointmentNotFound(ClinicError):
    """No active appointment matches the supplied details."""


class ActionNotConfirmed(ClinicError):
    """A guarded action was executed without explicit confirmation."""
