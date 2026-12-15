"""Typed domain exceptions for guitar-ml."""

from __future__ import annotations


class GuitarMlError(Exception):
    """Base exception for all guitar-ml domain errors."""


class DatasetNotFoundError(GuitarMlError):
    """Raised when expected dataset files are missing on disk."""


class InvalidAnnotationError(GuitarMlError):
    """Raised when a JAMS or tablature annotation cannot be parsed."""


class AudioProcessingError(GuitarMlError):
    """Raised when audio loading or feature extraction fails."""
