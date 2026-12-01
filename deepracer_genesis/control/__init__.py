"""Opt-in output-space control between the policy and the actuators.

The policy emits a normalized ``(steer, throttle)`` command; the sim (and the
real car) turn that into an actuator request. This package inserts an optional
controller into that seam: it reads the *measured* state and corrects the
command the actuator receives, leaving ``env.actions`` (what the policy chose,
what its features and penalties read) untouched. Off by default: an env whose
``control`` config is empty builds no controller and takes the legacy path
bit-for-bit.
"""

from .output_pid import OutputController, build_controller

__all__ = ["OutputController", "build_controller"]
