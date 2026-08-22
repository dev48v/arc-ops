"""Arc Ops -- how to run an agent that touches real systems without getting paged.

Nine levels, L0 Idempotency to L8 Incident response, each shipping a measured
demonstration and a **control**: a deliberately unguarded version of the same
code, run over the same input, so the guard is proved load-bearing instead of
assumed. If the control does not fail, the guard was never worth anything.

Standard library only. No paid API, no service to sign up for, MIT licensed.
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
