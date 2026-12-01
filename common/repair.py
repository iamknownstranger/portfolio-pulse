"""Synchronous, bounded and observable repair of explicitly retryable errors."""
from time import perf_counter

from common.ai_schemas import RepairAttempt


class RepairExhaustedError(RuntimeError):
    def __init__(self, attempts, cause=None):
        super().__init__(f"Repair exhausted after {len(attempts)} retries")
        self.repair_attempts = attempts
        self.attempts = attempts
        self.__cause__ = cause


def _attach(exc, attempts):
    try:
        exc.repair_attempts = list(attempts)
    except (AttributeError, TypeError):
        pass


def _record(number, error, original, repaired, succeeded, started):
    return RepairAttempt(
        attempt=number,
        error_type=type(error).__name__,
        error_message=str(error),
        original_input=str(original),
        repaired_input=str(repaired),
        succeeded=succeeded,
        latency_ms=(perf_counter() - started) * 1000,
    )


def run_with_bounded_repair(initial_payload, execute_fn, repair_fn, retryable_exceptions, max_retries=3):
    """Execute once, then record up to three explicit repair calls."""
    if not isinstance(max_retries, int) or isinstance(max_retries, bool) or not 0 <= max_retries <= 3:
        raise ValueError("max_retries must be an integer between 0 and 3")

    def retryable(error):
        return not isinstance(error, (TimeoutError, ConnectionError)) and isinstance(
            error, retryable_exceptions,
        )

    payload = initial_payload
    attempts = []
    try:
        return execute_fn(payload), attempts
    except Exception as exc:
        if not retryable(exc):
            _attach(exc, attempts)
            raise
        error = exc
    for number in range(1, max_retries + 1):
        started = perf_counter()
        original = payload
        repaired = original
        try:
            repaired = repair_fn(original, error)
            result = execute_fn(repaired)
        except Exception as exc:
            attempts.append(_record(number, error, original, repaired, False, started))
            if not retryable(exc):
                _attach(exc, attempts)
                raise
            payload, error = repaired, exc
        else:
            attempts.append(_record(number, error, original, repaired, True, started))
            return result, attempts
    raise RepairExhaustedError(attempts, error)
