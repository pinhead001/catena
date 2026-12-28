"""Spending caps: stop making model calls once a budget is spent."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from catena.context import Context
    from catena.models import Message


class BudgetExceededError(Exception):
    """Raised before a model call once a budget's spending has reached its limit.

    `budget` says how much was spent. Raised from `Chain.run`, `context` is
    the context as the last completed step left it; raised from
    `run_tools()`, `messages` is the conversation so far.
    """

    retryable = False  # a chain step does not retry it: trying again spends more

    def __init__(self, budget: Budget) -> None:
        super().__init__(
            f"Budget of ${budget.max_cost_usd:.2f} reached: ${budget.spent_usd:.4f} spent"
        )
        self.budget = budget
        self.context: Context | None = None
        self.messages: list[Message] | None = None


@dataclass(eq=False)
class Budget:
    """A spending limit in US dollars, charged by every model call made under it.

    Spending is checked before each call, so a budget can be overrun by the
    cost of the calls already under way when it is reached: at most one per
    concurrent run. A call cut off by a timeout or cancellation reports no
    usage, so it is charged an estimate: its prompt, and any text streamed.
    """

    max_cost_usd: float
    spent_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.max_cost_usd < 0:
            raise ValueError(f"max_cost_usd must be >= 0, got {self.max_cost_usd}")

    @property
    def remaining_usd(self) -> float:
        return max(self.max_cost_usd - self.spent_usd, 0.0)

    @property
    def exhausted(self) -> bool:
        return self.spent_usd >= self.max_cost_usd

    def charge(self, cost_usd: float) -> None:
        self.spent_usd += cost_usd

    def check(self) -> None:
        """Raise `BudgetExceededError` if the budget is spent."""
        if self.exhausted:
            raise BudgetExceededError(self)


# The budgets in force for the current task, outermost first. Tasks started
# under a budget (map_parallel's runs) inherit it and charge the same object.
_active: ContextVar[tuple[Budget, ...]] = ContextVar("catena_budgets", default=())


@contextmanager
def budget(limit: float | Budget) -> Iterator[Budget]:
    """Cap what the model calls made inside this block may spend.

    Every call through a Catena provider is charged to the budget; once it
    is spent, the next call raises `BudgetExceededError` instead of running.
    Budgets nest: a call is charged to every enclosing budget.

    Example:
        ```python
        with budget(0.50) as spend:
            await chain.run("Research this topic")
        print(f"${spend.spent_usd:.4f}")
        ```
    """
    active = limit if isinstance(limit, Budget) else Budget(limit)
    token = _active.set((*_active.get(), active))
    try:
        yield active
    finally:
        _active.reset(token)


def check_budgets() -> None:
    """Raise if any budget in force is spent."""
    for active in _active.get():
        active.check()


def charge_budgets(cost_usd: float) -> None:
    """Charge a call's cost to every budget in force."""
    for active in _active.get():
        active.charge(cost_usd)
