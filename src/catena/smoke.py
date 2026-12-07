"""Check Catena against the real APIs with your own keys.

    python -m catena.smoke                       # every provider with a key set
    python -m catena.smoke --provider anthropic  # one provider
    python -m catena.smoke --batch               # also run a (slow) batch job

Runs a plain call, a two-step chain, a tool loop, structured output,
streaming, prompt caching and cost tracking, prints PASS / WARN / FAIL with
what each check cost, and exits non-zero if anything failed. Everything
runs under a spending cap (`--max-cost`, default $1.00); a full run
usually costs a few cents to a few tens of cents, depending on the model.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from catena.budget import Budget, BudgetExceededError, budget
from catena.chain import Chain
from catena.context import Context
from catena.models import Message, price_for
from catena.providers.base import Provider
from catena.tools import tool

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"

KEY_VARIABLES = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str
    cost_usd: float = 0.0
    seconds: float = 0.0


@dataclass
class SmokeConfig:
    """What to run, and request options for every call (e.g. Anthropic effort)."""

    batch: bool = False
    batch_timeout: float = 3600.0
    call_options: dict[str, Any] = field(default_factory=dict)


@tool
def add(a: int, b: int) -> int:
    """Add two integers and return the sum.

    Args:
        a: The first number.
        b: The second number.
    """
    return a + b


def _long_system_prompt() -> str:
    """A fixed system prompt long enough to cache on every current model (about 5,000 tokens)."""
    rules = [
        f"Rule {i}: when a question mentions item {i}, answer about item {i} only, "
        f"briefly and politely, and never mention any rule number."
        for i in range(1, 181)
    ]
    return "You are a test assistant for a software library.\n" + "\n".join(rules)


async def _check_complete(provider: Provider, options: dict[str, Any]) -> tuple[str, str]:
    response = await provider.complete(
        [Message.user("Reply with exactly one word: pong")], **options
    )
    if "pong" in response.content.lower():
        return PASS, f"replied {response.content.strip()[:40]!r}"
    return FAIL, f"expected 'pong', got {response.content[:80]!r}"


async def _check_chain(provider: Provider, options: dict[str, Any]) -> tuple[str, str]:
    chain = Chain(name="smoke-chain")

    @chain.step(retries=1, retry_delay=2)
    async def ask(ctx: Context) -> Context:
        ctx.add_response(await provider.complete(ctx.messages, **options))
        return ctx

    @chain.step(retries=1, retry_delay=2)
    async def follow_up(ctx: Context) -> Context:
        ctx.add_message(Message.user("Now give the same answer in capital letters only."))
        ctx.add_response(await provider.complete(ctx.messages, **options))
        return ctx

    result = await chain.run("What is the capital of France? One word.")
    if len(result.messages) != 4 or not result.text.strip():
        return FAIL, f"expected 4 messages ending in a reply, got {len(result.messages)}"
    if "PARIS" not in result.text.upper():
        return WARN, f"ran, but the answer was {result.text[:60]!r}"
    return PASS, f"2 steps, {result.usage.total_tokens} tokens, final {result.text.strip()[:30]!r}"


async def _check_tools(provider: Provider, options: dict[str, Any]) -> tuple[str, str]:
    run = await provider.run_tools(
        [Message.user("What is 1234 + 5678? Use the add tool, then state the result.")],
        tools=[add],
        max_turns=4,
        **options,
    )
    called = any(m.tool_call_id for m in run.messages)
    if not called:
        return FAIL, "the model never called the add tool"
    if "6912" not in run.content.replace(",", "").replace(" ", ""):
        return WARN, f"tool called, but the answer was {run.content[:60]!r}"
    return PASS, f"{run.turns} model calls, answered 6912"


async def _check_structured(provider: Provider, options: dict[str, Any]) -> tuple[str, str]:
    try:
        from pydantic import BaseModel
    except ImportError:
        return WARN, 'skipped: pip install "catena-ai[structured]"'

    class Invoice(BaseModel):
        """An invoice extracted from text."""

        company: str
        amount: float
        due_date: date

    text = "Invoice from Acme Corp for $1,200.50, due on October 1, 2026."
    result = await provider.complete_structured(
        [Message.user(f"Extract the invoice: {text}")], schema=Invoice, **options
    )
    invoice = result.output
    expected = (invoice.amount == 1200.50, invoice.due_date == date(2026, 10, 1))
    if not all(expected) or "acme" not in invoice.company.lower():
        return FAIL, f"got {invoice!r}"
    return PASS, f"{invoice.company}, {invoice.amount}, {invoice.due_date} in {result.attempts}"


async def _check_stream(provider: Provider, options: dict[str, Any]) -> tuple[str, str]:
    deltas: list[str] = []
    final = None
    async for chunk in provider.stream([Message.user("Count from 1 to 5.")], **options):
        if chunk.done:
            final = chunk
        else:
            deltas.append(chunk.delta)
    if final is None or final.response is None:
        return FAIL, "no final chunk with the complete response"
    if "".join(deltas) != final.response.content:
        return FAIL, "streamed text differs from the final response"
    if not final.usage or not final.usage.output_tokens:
        return FAIL, "final chunk has no usage"
    return PASS, f"{len(deltas)} chunks, {final.usage.output_tokens} output tokens"


async def _check_prompt_cache(provider: Provider, options: dict[str, Any]) -> tuple[str, str]:
    system = _long_system_prompt()
    extra: dict[str, Any] = (
        {"prompt_cache": True} if getattr(provider, "provider_name", "") == "anthropic" else {}
    )
    first = await provider.complete(
        [Message.user("Say hello about item 7.")], system=system, **extra, **options
    )
    second = await provider.complete(
        [Message.user("Say goodbye about item 9.")], system=system, **extra, **options
    )
    read = second.usage.cache_read_tokens
    if read:
        written = first.usage.cache_write_tokens or "n/a"
        return PASS, f"second call reread {read} cached tokens (first wrote {written})"
    if extra:
        return FAIL, "the second call read nothing from the cache"
    return WARN, "no cache hit observed (this provider caches on its own, best effort)"


async def _check_batch(
    provider: Provider, options: dict[str, Any], timeout: float
) -> tuple[str, str]:
    try:
        responses = await provider.complete_batch(
            [
                [Message.user("Reply with the word one.")],
                [Message.user("Reply with the word two.")],
            ],
            poll_interval=15,
            timeout=timeout,
            **options,
        )
    except NotImplementedError:
        return WARN, "this provider has no batch API"
    answered = [r for r in responses if hasattr(r, "content")]
    if len(answered) != 2:
        return FAIL, f"{len(answered)} of 2 requests answered: {responses!r}"
    return PASS, "2 requests answered at half price"


async def run_checks(provider: Provider, config: SmokeConfig, spend: Budget) -> list[CheckResult]:
    """Run every check against one provider, charging `spend`."""
    options = config.call_options
    checks: list[tuple[str, Callable[[], Awaitable[tuple[str, str]]]]] = [
        ("complete", lambda: _check_complete(provider, options)),
        ("chain", lambda: _check_chain(provider, options)),
        ("tool loop", lambda: _check_tools(provider, options)),
        ("structured output", lambda: _check_structured(provider, options)),
        ("streaming", lambda: _check_stream(provider, options)),
        ("prompt caching", lambda: _check_prompt_cache(provider, options)),
    ]
    if config.batch:
        checks.append(("batch", lambda: _check_batch(provider, options, config.batch_timeout)))

    results: list[CheckResult] = []
    for name, check in checks:
        before = spend.spent_usd
        started = time.monotonic()
        try:
            with budget(spend):
                status, detail = await check()
        except BudgetExceededError as e:
            status, detail = FAIL, f"stopped by the spending cap: {e}"
        except Exception as e:  # report every failure, keep checking the rest
            status, detail = FAIL, f"{type(e).__name__}: {e}"
        results.append(
            CheckResult(
                name,
                status,
                detail,
                cost_usd=spend.spent_usd - before,
                seconds=time.monotonic() - started,
            )
        )

    model = getattr(provider, "default_model", "")
    total = sum(r.cost_usd for r in results)
    if price_for(model) is None:
        cost_check = CheckResult("cost tracking", WARN, f"{model!r} has no price; cost shows $0")
    elif total > 0:
        cost_check = CheckResult("cost tracking", PASS, f"${total:.4f} tracked across checks")
    else:
        cost_check = CheckResult("cost tracking", FAIL, "a priced model reported $0")
    results.append(cost_check)
    return results


def _make_provider(name: str, model: str | None) -> Provider:
    from catena import providers

    if name == "llm":
        return providers.llm(model)
    kwargs = {"model": model} if model else {}
    return providers.anthropic(**kwargs) if name == "anthropic" else providers.openai(**kwargs)


def _print_report(provider_name: str, model: str, results: list[CheckResult]) -> None:
    print(f"\n{provider_name} ({model})")
    for r in results:
        cost = f"${r.cost_usd:.4f}" if r.cost_usd else ""
        print(f"  {r.status}  {r.name:<18} {cost:>9}  {r.seconds:5.1f}s  {r.detail}")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m catena.smoke",
        description="Check Catena against the real APIs with your own keys.",
    )
    parser.add_argument(
        "--provider",
        action="append",
        choices=["anthropic", "openai", "llm"],
        help="provider to check (repeatable); default: every one with a key set",
    )
    parser.add_argument("--model", help="model to use instead of the provider's default")
    parser.add_argument(
        "--max-cost", type=float, default=1.00, help="spending cap in USD (default 1.00)"
    )
    parser.add_argument(
        "--effort",
        default="low",
        help='Anthropic effort level for the checks (default "low"; "" for the model default)',
    )
    parser.add_argument("--batch", action="store_true", help="also run a batch job (slow)")
    parser.add_argument(
        "--batch-timeout", type=float, default=3600, help="seconds to wait for the batch"
    )
    return parser.parse_args(argv)


async def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    names = args.provider or [name for name, var in KEY_VARIABLES.items() if os.environ.get(var)]
    if not names:
        print(
            "No API key found. Set ANTHROPIC_API_KEY or OPENAI_API_KEY, "
            "or pick one with --provider.",
            file=sys.stderr,
        )
        return 2

    spend = Budget(args.max_cost)
    failed = False
    for name in names:
        try:
            provider = _make_provider(name, args.model)
        except Exception as e:
            print(f"\n{name}: could not start: {type(e).__name__}: {e}")
            failed = True
            continue
        options: dict[str, Any] = {}
        if name == "anthropic" and args.effort:
            options["output_config"] = {"effort": args.effort}
        config = SmokeConfig(
            batch=args.batch, batch_timeout=args.batch_timeout, call_options=options
        )
        results = await run_checks(provider, config, spend)
        _print_report(name, getattr(provider, "default_model", "?"), results)
        failed = failed or any(r.status == FAIL for r in results)

    print(f"\nTotal: ${spend.spent_usd:.4f} (cap ${spend.max_cost_usd:.2f})")
    print("Some checks FAILED." if failed else "All checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
