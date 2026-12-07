# Structured output

`complete_structured()` returns a validated Pydantic object instead of text. Requires `pip install "catena-ai[structured]"`.

```python
from datetime import date

from pydantic import BaseModel

from catena import Message


class Invoice(BaseModel):
    """An invoice extracted from text."""

    company: str
    amount: float
    due_date: date


result = await provider.complete_structured(
    [Message.user(f"Extract the invoice: {text}")],
    schema=Invoice,
    retries=2,
)

result.output.amount     # 1200.5
result.output.due_date   # datetime.date(2026, 10, 1)
result.attempts          # how many calls it took
result.usage.cost_usd    # total across all attempts
```

If the output doesn't validate, the model gets its own answer back with the validation error and tries again, up to `retries` more times. After that, [`StructuredOutputError`](../reference/structured.md#catena.structured.StructuredOutputError) is raised; its `raw_output` and `usage` say what the model last sent and what the attempts cost.

How it works depends on the provider: OpenAI and Anthropic are asked to call a tool whose parameters are your model's schema; `llm` models use their own schema support when their plugin has it.

## Output that isn't an object

For a bare list or value, use a `RootModel`:

```python
from pydantic import RootModel


class Tags(RootModel[list[str]]):
    pass


result = await provider.complete_structured(messages, schema=Tags)
result.output.root   # ["billing", "urgent"]
```

## Tips

- The class docstring and field descriptions (`Field(description=...)`) are shown to the model; use them to explain what you want.
- Other keyword arguments, such as `system=` or `model=`, are passed to `complete()`. `tools` and `tool_choice` are not allowed, since structured output sets them itself.
