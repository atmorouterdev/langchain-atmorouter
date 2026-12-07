# langchain-atmorouter

LangChain integration for [AtmoRouter](https://atmorouter.dev). It provides `ChatAtmoRouter`, a chat model built on `langchain_openai.BaseChatOpenAI` that talks to the AtmoRouter OpenAI-compatible API at `https://atmorouter.dev/v1`.

Because the class subclasses `BaseChatOpenAI`, everything that works with `ChatOpenAI` (streaming, async, tool calling, structured output, LCEL) works here too. The differences are the defaults: the base URL, the API key environment variable, and that requests always use the Chat Completions API unless you set `use_responses_api=True`.

## Installation

```bash
pip install langchain-atmorouter
```

Requires Python >= 3.11, `langchain-core>=1.0,<2.0` and `langchain-openai>=1.1,<2.0`.

## Setup

1. Create an API key at https://atmorouter.dev (docs: https://atmorouter.dev/docs).
2. Export it:

```bash
export ATMOROUTER_API_KEY="..."
```

The key can also be passed as `api_key=...` or `atmorouter_api_key=...`. `OPENAI_API_KEY` is never read, so an unrelated OpenAI key is not sent to AtmoRouter by mistake. If no key is found the model raises a `ValueError` at construction.

## Quickstart

```python
from langchain_atmorouter import ChatAtmoRouter

model = ChatAtmoRouter(model="zai/glm-5.4", max_tokens=400)
reply = model.invoke(
    [
        ("system", "You are a concise assistant."),
        ("human", "Explain what a LangChain chat model is in one sentence."),
    ]
)
print(reply.content)
print(reply.usage_metadata)
```

## Streaming

```python
model = ChatAtmoRouter(model="zai/glm-5.4", max_tokens=400)
for chunk in model.stream("Write a two-line poem about Surabaya."):
    print(chunk.content, end="", flush=True)
print()
```

`stream_usage` is on by default, so token usage is attached to the final chunk.

## Async

```python
reply = await model.ainvoke("Say hello in Indonesian.")

async for chunk in model.astream("Write a two-line poem about Surabaya."):
    print(chunk.content, end="", flush=True)
```

## Tool calling

```python
from langchain_core.tools import tool
from langchain_atmorouter import ChatAtmoRouter

@tool
def get_weather(city: str) -> str:
    """Return the current weather for a city."""
    return f"It is sunny and 31 C in {city}."

model = ChatAtmoRouter(model="grok/grok-4.6", max_tokens=400).bind_tools([get_weather])
msg = model.invoke("What's the weather in Jakarta?")
for call in msg.tool_calls:
    print(call["name"], call["args"], "->", get_weather.invoke(call["args"]))
```

## Structured output

```python
from pydantic import BaseModel, Field
from langchain_atmorouter import ChatAtmoRouter

class Person(BaseModel):
    name: str = Field(description="The person's name")
    age: int = Field(description="Age in years")

model = ChatAtmoRouter(model="zai/glm-5.4", max_tokens=400)
extractor = model.with_structured_output(Person)
print(extractor.invoke("Budi is 31 years old and lives in Surabaya."))
```

`with_structured_output` defaults to `method="function_calling"` (tool calling), which works on the widest range of models. `method="json_schema"` and `method="json_mode"` are available for models that support them.

## LCEL chain

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_atmorouter import ChatAtmoRouter

prompt = ChatPromptTemplate.from_messages(
    [("system", "Translate the user's text to {language}."), ("human", "{text}")]
)
chain = prompt | ChatAtmoRouter(model="ds/deepseek-flash", max_tokens=400) | StrOutputParser()
print(chain.invoke({"language": "Indonesian", "text": "Good morning, how are you?"}))
```

## Choosing a model

Model IDs use the `prefix/name` form shown in the catalog at https://atmorouter.dev/models, for example `zai/glm-5.4`, `grok/grok-4.6` and `ds/deepseek-flash`. Pass the ID as `model=`; the default is `zai/glm-5.4`.

## Configuration

| Parameter | Default | Description |
| --- | --- | --- |
| `model` | `"zai/glm-5.4"` | AtmoRouter model ID. |
| `api_key` | env `ATMOROUTER_API_KEY` | API key. Also accepted as `atmorouter_api_key=`. |
| `base_url` | env `ATMOROUTER_API_BASE`, then `https://atmorouter.dev/v1` | API base URL. |
| `temperature` | model default | Sampling temperature. |
| `max_tokens` | model default | Maximum tokens to generate. Reasoning models can spend tokens before answering, so leave room (e.g. 400). |
| `timeout` | `None` | Request timeout in seconds. |
| `max_retries` | openai client default | Retries on failed requests. |
| `model_kwargs` | `{}` | Extra parameters passed to the API. |

Other `BaseChatOpenAI` fields are available as well.

## Development

```bash
git clone https://github.com/atmorouterdev/langchain-atmorouter
cd langchain-atmorouter
pip install -e '.[dev]'

pytest -q          # unit tests, no network
pytest -m live     # calls the real API; needs ATMOROUTER_API_KEY
```

## Links

- AtmoRouter: https://atmorouter.dev
- Docs: https://atmorouter.dev/docs
- Model catalog: https://atmorouter.dev/models
- Source: https://github.com/atmorouterdev/langchain-atmorouter

## License

MIT
