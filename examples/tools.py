"""Tool calling with bind_tools."""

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
