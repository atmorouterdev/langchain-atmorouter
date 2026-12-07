"""Streaming tokens as they arrive."""

from langchain_atmorouter import ChatAtmoRouter

model = ChatAtmoRouter(model="zai/glm-5.4", max_tokens=400)
for chunk in model.stream("Write a two-line poem about Surabaya."):
    print(chunk.content, end="", flush=True)
print()
