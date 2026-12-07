"""Basic chat call. Needs ATMOROUTER_API_KEY in the environment."""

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
