"""Structured output into a Pydantic model."""

from pydantic import BaseModel, Field

from langchain_atmorouter import ChatAtmoRouter


class Person(BaseModel):
    name: str = Field(description="The person's name")
    age: int = Field(description="Age in years")


model = ChatAtmoRouter(model="zai/glm-5.4", max_tokens=400)
extractor = model.with_structured_output(Person)
print(extractor.invoke("Budi is 31 years old and lives in Surabaya."))
