"""A prompt | model | parser chain (LCEL)."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from langchain_atmorouter import ChatAtmoRouter

prompt = ChatPromptTemplate.from_messages(
    [("system", "Translate the user's text to {language}."), ("human", "{text}")]
)
chain = prompt | ChatAtmoRouter(model="ds/deepseek-flash", max_tokens=400) | StrOutputParser()
print(chain.invoke({"language": "Indonesian", "text": "Good morning, how are you?"}))
