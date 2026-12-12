from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import (
    BaseMessage, SystemMessage, HumanMessage, AIMessage)

load_dotenv("lang_chain_basics/.env")


llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.3)

history: list[BaseMessage] = [
    SystemMessage(content="You are a friendly teacher."),
    HumanMessage(content="My name is Ravi. What is an embedding?")]

reply = llm.invoke(history)      
print(reply.content)
print(reply.usage_metadata)      
history.append(reply)
history.append(HumanMessage(content="What is my name?"))
print(llm.invoke(history).content)

for m in history:
    print(m.type, "->", isinstance(m, BaseMessage))