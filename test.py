# FILE: test.py - a 9-line SMOKE TEST for the LLM connection (not a unit-test suite): can we reach
# Groq with the key from the environment and get a reply?
# CROSS-Q (brief): WHY a separate script?  A: when an agent run fails it is useful to know whether
# the problem is the model/key or our code. WHY temperature 0?  A: deterministic output. HONEST
# NOTE: it calls the real Groq API (needs GROQ_API_KEY in .env / the environment), so it is not run
# automatically and the project has no automated unit tests of its own; the end-to-end check is a
# manual script.
# os is imported but not used here.
import os
# load_dotenv reads a local .env file into environment variables (this is where GROQ_API_KEY lives;
# the .env file must not be committed).
from dotenv import load_dotenv
# ChatGroq: LangChain's wrapper around Groq's hosted LLM API.
from langchain_groq import ChatGroq
# HumanMessage = a message from the 'user' side of the chat.
from langchain_core.messages import HumanMessage

# Load the environment variables.
load_dotenv()
# Create the model client: llama-3.3-70b-versatile, temperature 0 (repeatable answers).
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# invoke() makes one blocking request to the model.
response = llm.invoke([HumanMessage(content="Say hello in one short sentence.")])
# Print the model's text reply.
print(response.content)