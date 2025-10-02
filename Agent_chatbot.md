#1) Langchain Agent with tools
from langchain.agents import initialize_agent, load_tools
from langchain_groq import ChatGroq

# LLM
llm = ChatGroq(model="llama-3.1-8b-instant", api_key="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")

# Tools load
tools = load_tools(["llm-math"], llm=llm)

# Make Agent
agent = initialize_agent(tools, llm, agent="zero-shot-react-description", verbose=True)

# Run Agent
response = agent.invoke("Who is the Prime Minister of Pakistan? What is 25 * 4?")

print(response)

%pip install -U langchain-community

#2) Conversation with Memory
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain
from langchain_groq import ChatGroq

llm = ChatGroq(model="llama-3.1-8b-instant", api_key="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")

# Add Memory
memory = ConversationBufferMemory()

# Conversation Chain
conversation = ConversationChain(
    llm=llm,
    memory=memory,
    verbose=True
)

# Chat Test
print(conversation.invoke({"input": "Hello! My name is @MiN@ Bt."}))
print(conversation.invoke({"input": "What is my name?"}))

#3) Weather API integration
import requests
from langchain.tools import tool

# Making Custom tool 
@tool
def get_weather(city: str) -> str:
  """Get current weather for a given city."""
  url = f"http://wttr.in/{city}?format=3"
  return requests.get(url).text

# Test tool
print(get_weather("Lahore"))

from langchain_groq import ChatGroq

llm = ChatGroq(model="llama-3.1-8b-instant", api_key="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", streaming=True)

# Remove callback argument from invoke and iterate through the streamed response
response = llm.invoke("Write a short story about a robot and a human becoming friends.", stream=True)

for chunk in response:
  print(chunk) # Print the chunk to inspect its structure

  #5) LangChain Multi-Document QA
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq

# Load Multiple PDF's
loader = DirectoryLoader("sample_data/", glob="*.pdf", loader_cls=PyPDFLoader)
documents = loader.load()

# Split
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = splitter.split_documents(documents)

# Embeddings + VectorDB
embeddings =  HuggingFaceEmbeddings()
vectordb = Chroma.from_documents(chunks, embeddings, persist_directory="vectorstore_multi")
retriever = vectordb.as_retriever()

# LLM
llm = ChatGroq(model="llama-3.1-8b-instant")

# RAG Chain
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# Ask
query = "Summarize All documents in simple words."
print(qa_chain.invoke({"query": query}) ["result"])

%pip install chromadb

#8) LangChain Evaluation
from langchain.evaluation import load_evaluator
from langchain_groq import ChatGroq

llm = ChatGroq(model="llama-3.1-8b-instant", api_key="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")

evaluator = load_evaluator("labeled_criteria", criteria="correctness", llm=llm)

prediction = "The capital of Pakistan is Islamabad."
reference = "Islamabad is the capital of Pakistan."
# Add the input string, assuming the original question was "What is the capital of Pakistan?"
eval_result = evaluator.evaluate_strings(input="What is the capital of Pakistan?", prediction=prediction, reference=reference)

print(eval_result)
