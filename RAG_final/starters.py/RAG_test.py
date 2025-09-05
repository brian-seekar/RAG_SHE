#ensure you have a document (csv) in the data folder to test the RAG model
#ensure you have the necessary directories created to run the code (data which stores the .csv file)
#ensure you have an openai api key to test the RAG model (https://platform.openai.com/api-keys) and store in the .env file
#ensure you have the necessary libraries installed to run the code (pandas, openai, llama_index)

import os
import pandas as pd
import openai
from dotenv import load_dotenv
from llama_index.core import (
    VectorStoreIndex, StorageContext, Settings, Document
)
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.storage.index_store import SimpleIndexStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.core.tools import QueryEngineTool
from llama_index.core.agent import ReActAgent


# Load API key
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai.api_key = OPENAI_API_KEY
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY


# Ensure directories exist
os.makedirs("index", exist_ok=True)

def process_csv_files(directory):
    """Reads CSV files and converts them into structured documents."""
    documents = []
    for filename in os.listdir(directory):
        if filename.endswith('.csv'):
            file_path = os.path.join(directory, filename)
            df = pd.read_csv(file_path)
            if df.empty:
                continue
            text_content = "\n".join([f"{col}: {row[col]}" for index, row in df.iterrows() for col in df.columns])
            documents.append(Document(text=f"File: {filename}\n{text_content}"))
    return documents

if not OPENAI_API_KEY:
    raise ValueError("OpenAI API key is not set")

docstore = SimpleDocumentStore()
index_store = SimpleIndexStore()
storage_context = StorageContext.from_defaults(docstore=docstore, index_store=index_store)

if os.path.exists("index/index_store.json"):
    index = VectorStoreIndex.from_vector_store(storage_context)
else:
    documents = process_csv_files("data")
    if not documents:
        raise ValueError("No valid CSV files found in 'data' directory")
    index = VectorStoreIndex.from_documents(documents, storage_context=storage_context, show_progress=True)
    storage_context.persist(persist_dir="index")


query_engine = index.as_query_engine()
query_tool = QueryEngineTool.from_defaults(query_engine=query_engine, name="BusinessDataQuery")


Settings.llm = OpenAI(model="gpt-4", temperature=0)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-ada-002")

agent = ReActAgent.from_tools([query_tool], llm=Settings.llm, verbose=True)


while True:
    user_input = input("\nYou: ")
    if user_input.lower() == "exit":
        print("[INFO] Exiting chatbot. Goodbye!")
        break
    
    print("[INFO] Querying the chatbot...")
    response = agent.query(user_input)
    print("\nBot:", response)

#Find details of the multi_passage_answer_questions.csv file
# What framework was chosen to execute the RAG process and what alternatives were considered?
# Which large language models and vector databases were shortlisted for this project?
# What are the risk classifications for AI?