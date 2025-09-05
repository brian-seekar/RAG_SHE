#prerequisites
pip install llama-index
pip install llama-index-vector-stores-chroma
pip install chromadb



# Setting up a docker container running Chroma(in terminal)
git clone git@github.com:chroma-core/chroma.git
docker-compose up -d --build

# Storing Embeddings using Chroma (Indexing)
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core import StorageContext

# Creating Chroma client and adding my data;
# Inside this will be the Loading steps & Embedding steps
import chromadb

remote_db = chromadb.HttpClient()
chroma_collection = remote_db.get_or_create_collection("psych_data")

embed_model = OpenAIEmbedding(model="text-embedding-ada-002")

documents = SimpleDirectoryReader('my_data').load_data()

vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex.from_documents(
    documents, storage_context=storage_context, embed_model=embed_model
)
query_engine = index.as_query_engine()


# Querying ft ChatGPT
query_engine = index.as_query_engine(llm=llm, similarity_top_k=3, text_qa_template=system_prompt)


# Setting up OpenAI
import os
load_dotenv()
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY


# Setting up the chatbot persona ? 
from llama_index.llms.openai import OpenAI
llm = OpenAI(model='gpt-4o-mini', temperature= )
system_prompt = """You are a... guided by... that uses evidence-based therapies to...""" 


# Setting up the "chat loop"
while True:
    text_input = input("User: ")
    if text_input == "exit":
        break
    response = await agent.run(text_input)
    print(f"Agent: {response}")


# Useful for answering natural language questions about 'my_data' i.e, the one I need.
# Context/ctx something something
response = query_engine.query("Some user query", ctx=ctx)
print(response)


# Docker = setting up vector db in docker container
# NOT cloning the entire chroma repo
# Agent stuff = ReActAgent
# Memory stuff = PostgreSQL using .pgvector extension
# Chat memory not the same as agent memory/context; something about statefulness

requirements.txt
Dockerfile
docker-compose.yaml

# agent vs query engine to avoid "response stiffness"
# Safety Features = multidimensional; 
# user safety ensured by quality chatbot output (accuracy, etc etc)
# user safety ensured by "real life" support systems (singular individuals such as a friend or a family member, community-based organizations, medical facilities, relevant helplines, other users*)
# user safety ensured by chatbot "awareness" (example scenario; chatbot detects that user spends "too long" chatting instead of "living"... issues of dependence)
# system prompting; ROLE-ASSIGNMENT, CONSTRAINT SETTING, N-SHOT PROMPTING
# issues of cultural competency and region specific resource information, maybe inside a json file.