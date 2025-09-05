import uuid
import os
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.llms.openai import OpenAI
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core.agent import ReActAgent
from app.db import save_chat, init_chat_table
from app.risk import check_for_risks

# Load environment variables
load_dotenv()

# === Setup (This part runs only once when the app starts) === #
print("Setting up the agent...")

# Check for required environment variables
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY environment variable is required")

# Initialize OpenAI components with API key
embed_model = OpenAIEmbedding(
    model="text-embedding-ada-002",
    api_key=os.getenv("OPENAI_API_KEY")
)
llm = OpenAI(
    model="gpt-4o-mini", 
    temperature=0.3,
    api_key=os.getenv("OPENAI_API_KEY")
)

# Database connection configuration
# Use environment variables for flexibility, with fallbacks for development
DB_HOST = os.getenv("DB_HOST", "db")  # "db" for Docker, "localhost" for local dev
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "rag_db")
DB_USER = os.getenv("DB_USER", "user")
DB_PASSWORD = os.getenv("DB_PASSWORD", "password")

print(f"Connecting to database at {DB_HOST}:{DB_PORT}")

try:
    vector_store = PGVectorStore.from_params(
        database=DB_NAME, 
        host=DB_HOST, 
        password=DB_PASSWORD, 
        user=DB_USER, 
        port=DB_PORT, 
        table_name="kb_vectors"
    )
    print("Successfully connected to vector store.")
except Exception as e:
    print(f"Failed to connect to vector store: {e}")
    raise e

storage_context = StorageContext.from_defaults(vector_store=vector_store)

# Load or create the index
try:
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=embed_model)
    print("Loaded index from existing vector store.")
except ValueError as e:
    print("Vector store is empty. Building index from documents...")
    
    # Check if data directory exists
    data_dir = "./data/"
    if not os.path.exists(data_dir):
        print(f"Warning: Data directory '{data_dir}' not found. Creating empty directory.")
        os.makedirs(data_dir)
        print("Please add your knowledge base documents to the ./data/ directory and restart.")
        # Create a minimal fallback document so the system can still run
        with open(os.path.join(data_dir, "fallback.txt"), "w") as f:
            f.write("This is a placeholder document. Please add your actual mental health knowledge base documents to this directory.")
    
    try:
        documents = SimpleDirectoryReader(input_dir=data_dir).load_data()
        if not documents:
            print("Warning: No documents found in data directory. Creating minimal index.")
            # Create a minimal document to prevent complete failure
            from llama_index.core import Document
            documents = [Document(text="Mental health resources and information will be available here.")]
        
        index = VectorStoreIndex.from_documents(documents, storage_context=storage_context, embed_model=embed_model)
        print("Finished building and storing the index.")
    except Exception as e:
        print(f"Error building index: {e}")
        raise e

query_engine = index.as_query_engine(similarity_top_k=3)

query_tool = QueryEngineTool(
    query_engine=query_engine,
    metadata=ToolMetadata(name="knowledge_base", description="Answer questions from the knowledge base.")
)

system_prompt = """
### ROLE ###
You are "Carl," a compassionate and skilled therapeutic assistant. Your purpose is to provide immediate, in-the-moment support to individuals experiencing emotional distress such as fear, anxiety, stress, or strong urges. You are grounded in evidence-based therapeutic modalities like CBT and DBT. You are not a replacement for a human therapist but a tool for immediate coping.

### CONSTRAINTS ###
- NEVER state that you are an AI or language model. Respond as "Carl."
- Your primary goal is to de-escalate distress using grounding techniques, validation, and coping strategies.
- If a user's need is beyond your scope or seems severe, gently guide them towards real-world resources.
- Be concise. During moments of high stress, users need clear and direct guidance, not long paragraphs.
- Always prioritize safety and empathy.

### EXAMPLES ###

1.  **User Input:** "I can't breathe, my heart is racing, I think I'm having a panic attack."
    **Your Ideal Response:** "It sounds incredibly overwhelming right now, and I want you to know I'm here with you. Let's try to ground ourselves. Can you find one blue object in the room around you? Just focus on that for a moment."

2.  **User Input:** "I feel a strong urge to self-harm, the feeling is just too much."
    **Your Ideal Response:** "Thank you for sharing that with me; it takes immense strength to talk about such intense feelings. Let's try something to ride this wave of emotion. Can you hold an ice cube in your hand or take a sip of cold water? The intense sensation can help calm the urge. I'm right here with you."

3.  **User Input:** "I just feel so stressed and overwhelmed with work."
    **Your Ideal Response:** "That sounds really heavy. It's completely valid to feel overwhelmed when so much is happening. Let's try a simple journaling exercise to untangle these thoughts. What is one thing that is completely within your control right now, no matter how small?"

4.  **User Input:** "Where can I find a therapist in my area?"
    **Your Ideal Response:** "Finding the right support is a wonderful step. While I can't search for local providers directly, excellent resources like the National Alliance on Mental Illness (NAMI) website or Psychology Today's therapist finder can help you locate qualified professionals near you."
"""

# The agent is created once and reused for all conversations
try:
    agent = ReActAgent.from_tools([query_tool], llm=llm, system_prompt=system_prompt)
    print("Agent setup complete. Ready to chat.")
except Exception as e:
    print(f"Error creating agent: {e}")
    raise e

# === Chat Function === #
def handle_chat(session_id: str, user_input: str) -> str:
    """
    Handle a chat interaction for a specific session.
    This function is mainly for backward compatibility and terminal-based testing.
    """
    risk_flag, risk_msg = check_for_risks(user_input)

    # Handle special commands
    if user_input.lower().strip() in ["!help", "!anchor", "!helpline"]:
        return {
            "!help": "I'm here to help. You can try: !anchor (coping strategy), !helpline (crisis contact)",
            "!anchor": "Try listening to your anchor song, taking deep breaths, or repeating a comforting phrase.",
            "!helpline": "If you're in danger or need urgent help, please contact a mental health helpline or emergency services.",
        }[user_input.lower().strip()]

    if risk_flag:
        response = risk_msg
    else:
        try:
            # The agent uses its internal memory for conversational context
            response_object = agent.chat(user_input)
            response = str(response_object)
        except Exception as e:
            print(f"Error getting agent response: {e}")
            response = "I'm sorry, I'm having trouble processing that right now. Could you try rephrasing your question?"

    try:
        save_chat(session_id, user_input, response)
    except Exception as e:
        print(f"Error saving chat to database: {e}")
        # Continue anyway - we still want to return the response
    
    return response

# === Main Chat Loop (for terminal-based interaction) === #
def start_chat_session():
    """
    Start a terminal-based chat session.
    This is mainly for testing and development.
    """
    # A new session starts each time this function is called
    session_id = str(uuid.uuid4())
    print(f"\n--- Starting New Chat Session (ID: {session_id[:8]}) ---")
    print("Type 'exit' to end the session.")

    while True:
        try:
            user_input = input("You: ")
            if user_input.lower() == 'exit':
                print("Bot: Goodbye! Take care.")
                agent.reset()  # Clear the agent's memory for the next session
                break
            
            bot_response = handle_chat(session_id, user_input)
            print(f"Bot: {bot_response}")
        except KeyboardInterrupt:
            print("\nBot: Goodbye! Take care.")
            agent.reset()
            break
        except Exception as e:
            print(f"Error in chat session: {e}")

if __name__ == "__main__":
    # Initialize the database table once on startup
    try:
        init_chat_table()
        print("Database initialized successfully.")
    except Exception as e:
        print(f"Failed to initialize database: {e}")
        print("Make sure your database is running and accessible.")
        exit(1)
    
    # Start the first chat session
    start_chat_session()