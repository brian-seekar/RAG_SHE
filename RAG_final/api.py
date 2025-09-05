import uuid
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
from contextlib import asynccontextmanager


from app.chat import agent, save_chat, init_chat_table
from app.db import get_chat_history
from app.risk import check_for_risks

# --- State Management ---
# A dictionary to hold the chat history for each session in memory.
# This allows the agent to have context for different users simultaneously.
# The key is the session_id and the value is the LlamaIndex chat history object.
session_histories: Dict[str, List[Any]] = {}

# --- Application Lifecycle Management ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("API is starting up...")
    try:
        init_chat_table()
        print("API startup complete.")
    except Exception as e:
        print(f"Failed to initialize chat table: {e}")
        raise e
    
    yield
    
    # Shutdown (cleanup if needed)
    print("API shutting down...")

# --- FastAPI Application ---
app = FastAPI(
    title="Therapy Chatbot API",
    description="A trauma-informed therapy chatbot with RAG pipeline.",
    version="1.0.0",
    lifespan=lifespan
)

# --- Pydantic Models for API Data Validation ---
class ChatRequest(BaseModel):
    message: str
    # Session ID is now optional. The client can send it to continue a conversation.
    # If it's None, we'll start a new session.
    session_id: str | None = None

class ChatResponse(BaseModel):
    response: str
    session_id: str

class HealthResponse(BaseModel):
    status: str
    message: str

# --- API Endpoints ---
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint for monitoring."""
    return HealthResponse(status="healthy", message="Therapy chatbot API is running")

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    Main endpoint for chatting with the bot.
    It manages session state and agent memory.
    """
    try:
        # 1. Determine the session ID
        session_id = request.session_id or str(uuid.uuid4())

        # 2. Check for risk keywords first
        risk_flag, risk_msg = check_for_risks(request.message)
        if risk_flag:
            response_text = risk_msg
            try:
                save_chat(session_id, request.message, response_text)
            except Exception as e:
                print(f"Failed to save risk response to database: {e}")
                # Continue anyway - we still want to return the risk response
            return ChatResponse(response=response_text, session_id=session_id)

        # 3. Retrieve this session's chat history from our in-memory store
        # If the session is new, it will default to an empty list.
        chat_history = session_histories.get(session_id, [])

        # 4. CRITICAL: Set the agent's memory to this session's history
        # This ensures that the agent's context is specific to the current user.
        # 4. Reset agent and restore chat history
        agent.reset()
        if chat_history:
            agent.chat_history.extend(chat_history)

        # 5. Get the response from the agent
        response_obj = agent.chat(request.message)
        response_text = str(response_obj)

        # 6. Save the updated chat history back to our in-memory store
        session_histories[session_id] = list(agent.chat_history)

        # 7. Save the interaction to the persistent database
        try:
            save_chat(session_id, request.message, response_text)
        except Exception as e:
            print(f"Failed to save chat to database: {e}")
            # Continue anyway - we still want to return the response

        # 8. Return the response and session_id to the client
        return ChatResponse(response=response_text, session_id=session_id)
    
    except Exception as e:
        print(f"Error in chat endpoint: {e}")
        # Generate a session_id if we don't have one
        fallback_session_id = request.session_id or str(uuid.uuid4())
        raise HTTPException(
            status_code=500,
            detail="I'm sorry, I'm having technical difficulties right now. Please try again."
        )

@app.get("/history/{session_id}")
async def history_endpoint(session_id: str):
    """
    Endpoint to retrieve the chat history for a given session from the database.
    """
    try:
        history = get_chat_history(session_id)
        return {"session_id": session_id, "history": history}
    except Exception as e:
        print(f"Error retrieving chat history: {e}")
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve chat history"
        )

@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    """
    Endpoint to clear a session's in-memory chat history.
    This doesn't delete from the persistent database.
    """
    if session_id in session_histories:
        del session_histories[session_id]
        return {"message": f"Session {session_id} cleared from memory"}
    else:
        return {"message": f"Session {session_id} not found in memory"}

# Above my paygrade (i'm unemployed)
# "Mostly" Claude (full transparency)