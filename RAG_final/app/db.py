import psycopg2
import os
from typing import List, Tuple, Optional

# Database configuration with environment variable support
DB_CONFIG = {
    "dbname": os.getenv("DB_NAME", "rag_db"),
    "user": os.getenv("DB_USER", "user"),
    "password": os.getenv("DB_PASSWORD", "password"),
    "host": os.getenv("DB_HOST", "db"),  # Default to "db" for Docker, can be overridden
    "port": os.getenv("DB_PORT", "5432"),
}

def _execute(query: str, params: Optional[tuple] = None) -> None:
    """
    A private helper function to execute queries that don't return results.
    
    Args:
        query: SQL query string
        params: Query parameters tuple
    
    Raises:
        psycopg2.Error: If database operation fails
    """
    try:
        # The 'with' statement ensures the connection is always closed
        with psycopg2.connect(**DB_CONFIG) as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)
                # Commit is automatically handled by the 'with' statement
    except psycopg2.Error as e:
        # It's good practice to log errors and re-raise for the caller to handle
        print(f"Database error in _execute: {e}")
        raise e

def init_chat_table() -> None:
    """
    Initialize the chat history table if it doesn't exist.
    
    Raises:
        psycopg2.Error: If table creation fails
    """
    query = """
        CREATE TABLE IF NOT EXISTS chat_history (
            id SERIAL PRIMARY KEY,
            session_id UUID,
            user_input TEXT,
            bot_response TEXT,
            timestamp TIMESTAMPTZ DEFAULT NOW()
        );
        
        -- Create an index on session_id for faster queries
        CREATE INDEX IF NOT EXISTS idx_chat_history_session_id 
        ON chat_history (session_id);
    """
    try:
        _execute(query)
        print("Chat history table initialized successfully.")
    except psycopg2.Error as e:
        print(f"Failed to initialize chat history table: {e}")
        raise e

def save_chat(session_id: str, user_input: str, bot_response: str) -> None:
    """
    Save a chat interaction to the database.
    
    Args:
        session_id: Unique session identifier
        user_input: User's message
        bot_response: Bot's response
        
    Raises:
        psycopg2.Error: If save operation fails
    """
    query = """
        INSERT INTO chat_history (session_id, user_input, bot_response)
        VALUES (%s, %s, %s);
    """
    try:
        _execute(query, (session_id, user_input, bot_response))
    except psycopg2.Error as e:
        print(f"Failed to save chat: {e}")
        raise e

def get_chat_history(session_id: str) -> List[Tuple[str, str, str]]:
    """
    Retrieve chat history for a specific session.
    
    Args:
        session_id: Unique session identifier
        
    Returns:
        List of tuples containing (user_input, bot_response, timestamp)
        
    Raises:
        psycopg2.Error: If query fails
    """
    query = """
        SELECT user_input, bot_response, timestamp
        FROM chat_history
        WHERE session_id = %s
        ORDER BY timestamp ASC;
    """
    try:
        with psycopg2.connect(**DB_CONFIG) as conn:
            with conn.cursor() as cur:
                cur.execute(query, (session_id,))
                results = cur.fetchall()
                return results if results else []
    except psycopg2.Error as e:
        print(f"Database error retrieving chat history: {e}")
        raise e

def get_recent_sessions(limit: int = 10) -> List[Tuple[str, str]]:
    """
    Get recently active session IDs and their last activity timestamp.
    Useful for monitoring and cleanup.
    
    Args:
        limit: Maximum number of sessions to return
        
    Returns:
        List of tuples containing (session_id, last_timestamp)
    """
    query = """
        SELECT session_id, MAX(timestamp) as last_activity
        FROM chat_history
        GROUP BY session_id
        ORDER BY last_activity DESC
        LIMIT %s;
    """
    try:
        with psycopg2.connect(**DB_CONFIG) as conn:
            with conn.cursor() as cur:
                cur.execute(query, (limit,))
                results = cur.fetchall()
                return results if results else []
    except psycopg2.Error as e:
        print(f"Database error retrieving recent sessions: {e}")
        return []

def test_connection() -> bool:
    """
    Test database connectivity.
    
    Returns:
        True if connection successful, False otherwise
    """
    try:
        with psycopg2.connect(**DB_CONFIG) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
                result = cur.fetchone()
                return result[0] == 1
    except psycopg2.Error as e:
        print(f"Database connection test failed: {e}")
        return False

if __name__ == "__main__":
    """Test the database connection and setup when run directly."""
    print("Testing database connection...")
    print(f"Connecting to: {DB_CONFIG['user']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['dbname']}")
    
    if test_connection():
        print("✅ Database connection successful!")
        try:
            init_chat_table()
            print("✅ Chat table initialization successful!")
        except Exception as e:
            print(f"❌ Failed to initialize chat table: {e}")
    else:
        print("❌ Database connection failed!")
        print("Make sure your database is running and the connection parameters are correct.")

# Works. Probably.