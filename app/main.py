
from fastapi import FastAPI, HTTPException
from google import genai

from app.constants import SYSTEM_PROMPT
from app.model import ChatRequest, ChatResponse
from app.config import GEMINI_API_KEY
from app.rag.retrieval import search_similar_chunks


# --------------------------------------------------
# FastAPI Application
# --------------------------------------------------

app = FastAPI(
    title="Enterprise AI Assistant",
    description="AI Assistant powered by Gemini and RAG",
    version="1.0.0"
)


# --------------------------------------------------
# Gemini Client Configuration
# --------------------------------------------------

client = genai.Client(
    api_key=GEMINI_API_KEY
)

GEMINI_MODEL = "gemini-3.5-flash-lite"

print("Gemini connection initialized successfully.")


# --------------------------------------------------
# Conversation Memory
# --------------------------------------------------

conversation_memory = {}

MAX_HISTORY_MESSAGES = 10


# --------------------------------------------------
# Chat Endpoint
# --------------------------------------------------

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):

    try:

       # 1.1 Retrieve relevant document chunks
        retrieved_results = search_similar_chunks(
            request.message,
            top_k=3
        )

        # 1.2 Print retrieval distances for evaluation
        for index, result in enumerate(retrieved_results, start=1):
            print(f"Result {index} - Distance: {result['distance']}")

        # 1.3 Extract document context
        if retrieved_results:

            context = "\n\n".join(
                result["text"]
                for result in retrieved_results
            )

        else:

            context = "No relevant information was found in the provided documents."

        # 1.4 Display retrieval status
        if retrieved_results:
            print(f"Retrieved {len(retrieved_results)} relevant chunks.")
        else:
            print("No relevant document chunks found.")
        # 2 Get conversation history
        history = conversation_memory.get(
            request.conversation_id,
            []
        )

        # 3. Keep recent conversation history
        recent_history = history[-MAX_HISTORY_MESSAGES:]

        # 5. Format conversation history
        history_context = "\n".join(
            [
                f"{message['role']}: {message['content']}"
                for message in recent_history
            ]
        )

        # 6. Construct final RAG prompt
        final_prompt = f"""
            {SYSTEM_PROMPT}

            Previous Conversation:
            {history_context}

            Relevant Context from Documents:
            {context}

            Current User Question:
            {request.message}

            Instructions:
            - Answer using the provided document context.
            - Use conversation history only to understand the current question.
            - Do not invent information.
            - If the answer is not available in the document context,
              clearly state that you don't know.
            - Provide a clear and helpful answer.
        """

        # 7. Call Gemini API
        model_response = client.interactions.create(
            model=GEMINI_MODEL,
            input=final_prompt
        )

        # 8. Extract generated response
        assistant_message = model_response.output_text

        # 9. Update conversation memory
        history.append({
            "role": "user",
            "content": request.message
        })

        history.append({
            "role": "assistant",
            "content": assistant_message
        })

        # 10. Limit stored history
        conversation_memory[request.conversation_id] = (
            history[-MAX_HISTORY_MESSAGES:]
        )

        # 11. Return response
        return ChatResponse(
            response=assistant_message
        )

    except Exception as e:

        print(f"Chat endpoint error: {str(e)}")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your request."
        )
