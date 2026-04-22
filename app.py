import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.chat_message_histories import RedisChatMessageHistory
from langchain_community.vectorstores import Chroma

# ==============================
#  SET YOUR OPENAI API KEY
# ==============================
os.environ["OPENAI_API_KEY"] = "your_openai_api_key_here"

# ==============================
#  LLM SETUP
# ==============================
llm = ChatOpenAI(
    model="gpt-4o-mini",   # fast + cheap
    temperature=0
)

# =============================
#  REDIS CHAT MEMORY
# ==============================
chat_history = RedisChatMessageHistory(
    session_id="user_1",
    url="redis://localhost:6379"
)

# ==============================
#  VECTOR DATABASE (CHROMA)
# ==============================
embedding = OpenAIEmbeddings()

vector_db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedding
)

print(" Chatbot started! Type 'exit' to stop\n")

# ==============================
#  CHAT LOOP
# ==============================
while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print(" Goodbye!")
        break

    # ==============================
    #  SAVE IMPORTANT INFO (LONG TERM MEMORY)
    # ==============================
    if "my name is" in user_input.lower():
        vector_db.add_texts([user_input])

    # ==============================
    #  RETRIEVE FROM VECTOR DB
    # ==============================
    docs = vector_db.similarity_search(user_input, k=2)
    context = "\n".join([doc.page_content for doc in docs])

    # ==============================
    #  GET CHAT HISTORY (REDIS)
    # ==============================
    history_messages = chat_history.messages

    # ==============================
    #  FINAL PROMPT
    # ==============================
    full_prompt = f"""
Use the context if relevant.

Context:
{context}

User: {user_input}
"""

    messages = history_messages + [HumanMessage(content=full_prompt)]

    # ==============================
    #  LLM RESPONSE
    # ==============================
    response = llm.invoke(messages)

    # ==============================
    #  SAVE TO REDIS MEMORY
    # ==============================
    chat_history.add_user_message(user_input)
    chat_history.add_ai_message(response.content)

    # ==============================
    #  PRINT RESPONSE
    # ==============================
    print("Bot:", response.content)