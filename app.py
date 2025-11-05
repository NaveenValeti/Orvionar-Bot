from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.prompts import ChatPromptTemplate

# Load environment variables (.env should contain OPENAI_API_KEY)
load_dotenv()

app = FastAPI(title="Orvionar Bot")

# Initialize embeddings and load FAISS vectorstore
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.load_local("vectorstore", embeddings, allow_dangerous_deserialization=True)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Define the language model
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Define the system prompt
prompt = ChatPromptTemplate.from_template("""
You are Orvionar's helpful AI assistant.
Answer the user's question using only the information from the provided context.
If the answer is not in the context, reply with:
"I'm not sure based on available data."

Context:
{context}

Question:
{input}
""")

# Create the document and retrieval chain
document_chain = create_stuff_documents_chain(llm, prompt)
qa_chain = create_retrieval_chain(retriever, document_chain)

@app.post("/ask")
async def ask(request: Request):
    data = await request.json()
    question = data.get("question")

    if not question:
        return JSONResponse({"error": "Missing 'question' field"}, status_code=400)

    # Run the retrieval QA chain
    result = qa_chain.invoke({"input": question})

    # Handle possible output structures
    answer = (
        result.get("answer") or
        result.get("output_text") or
        result.get("result") or
        "I'm not sure based on available data."
    )

    return {"answer": answer}
