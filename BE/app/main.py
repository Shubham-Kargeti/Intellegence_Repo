from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.services.repo_service import clone_repo
from app.services.loader_service import load_and_split
from app.services.vector_service import create_vector_store
from app.services.qa_service import create_qa_chain

app = FastAPI(title="Repo Intelligence Agent")

# Global runtime state (POC only)
vector_store_global = None
qa_chain_global = None


class RepoRequest(BaseModel):
    repo_url: str


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def health():
    return {"status": "Repo Intelligence Agent Running"}


@app.post("/repo/analyze")
def analyze_repo(request: RepoRequest):
    global vector_store_global, qa_chain_global

    try:
        # 1️⃣ Clone repo
        repo_path = clone_repo(request.repo_url)

        # 2️⃣ Load & split documents
        documents = load_and_split(repo_path)

        if not documents:
            raise HTTPException(status_code=400, detail="No valid source files found.")

        # 3️⃣ Create vector store
        vector_store_global = create_vector_store(documents)

        # 4️⃣ Create QA chain
        qa_chain_global = create_qa_chain(vector_store_global)

        return {
            "message": "Repository indexed successfully",
            "documents_indexed": len(documents)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/repo/ask")
def ask_question(request: QuestionRequest):
    global qa_chain_global

    if not qa_chain_global:
        raise HTTPException(
            status_code=400,
            detail="Repository not indexed yet. Call /repo/analyze first."
        )

    try:
        # LangChain 1.x runnable returns plain string
        answer = qa_chain_global.invoke(request.question)

        return {
            "answer": answer
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
