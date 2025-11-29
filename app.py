from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from agent import agent

app = FastAPI(title="CruizzAI Agentic RAG AI")

# Allow Vercel frontend domain
origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def index():
    return {"message": "CruizzAI Agent is live!"}

@app.post("/query")
async def query_endpoint(request: Request):
    data = await request.json()
    user_query = data.get("query", "")
    if not user_query:
        return JSONResponse({"error": "Query missing"}, status_code=400)
    response = agent(user_query)
    return JSONResponse({"answer": response})