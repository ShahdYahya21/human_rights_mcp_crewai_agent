# Human Rights Question Answering Assistant (Pattern 1)

You’re building a **Human Rights Question Answering Assistant**.

The assistant answers questions like:
- “What does ICCPR say about freedom of expression?”
- “Is censorship allowed under international law?”

It must answer using **trusted legal sources** (treaties, UN documents) with **citations**.

Here is a video of the application : https://drive.google.com/file/d/15CmBMatA_gqv-Gzvst-vsq4f7eP_pxPM/view?usp=sharing

---

## Pattern 1 Architecture

It follows **Pattern 1**:

1. **RAG app (Retriever)**
2. **Agent in front of it (Writer/Reasoner)**
3. **Wrap agent as MCP tool**
4. **Run it as MCP server**
5. **Use it from a UI (Streamlit)**
<img width="856" height="404" alt="image" src="https://github.com/user-attachments/assets/a188c1f4-ac4a-4276-b925-f8786430f555" />


---

## 1) 📚 Retriever (RAG) — `human_rights_rag.py`

### What it does
- Reads a CSV that has `URL`, `Title`
- Downloads each webpage
- Cleans it (removes menus/headers/noise)
- Splits into chunks
- Embeds chunks using `sentence-transformers`
- Saves FAISS index (`index.faiss`) + `corpus.json`

### Then when asked a question
- Uses FAISS to retrieve the best chunks and it returns:
  - top sources (text chunks)
  - their title/url
  - similarity score

So `human_rights_rag.py` is a **knowledge base + search engine**.

---

## 2) 🧠 Agent layer (in front of retriever) — Agent Server

### What the agent does
- Calls retriever MCP tool: `rag_ask(use_llm=False)`
- Receives evidence (sources + text chunks)
- Uses an LLM (GitHub Models / OpenAI) to:
  - write a short answer
  - produce citations
- Returns output to the UI

This agent is what makes it **“Agentic”** because it performs **multi-step reasoning**:
**retrieve → synthesize**

---

## 3) 🧰 MCP tool wrapping

Inside the MCP server, we exposed a tool like:

- `agent_ask(question, k)`

This tool is callable by:
- Streamlit UI
- Claude Desktop
- Cursor
- any MCP client

So now the agent is not just a script — it’s a **service**.

---

## 4) 🌐 MCP Server — `server.py`

This is the “entry point” that runs your agent as a server:

- Host: `0.0.0.0`
- Port: `8001`
- Endpoint: `/mcp`

So after run:

```bash
python server.py
```
you have a live MCP server:

http://127.0.0.1:8001/mcp

---
## 5) 🖥️ Frontend (UI) — Streamlit `agent_mcp_server.py`

This is the user interface.

### What it does
- Input question
- Press **Ask**
- Calls MCP `agent_ask`
- Displays:
  - **ANSWER**
  - **CITATIONS**
  - **SOURCES**

So the UI doesn’t do any RAG/LLM itself — it is just a **client**.

---

## ✅ Complete system flow (one line)

**User → Streamlit UI → MCP Agent (`agent_ask`) → MCP Retriever (`rag_ask`) → evidence → LLM synthesize → Answer + citations → UI**

___

### ✅ How it benefits the end user
- **Get answers fast:** You can ask a question in normal language and get a clear reply quickly.  
- **Trust what you read:** The assistant shows citations from official treaties and UN documents, so you can double-check the source.  
- **Save time reading long documents:** Instead of digging through pages of legal text, it points you to the most relevant part.  
- **Same format every time:** Results are always organized as **Answer + Citations + Sources**, so it’s easy to follow.  
- **Great for learning:** Helpful for students, journalists, NGOs, and anyone trying to understand how human rights law applies.  

---

### 💼 Business benefits for companies / organizations
- **Less pressure on experts:** Legal/compliance teams spend less time answering the same questions again and again.  
- **Quicker decisions:** Teams can confirm what key treaties say before publishing, acting, or making policy changes.  
- **Lower risk:** It helps highlight important limits and responsibilities (like when restrictions are allowed), reducing mistakes.  
- **Works at scale:** One assistant can support many users 24/7 without extra staffing.  
- **Easy to review:** Citations make answers easy to verify, document, and include in reports.  
- **Ready to plug in:** Because it uses MCP, it can later connect to tools like **Cursor**, **Claude Desktop**, or internal apps.

---

### ⚠️ Current limitations and drawbacks

- **Sometimes it can be slow:** If the retriever server is busy or the LLM is rate-limited, the app may take longer to respond or even time out.  
- **Not every webpage is clean:** Some legal pages include menus, headers, or extra text. We remove most of it, but a little noise can still remain.  
- **It only knows what you give it:** If a treaty or article is not included in your CSV dataset, the assistant may not find it and will respond with “Not sure.”  
- **Articles can be split:** Long articles may get divided into chunks, so the model might retrieve part of the text instead of the full section.  
- **Retrieval isn’t perfect:** Semantic search usually works well, but in rare cases it might miss the exact wording and return a less relevant chunk.  
- **Not legal advice:** This tool is meant for research and learning. For serious legal decisions, a human expert should still review the result.  
- **Needs maintenance:** If source websites change, you may need to rebuild the index (`rag_out/`). Also, keeping content up to date requires re-scraping and re-indexing occasionally.  



