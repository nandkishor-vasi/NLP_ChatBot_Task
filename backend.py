import os
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import uuid
from typing import Optional, Dict, List
import easyocr
from pdf2image import convert_from_bytes
from io import BytesIO
import PyPDF2

load_dotenv()

app = FastAPI(title="Context-Aware Chatbot Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7,
    max_tokens=600,
    api_key=os.getenv("GROQ_API_KEY")
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Use file content if provided."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

sessions: Dict[str, List[BaseMessage]] = {}

def process_txt(content: bytes) -> str:
    try:
        return content.decode("utf-8")
    except:
        return "[Unable to decode text file]"


def process_pdf(content: bytes) -> str:

    pdf_text = ""

    try:
        reader = PyPDF2.PdfReader(BytesIO(content))
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pdf_text += text
    except:
        pass

    if not pdf_text.strip():
        try:
            
            reader = easyocr.Reader(['en'])
            images = convert_from_bytes(content)

            ocr_text = ""
            for img in images:
                result = reader.readtext(img, detail=0)
                ocr_text += " ".join(result) + "\n"

            pdf_text = ocr_text if ocr_text.strip() else "[OCR failed]"
        except Exception as e:
            pdf_text = "[OCR processing failed]"

    if not pdf_text.strip():
        pdf_text = "[Unable to extract readable content from PDF]"

    return pdf_text


@app.post("/chat")
async def chat(
    message: str = Form(...),
    session_id: Optional[str] = Form(None),
    files: List[UploadFile] = File(default=[])
):
    session_id = session_id or str(uuid.uuid4())

    if session_id not in sessions:
        sessions[session_id] = []

    if not message.strip():
        return {"reply": "", "session_id": session_id}

    history = sessions[session_id]

    file_content = ""

    for file in files:
        content = await file.read()

        try:
            if file.filename.endswith(".txt"):
                text = process_txt(content)

            elif file.filename.endswith(".pdf"):
                text = process_pdf(content)

            else:
                text = "[Unsupported file type]"

            file_content += f"\n\nFile: {file.filename}\n{text}"

        except Exception as e:
            file_content += f"\n[Error reading {file.filename}]"

    print("FILE CONTENT PREVIEW:", file_content[:300])

    final_input = message

    if file_content.strip():
        final_input = f"""
User message:
{message}

File content:
{file_content}
"""

    print("GROQ CALLED")

    chain = prompt | llm
    response = chain.invoke({
        "input": final_input,
        "chat_history": history
    })

    reply = response.content

    history.append(HumanMessage(content=message))
    history.append(AIMessage(content=reply))

    if len(history) > 24:
        sessions[session_id] = history[-24:]

    return {"reply": reply, "session_id": session_id}


@app.get("/")
async def root():
    return {"status": "Backend running successfully"}