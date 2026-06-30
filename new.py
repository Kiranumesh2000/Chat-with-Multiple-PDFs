import os
from langchain import hub
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.llms import Ollama
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_core.messages import AIMessage, HumanMessage
from langchain.schema import Document 
from langchain.chains import create_history_aware_retriever
from langchain_core.prompts import MessagesPlaceholder
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI


model_path = os.path.join(os.getcwd(), "models")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", cache_folder=model_path)
llm = Ollama(model="mistral")

# Define your PDF file paths or adjust accordingly
pdf_paths = [
    r"C:\Users\Admin\Desktop\Chat with mutiple pdfs\Reports\Getquote assureful report.pdf"
]

def get_pdf_text(pdf_paths):
    all_text = ""  
    pdf_data = []  
    for pdf_path in pdf_paths:
        if not os.path.isfile(pdf_path):
            print(f"File path {pdf_path} is not a valid file.")
            continue
        
        # Load the PDF from the given file path
        loader = PyPDFLoader(pdf_path)
        pdf_data.extend(loader.load())  
    
    # Extract text from each Document object and concatenate
    for document in pdf_data:
        all_text += document.page_content
    
    return all_text, pdf_data

# Get text chunks and PDF data
raw_text, pdf_data = get_pdf_text(pdf_paths)

# Create Chroma vectorstore from pdf_data (Document objects)
vectorstore = Chroma.from_documents(documents=pdf_data, embedding=embeddings)
retriever = vectorstore.as_retriever()

# Incorporate the retriever into a question-answering chain.
system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer "
    "the question. If you don't know the answer, say that you "
    "don't know. Use three sentences maximum and keep the "
    "answer concise."
    "\n\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)

contextualize_q_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)
history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualize_q_prompt
)

qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)
 
question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

from langchain_core.messages import AIMessage, HumanMessage

chat_history = SQLChatMessageHistory(
    session_id="test_session_id", connection_string="sqlite:///sqlite.db"
)

question = "what are the high severity issues identified by the scan?"
ai_msg_1 = rag_chain.invoke({"input": question, "chat_history": chat_history.messages})
chat_history.add_user_message(question)
chat_history.add_ai_message(ai_msg_1["answer"])

second_question = "what are the low severity issues identified by the scan?"
ai_msg_2 = rag_chain.invoke({"input": second_question, "chat_history": chat_history.messages})
chat_history.add_user_message(second_question)
chat_history.add_ai_message(ai_msg_2["answer"])

third_question = "what was the first question i asked?"
ai_msg_3 = rag_chain.invoke({"input": third_question, "chat_history": chat_history.messages})
chat_history.add_user_message(third_question)
chat_history.add_ai_message(ai_msg_3["answer"])

print(chat_history.messages)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}"),
    ]
)

chain = prompt | llm

chain_with_history = RunnableWithMessageHistory(
    chain,
    lambda session_id: SQLChatMessageHistory(
        session_id=session_id, connection_string="sqlite:///sqlite.db"
    ),
    input_messages_key="question",
    history_messages_key="history",
)

# This is where we configure the session id
config = {"configurable": {"session_id": "<SQL_SESSION_ID>"}}

chain_with_history.invoke({"question": "Hi! I'm bob"}, config=config)

chain_with_history.invoke({"question": "Whats my name"}, config=config)
