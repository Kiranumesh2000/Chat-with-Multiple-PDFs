import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain_community.llms import Ollama
from langchain.schema import Document  
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()

def get_pdf_text(pdf_paths):
    all_text = ""  # Initialize an empty string to accumulate text
    for pdf_path in pdf_paths:
        if not os.path.isfile(pdf_path):
            print(f"File path {pdf_path} is not a valid file.")
            continue
        
        # Load the PDF from the given file path
        loader = PyPDFLoader(pdf_path)
        pdf_data = loader.load()  # This returns a list of Document objects
        
        # Extract and concatenate text from each Document object
        for document in pdf_data:
            all_text += document.page_content
    
    return all_text  # Return the accumulated text

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    document = Document(page_content=text)
    chunks = text_splitter.split_documents([document])
    return chunks

def get_vectorstore(text_chunks):
    model_path = os.path.join(os.getcwd(), "models")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", cache_folder=model_path)
    vectorstore = Chroma.from_documents(documents=text_chunks, embedding=embeddings)
    return vectorstore

def get_conversation_chain(vectorstore):
    llm = Ollama(model="mistral")
    memory = ConversationBufferMemory(memory_key='chat_history', return_messages=True)
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        memory=memory
    )
    return conversation_chain,llm

def handle_userinput(user_question, conversation_chain):
    response = conversation_chain({'question': user_question})
    return response['chat_history']

def main():
    # Replace these paths with actual paths to your PDF files
    pdf_paths = [
        r"C:\Users\Admin\Desktop\Chat with mutiple pdfs\Reports\Portal assureful rep.pdf"
    ]
    
    # Process the PDFs
    raw_text = get_pdf_text(pdf_paths)

    # Get the text chunks
    text_chunks = get_text_chunks(raw_text)

    # Create vector store
    vectorstore = get_vectorstore(text_chunks)

    # Create conversation chain
    conversation_chain, llm= get_conversation_chain(vectorstore)

    # Prompt templates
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
    history_aware_retriever = create_history_aware_retriever(llm, conversation_chain, contextualize_q_prompt
    )

    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer "
        "the question. If you don't know the answer, say that you "
        "don't know. Use three sentences maximum and keep the "
        "answer concise."
        "\n\n"
        "{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    # Retrieve the runnable for history-aware retrieval
    runnable_with_history = RunnableWithMessageHistory(history_aware_retriever, contextualize_q_prompt)

    # Run your main loop for user interaction
    while True:
        user_question = input("Ask a question about your documents: ")
        chat_history = handle_userinput(user_question, conversation_chain)

        # Perform contextualization and question answering
        chat_history = list(chat_history)  # Convert to list to manipulate

        # Contextualize the question using the runnable
        contextualized_question = runnable_with_history({
            "chat_history": chat_history,
            "input": user_question
        })

        if contextualized_question:
            print(f"Contextualized Question: {contextualized_question.content}")

        # Answer the user's question based on the chat history (dummy response)
        print(f"Bot: Placeholder response for '{user_question}'")

if __name__ == '__main__':
    main()
