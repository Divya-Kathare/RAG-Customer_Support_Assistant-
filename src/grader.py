import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

def get_grader():
    """Returns the document grader chain."""
    llm = ChatGroq(temperature=0, model_name="llama-3.1-8b-instant")

    system = """You are a strict grader assessing the relevance of a retrieved document to a user question.
If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant.
Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question. Just reply with 'yes' or 'no'."""

    grade_prompt = PromptTemplate(
        template="System:\n" + system + "\n\nRetrieved document: \n\n{document}\n\nUser question: {question}",
        input_variables=["document", "question"],
    )

    retrieval_grader = grade_prompt | llm | StrOutputParser()
    return retrieval_grader

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    
    if "GROQ_API_KEY" in os.environ:
        grader = get_grader()
        doc_text = "The return policy allows for full refunds within 30 days of purchase."
        query = "How long do I have to return an item?"
        print(f"Question: {query}")
        print(f"Context: {doc_text}")
        result = grader.invoke({"question": query, "document": doc_text})
        print(f"--> Grader Binary Score: {result.strip().upper()}")
    else:
        print("Please set GROQ_API_KEY in .env file to run this test.")
