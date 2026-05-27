import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

def get_generator():
    """Returns the generation chain."""
    llm = ChatGroq(temperature=0, model_name="llama-3.1-8b-instant")

    system = """You are an assistant for customer support query answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just say that you don't know. 
Do not make up facts outside of this context."""

    prompt = PromptTemplate(
        template="System:\n" + system + "\n\nQuestion: {question} \n\nContext: {context} \n\nAnswer:",
        input_variables=["question", "context"],
    )

    generate_chain = prompt | llm | StrOutputParser()
    return generate_chain

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    
    if "GROQ_API_KEY" in os.environ:
        generator = get_generator()
        doc_text = "The return policy allows for full refunds within 30 days of purchase with a receipt."
        query = "How long do I have to return an item?"
        result = generator.invoke({"question": query, "context": doc_text})
        print(f"Generator Result:\n{result}")
    else:
        print("Please set GROQ_API_KEY in .env file to run this test.")
