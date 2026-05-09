import os

from dotenv import load_dotenv
from groq import Groq

from app.retriever import retriever

load_dotenv()

client = Groq(
    api_key=os.getenv('GROQ_API_KEY')
)

MODEL_NAME = os.getenv('MODEL_NAME', 'openai/gpt-oss-120b')


def generate_answer(query: str):

    context = retriever(query)

    prompt = f'''
    Context:
    {context}

    Question:
    {query}
    '''

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                'role': 'system',
                'content': 'You are a healthcare AI assistant. Answer only from the provided context. If answer is not available, say I do not know based on the document.'
            },
            {
                'role': 'user',
                'content': prompt
            }
        ]
    )

    return response.choices[0].message.content