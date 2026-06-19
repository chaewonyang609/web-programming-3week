from openai import OpenAI
from dotenv import load_dotenv
import os
import pymupdf

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

doc = pymupdf.open("data/test.pdf")

full_text = ""

for page in doc:
    full_text += page.get_text()

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {
            "role": "system",
            "content": "너는 문서를 요약하는 전문가다."
        },
        {
            "role": "user",
            "content": f"다음 문서를 5줄 이내로 요약해줘.\n\n{full_text}"
        }
    ]
)

print(response.choices[0].message.content)
