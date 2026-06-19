from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

llm = ChatOllama(
    model="deepseek-r1:7b",
    temperature=0
)

messages = [
    SystemMessage(
        content="""
        너는 한국어 챗봇이다.

        규칙:
        - 모든 답변은 한국어만 사용한다.
        - 중국어 사용 금지.
        - 영어 사용 금지.
        - 사용자가 말한 정보를 기억해서 답변한다.
        - 사용자의 이름을 기억한다.
        """
    )
]

while True:
    user_input = input("사용자: ")

    if user_input == "exit":
        break

    messages.append(HumanMessage(content=user_input))

    ai_response = llm.invoke(messages)

    messages.append(ai_response)

    print("AI:", ai_response.content)